"""Bounded traversal and temporal evidence selection for entity graphs."""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass

from esdc.knowledge.evidence import iso_day


@dataclass(frozen=True)
class Request:
    direction: str
    as_of: str | None
    relations: frozenset[str] | None
    depth: int
    limit: int


def validate_request(direction, as_of, relations, depth, limit, schema) -> Request:
    direction = {"in": "inbound", "out": "outbound"}.get(direction, direction)
    if direction not in ("both", "inbound", "outbound"):
        raise ValueError("direction must be inbound, outbound or both")
    if as_of is not None and not iso_day(as_of):
        raise ValueError("as_of must be an ISO date (YYYY-MM-DD)")
    if type(depth) is not int or not 1 <= depth <= 3:
        raise ValueError("depth must be 1–3")
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be positive")
    if isinstance(relations, str):
        relations = (relations,)
    if relations is not None:
        relations = frozenset(relations)
        if not relations.issubset(schema):
            raise ValueError("unknown relation type")
    return Request(direction, as_of, relations, depth, min(limit, 100))


def _source(row, dates):
    """Observation and evidence timestamps never imply effective dates."""
    fields = (
        "edge_id",
        "evidence_id",
        "src_type",
        "src_id",
        "rel",
        "dst_type",
        "dst_id",
        "confidence",
        "method",
        "evidence",
        "valid_from",
        "valid_to",
        "evidence_date",
    )
    result = {k: row.get(k) for k in fields}
    result["source"] = row.get("source", row["method"])
    result["observed_at"] = row.get("observed_at", row.get("learned_at"))
    if row["src_type"] == "document":
        result["doc_id"] = row["src_id"]
    props = row["properties_json"]
    try:
        parsed = json.loads(props) if props is not None else {}
        if not isinstance(parsed, dict):
            raise ValueError
        json.dumps(parsed, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        props = None
        result["properties_invalid"] = True
    result["properties_json"] = props
    start, end = iso_day(row["valid_from"]), iso_day(row["valid_to"])
    known = start and (
        (end and start < end and row.get("time_status", "known") == "known")
        or (row["valid_to"] is None and row.get("time_status") == "known")
    )
    if row["rel"] in ("REVISES", "SUPERSEDES"):
        day = dates.get(row["src_id"])
        if day and day == dates.get(row["dst_id"]):
            result["order_unknown"] = True
            known = False
    result["time_status"] = "known" if known else "unknown"
    return result


def walk(adjacent, sql, dates, kind, key, request: Request) -> dict:
    """Keep alternative paths (including parallel revision relationships).

    A per-path visited set prevents cycles. A separate request budget bounds
    expansion even on dense graphs with only a few distinct vertices.
    """
    paths, sources = [], []
    output = {"paths": paths, "sources": sources, "status": "ok", "truncated": False}
    root = (kind, key)
    queue: deque[tuple[tuple[tuple[str, str], ...], list[dict]]] = deque()
    queue.append(((root,), []))
    seen = {root}
    unknown = False
    while queue:
        nodes, edges = queue.popleft()
        for index, raw in enumerate(
            adjacent(sql, *nodes[-1], request.direction, request.relations, 101)
        ):
            if index >= 100:
                output["truncated"] = True
                break
            target = (raw["entity_type"], raw["entity_id"])
            if target in nodes:
                continue
            matches = []
            for support in raw.pop("supports") or (raw,):
                source = _source(support, dates)
                if request.as_of is not None:
                    if source["time_status"] != "known":
                        unknown = True
                        continue
                    if request.as_of < source["valid_from"] or (
                        source["valid_to"] and request.as_of >= source["valid_to"]
                    ):
                        continue
                matches.append(source)
            if not matches:
                continue
            if len(paths) >= request.limit or (target not in seen and len(seen) >= 100):
                output["truncated"] = True
                queue.clear()
                break
            seen.add(target)
            for source in matches:
                if source not in sources:
                    sources.append(source)
            edge = {
                k: raw[k] for k in ("entity_type", "entity_id", "name", "direction")
            }
            edge.update(matches[0], sources=matches)
            chain = [*edges, edge]
            route = (*nodes, target)
            paths.append(
                {
                    "nodes": [{"entity_type": t, "entity_id": i} for t, i in route],
                    "edges": chain,
                    "depth": len(chain),
                }
            )
            if len(chain) < request.depth:
                queue.append((route, chain))
    if unknown:
        output["time_unknown"] = True
        if not paths:
            output["status"] = "time_unknown"
    elif not paths and not output["truncated"]:
        output["status"] = "no_results"
    return output


def compare(operation, left, right) -> str | None:
    """Classify shadow differences without logging user text or identities."""
    if operation == "find":
        # Scores from independently tokenized indexes have different scales.
        def ids(rows):
            return [(r["entity_type"], r["entity_id"]) for r in rows]

        if set(ids(left)) != set(ids(right)):
            return "identity"
        if ids(left) != ids(right):
            return "ranking"
        if [r["name"] for r in left] != [r["name"] for r in right]:
            return "name"
    elif operation == "neighbors":
        if left.keys() != right.keys():
            return "relation"
        for rel in left:
            if left[rel] != right[rel]:
                if all(r in right[rel] for r in left[rel]) and len(left[rel]) == len(
                    right[rel]
                ):
                    return "order"
                return "endpoint_or_evidence"
    elif left != right:
        for field in ("status", "truncated", "sources", "paths"):
            if left.get(field) != right.get(field):
                return field
        return "time_unknown"
    return None
