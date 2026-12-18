"""Bound model observations while retaining a larger, valid client view."""

import contextlib
import json
import re
from typing import Any

from langchain_core.messages import ToolMessage

from esdc.chat.evidence import (
    EvidenceText,
    legacy_document_source,
    search_sources,
    unique_sources,
)
from esdc.chat.tool_registry import canonical_tool_name

MAX_TOOL_RESULT_CHARS = 10_000
CLIENT_RESULT_CHARS = 40_000
_FAILURES = {"error", "failed", "timeout"}
_INCONCLUSIVE = {
    "ambiguous",
    "no_results",
    "not_found",
    "not_available",
    "stale",
    "time_unknown",
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _shorten(value: Any, chars: int, rows: int) -> Any:
    if isinstance(value, str) and len(value) > chars:
        return value[:chars] + "…"
    if isinstance(value, list):
        return [_shorten(item, chars, rows) for item in value[:rows]]
    if isinstance(value, dict):
        return {key: _shorten(item, chars, rows) for key, item in value.items()}
    return value


def _graph_preview(value: dict, limit: int) -> str | None:
    """Retain whole supported paths instead of cutting hashes or edge IDs."""
    preview = {
        "status": value["status"],
        "entity": value["entity"],
        "truncated": True,
        "complete": False,
        "paths": [],
        "sources": [],
        "related": {},
        "message": "Narrow the relation types, depth or result limit for details.",
    }
    if value.get("time_unknown"):
        preview["time_unknown"] = True
    result = None
    for path in value["paths"]:
        if not isinstance(path, dict) or not path.get("edges"):
            break
        preview["paths"].append(path)
        for edge in path["edges"]:
            if not isinstance(edge, dict) or not edge.get("rel"):
                return result
            preview["sources"] = unique_sources(
                [*preview["sources"], *edge.get("sources", [])]
            )
            related = preview["related"].setdefault(edge["rel"], [])
            endpoint = {
                k: edge[k] for k in ("entity_id", "direction", "name") if k in edge
            }
            if endpoint not in related:
                related.append(endpoint)
        candidate = _json(preview)
        if len(candidate) > limit:
            break
        result = candidate
    return result


def _bounded_json(value: dict | list, limit: int) -> str:
    """Shorten fields before serialization; never slice a serialized object."""
    if isinstance(value, list):
        value = {"items": value, "total_items": len(value)}
    if (
        isinstance(value.get("paths"), list)
        and "entity" in value
        and "status" in value
        and (preview := _graph_preview(value, limit))
    ):
        return preview
    value = {**value, "truncated": True}
    if "sources" in value:
        # Generic shortening cannot safely rewrite a signed cursor, a quote
        # hash or a graph path. Paged tools normally supply pre-fit views.
        value.update(sources=[], cursor=None, complete=False)
        value.pop("citations", None)
    doc = value.get("document")
    if isinstance(doc, dict) and isinstance(doc.get("markdown"), str):
        # Leave room for citation metadata and the tool's pagination fields.
        text = doc["markdown"]
        doc = {**doc, "markdown": "", "truncated": True}
        value["document"] = doc
        chars = min(len(text), limit - len(_json(value)) - 64)
        while chars > 0:
            doc["markdown"] = text[:chars]
            if "next_offset" in doc:
                doc["next_offset"] = (doc.get("offset") or 0) + chars
            result = _json(value)
            if len(result) <= limit:
                return result
            chars = min(chars - 1, chars * limit // len(result))
        doc["markdown"] = ""
    chars, rows = limit // 2, 64
    while chars >= 32:
        result = _json(_shorten(value, chars, rows))
        if len(result) <= limit:
            return result
        chars, rows = chars // 2, max(1, rows // 2)
    return _json({"truncated": True, "message": "Narrow the query for details."})


def _bounded(text: str, data: Any, limit: int) -> str:
    if len(text) <= limit:
        return text
    if isinstance(data, (dict, list)):
        return _bounded_json(data, limit)
    notice = "\n\n[Result truncated; narrow the query for details.]"
    # Wide SQL rows can exhaust either view before the exact total is shown.
    if footer := re.search(r"\n\n\(\d+ rows returned\)\Z", text[-80:]):
        notice += footer.group()
    return text[: limit - len(notice)] + notice


def tool_result(
    name: str, call_id: str, observation: Any, *, error: bool = False
) -> ToolMessage:
    """Preserve the tool call ID, error status and any richer display payload."""
    data = observation
    if isinstance(data, str) and data.lstrip().startswith(("{", "[")):
        with contextlib.suppress(ValueError, RecursionError):
            data = json.loads(data)
    text = _json(data) if isinstance(data, (dict, list)) else str(observation)
    status = (
        str(data.get("evidence_status", data.get("status", "")))
        if isinstance(data, dict)
        else ""
    )
    if text.startswith("Ambiguous domain:"):
        status = "ambiguous"
    if text.startswith("Error: Knowledge projection is stale"):
        status = "stale"
    if text.startswith(("Query executed successfully. No results", "No data found")):
        status = "no_results"
    error = (
        error
        or status in _FAILURES
        or (isinstance(data, dict) and bool(data.get("error")))
        or text.startswith(("Error:", "SQL Error:", "Database file not found:"))
    )
    if isinstance(observation, EvidenceText) and observation.model is not None:
        content = observation.model
    else:
        content = _bounded(text, data, MAX_TOOL_RESULT_CHARS)
    client = _bounded(text, data, CLIENT_RESULT_CHARS)
    artifact = None
    if content != text:
        artifact = {"client_result": client}
    # Semantic Search reports the primary project search and the optional
    # corpus separately. Missing documents alone do not invalidate remarks.
    remarks = data.get("remarks") if isinstance(data, dict) else None
    inconclusive = (
        status in _INCONCLUSIVE
        or (isinstance(data, dict) and data.get("results") == [])
        or (
            isinstance(remarks, dict)
            and (
                str(remarks.get("status")) in _INCONCLUSIVE | _FAILURES
                or remarks.get("results") == []
            )
        )
    )
    metadata: dict[str, Any] = {"inconclusive": True} if inconclusive else {}
    tool = canonical_tool_name(name)
    if status in _FAILURES | _INCONCLUSIVE:
        metadata["evidence_status"] = status
    elif inconclusive:
        metadata["evidence_status"] = "no_results"
    if not error and not inconclusive:
        if isinstance(observation, EvidenceText) and observation.sources:
            metadata["sources"] = unique_sources(observation.sources)
        elif isinstance(data, dict) and tool in {
            "read_document",
            "read_document_pages",
            "read_document_section",
            "get_document_structure",
            "search_documents",
            "semantic_search",
            "search_within_document",
            "explore_entity",
            "execute_sql",
            "simple_data_query",
            "strategic_analysis_data",
            "knowledge_traversal",
        }:

            def view_metadata(view: str) -> dict[str, Any]:
                payload = data if view == text else json.loads(view)
                result = {
                    k: payload[k]
                    for k in ("truncated", "cursor", "complete", "warnings")
                    if k in payload
                }
                if tool == "read_document" and isinstance(
                    payload.get("document"), dict
                ):
                    result["sources"] = legacy_document_source(payload["document"])
                elif tool == "simple_data_query" and payload.get("results"):
                    from esdc.chat.smart_query import ENTITY_LEVEL_TABLE

                    table = ENTITY_LEVEL_TABLE.get(str(payload.get("entity_level")))
                    if table and table.value == payload.get("table"):
                        result["sources"] = [
                            {
                                "resource_type": "sql_query",
                                "resource_id": table.value,
                                "table": table.value,
                                "aggregation": payload.get("entity_level"),
                                "period": payload.get("report_year"),
                                "filters": {
                                    k: payload[k]
                                    for k in ("entity", "uncertainty", "query_type")
                                    if k in payload
                                },
                            }
                        ]
                elif tool in {"search_documents", "semantic_search"}:
                    docs = payload.get("documents", payload)
                    if (
                        isinstance(docs, dict)
                        and docs.get("status") == "success"
                        and (refs := search_sources(docs))
                    ):
                        result["sources"] = refs
                elif "sources" in payload:
                    result["sources"] = unique_sources(payload["sources"])
                return result

            metadata.update(view_metadata(content))
            if artifact is not None:
                artifact.update(view_metadata(client))
    return ToolMessage(
        content=content,
        tool_call_id=call_id,
        name=name,
        status="error" if error else "success",
        artifact=artifact,
        response_metadata=metadata,
    )
