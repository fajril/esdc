"""Source-specific graph supports and their single-row compatibility projection."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from dataclasses import astuple
from datetime import date
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from esdc.knowledge.store import Edge


LINK_METHODS = {
    "registry_current",
    "metadata_exact_current",
    "letter_num_exact",
    "pod_name_exact_unique",
    "pod_document_explicit",
    "exact_current_identity",
}

DDL = """
CREATE TABLE IF NOT EXISTS kg_edge_evidence (
    evidence_id INTEGER PRIMARY KEY,
    edge_id TEXT NOT NULL,
    src_type TEXT NOT NULL, src_id TEXT NOT NULL, rel TEXT NOT NULL,
    dst_type TEXT NOT NULL, dst_id TEXT NOT NULL,
    confidence REAL NOT NULL, method TEXT NOT NULL, evidence TEXT,
    valid_from TEXT, valid_to TEXT, properties_json TEXT,
    source TEXT NOT NULL, evidence_date TEXT, time_status TEXT NOT NULL,
    observed_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
    retired_at TEXT,
    support_hash TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_edge_live_support
 ON kg_edge_evidence(support_hash) WHERE retired_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_edge_support ON kg_edge_evidence(edge_id, retired_at);
CREATE INDEX IF NOT EXISTS idx_edge_origin ON kg_edge_evidence(source, retired_at);
CREATE INDEX IF NOT EXISTS idx_edge_doc_owner
 ON kg_edge_evidence(src_type,src_id,method) WHERE retired_at IS NULL;
"""


def iso_day(value: str | None) -> str | None:
    if not value:
        return None
    try:
        parsed = date.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return value if parsed.isoformat() == value else None


def _hash(values: tuple) -> str:
    return hashlib.sha256(json.dumps(values, ensure_ascii=False).encode()).hexdigest()


def _support(edge: Edge) -> tuple:
    values = astuple(edge)
    fields = (*values[:5], float(edge.confidence), *values[6:11])
    source = edge.source or edge.method
    status = edge.time_status
    if status is None:
        status = "known" if edge.valid_from and edge.valid_to else "unknown"
    if status not in ("known", "unknown"):
        raise ValueError("invalid time status")
    if status == "known" and (
        edge.valid_from is None
        or not iso_day(edge.valid_from)
        or (
            edge.valid_to is not None
            and (not iso_day(edge.valid_to) or edge.valid_to <= edge.valid_from)
        )
    ):
        raise ValueError("invalid temporal interval")
    payload = (*fields, source, iso_day(edge.evidence_date), status)
    return (_hash(fields[:5]), *payload, _hash(payload))


def _project(conn: sqlite3.Connection, edge_id: str) -> None:
    winner = conn.execute(
        """SELECT src_type,src_id,rel,dst_type,dst_id,confidence,method,evidence,
                  valid_from,valid_to,properties_json
           FROM kg_edge_evidence WHERE edge_id=? AND retired_at IS NULL
           ORDER BY confidence DESC, method='manual' DESC,
                    method='pod_document_explicit' DESC,method='letter_num_exact' DESC,
                    evidence_id LIMIT 1""",
        (edge_id,),
    ).fetchone()
    if winner is None:
        conn.execute("DELETE FROM kg_edge WHERE edge_id=?", (edge_id,))
        return
    conn.execute(
        """INSERT INTO kg_edge(src_type,src_id,rel,dst_type,dst_id,confidence,
                  method,evidence,valid_from,valid_to,properties_json,edge_id)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
           ON CONFLICT(src_type,src_id,rel,dst_type,dst_id) DO UPDATE SET
             confidence=excluded.confidence, method=excluded.method,
             evidence=excluded.evidence, valid_from=excluded.valid_from,
             valid_to=excluded.valid_to, properties_json=excluded.properties_json,
             edge_id=excluded.edge_id""",
        (*winner, edge_id),
    )


def reconcile(
    conn: sqlite3.Connection,
    edges: list[Edge],
    *,
    methods: set[str] | None = None,
    document: str | None = None,
    invalidate: bool = False,
    changes: dict[str, dict[str, int]] | None = None,
) -> tuple[int, int]:
    """Replace only the requested owners' supports; keep historical observations."""
    from esdc.knowledge.store import Edge

    legacy = [
        Edge(*r)
        for r in conn.execute(
            "SELECT src_type,src_id,rel,dst_type,dst_id,confidence,method,evidence,"
            "valid_from,valid_to,properties_json FROM kg_edge WHERE edge_id IS NULL"
        )
    ]
    incoming = {_support(e) for e in edges}
    wanted = {row[-1] for row in incoming}
    changed: set[str] = set()
    additions: Counter[tuple[str, str, str]] = Counter()
    removals: Counter[tuple[str, str, str]] = Counter()
    removed = added = 0
    if legacy:
        for edge in legacy:
            support = _support(edge)
            changed.add(support[0])
            conn.execute(
                "UPDATE kg_edge SET edge_id=? WHERE src_type=? AND src_id=? "
                "AND rel=? AND dst_type=? AND dst_id=?",
                support[:6],
            )
            incoming.add(support)
    for row in sorted(incoming, key=lambda r: r[-1]):
        inserted = conn.execute(
            """INSERT INTO kg_edge_evidence(edge_id,src_type,src_id,rel,dst_type,
               dst_id,confidence,method,evidence,valid_from,valid_to,properties_json,
               source,evidence_date,time_status,support_hash)
               VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING""",
            row,
        )
        if inserted.rowcount:
            changed.add(row[0])
            added += 1
            if changes is not None:
                additions[row[12], row[7], row[0]] += 1
    if methods or document is not None or invalidate:
        where, params = ["retired_at IS NULL"], []
        if methods:
            where.append(f"method IN ({','.join('?' for _ in methods)})")
            params.extend(sorted(methods))
        if document is not None:
            where.append("src_type='document' AND src_id=?")
            params.append(document)
        for edge_id, key, source, method in conn.execute(
            "SELECT edge_id,support_hash,source,method FROM kg_edge_evidence WHERE "
            + " AND ".join(where),
            params,
        ).fetchall():
            if key in wanted:
                continue
            conn.execute(
                "UPDATE kg_edge_evidence SET "
                "retired_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') "
                "WHERE support_hash=? AND retired_at IS NULL",
                (key,),
            )
            removed += 1
            if changes is not None:
                removals[source, method, edge_id] += 1
            changed.add(edge_id)
    if invalidate:
        conn.execute("DELETE FROM kg_edge")
    else:
        if methods and methods >= LINK_METHODS:
            # Rehydrate protected supports after conservative global invalidation.
            changed.update(
                r[0]
                for r in conn.execute(
                    "SELECT DISTINCT e.edge_id FROM kg_edge_evidence e "
                    "LEFT JOIN kg_edge k ON k.edge_id=e.edge_id "
                    "WHERE e.retired_at IS NULL AND k.edge_id IS NULL"
                )
            )
        for edge_id in sorted(changed):
            _project(conn, edge_id)
    if changes is not None:
        for key in sorted(additions.keys() | removals.keys()):
            source, method, _ = key
            counts = changes.setdefault(
                f"{source}/{method}", {"added": 0, "updated": 0, "removed": 0}
            )
            updated = min(additions[key], removals[key])
            counts["added"] += additions[key] - updated
            counts["removed"] += removals[key] - updated
            counts["updated"] += updated
    return added, removed
