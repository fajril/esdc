"""Deterministic knowledge edges from registries and document metadata.

Phase 1 of `esdc corpus learn`. No LLM calls; safe to rerun any time.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, replace
from dataclasses import field as data_field

import duckdb

from esdc.corpus.context import _as_list
from esdc.corpus.pod_matcher import PodMatcher, _norm
from esdc.knowledge.evidence import LINK_METHODS, iso_day, reconcile
from esdc.knowledge.resolver import _unique_name_lookup
from esdc.knowledge.store import Edge, KnowledgeStore
from esdc.pod_registry.migrations import _validate_existing_v2_registry

logger = logging.getLogger(__name__)


@dataclass
class LinkReport:
    edges_written: int = 0
    pod_document_added: int = 0
    supports_added: int = 0
    supports_removed: int = 0
    support_changes: dict[str, dict[str, int]] = data_field(default_factory=dict)
    unresolved: list[dict[str, str]] = data_field(default_factory=list)


def _sqlite_has_table(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
            [table],
        ).fetchone()
        is not None
    )


def _v2_document_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    if not _sqlite_has_table(conn, "documents"):
        return []
    available = {str(row[1]) for row in conn.execute("PRAGMA table_info(documents)")}
    desired = (
        "doc_id",
        "doc_number",
        "doc_date",
        "project_name",
        "pod_name",
        "field_name",
        "wk_name",
    )
    selected = tuple(name for name in desired if name in available)
    projection = ", ".join(f'"{name}"' for name in selected)
    return conn.execute(
        f"SELECT {projection} FROM documents ORDER BY doc_id"
    ).fetchall()


def _canonical_names(conn: sqlite3.Connection, column: str) -> dict[str, str]:
    """Lowercase name -> canonical spelling, from the canonical raw resource source."""
    names: set[str] = set()
    for row in _v2_resource_rows(conn):
        if column not in set(row.keys()):
            continue
        names.update(
            str(name).strip()
            for name in _as_list(row[column])
            if name and str(name).strip()
        )
    return _unique_name_lookup([(name, name) for name in names])


def _v2_resource_rows(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    table = "api_project_resources"
    if not _sqlite_has_table(conn, table):
        return []
    available = {str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}")')}
    required = {"project_id", "report_year"}
    if not required <= available:
        return []
    selected = tuple(
        name
        for name in (
            "project_id",
            "report_year",
            "project_name",
            "project_remarks",
            "field_name",
            "wk_name",
        )
        if name in available
    )
    projection = ", ".join(f'"{name}"' for name in selected)
    return conn.execute(
        f'SELECT {projection} FROM "{table}" '
        "ORDER BY project_id, CAST(report_year AS INTEGER) DESC, "
        "project_name, project_remarks, field_name, wk_name"
    ).fetchall()


def _revision_edges(old, new, report: LinkReport) -> list[Edge]:
    """A latest pointer attests only its endpoints and successor approval."""
    approved = iso_day(new["approval_date"])
    previous = iso_day(old["approval_date"])
    ordered = bool(approved and previous and approved > previous)
    if not ordered:
        report.unresolved.append(
            {"type": "revision", "id": str(old["pod_id"]), "reason": "order_unknown"}
        )
    properties = json.dumps(
        {"revision_effect": "full_replacement", "source": "m_pod.superseded_by"},
        sort_keys=True,
    )
    return [
        Edge(
            "pod",
            str(new["pod_id"]),
            relation,
            "pod",
            str(old["pod_id"]),
            method="registry_current",
            source="m_pod.superseded_by",
            evidence_date=approved,
            time_status="known" if ordered else "unknown",
            valid_from=approved if ordered else None,
            properties_json=properties,
        )
        for relation in ("REVISES", "SUPERSEDES")
    ]


def _run_v2_deterministic_linking(
    sqlite_conn: sqlite3.Connection,
    store: KnowledgeStore,
    *,
    commit: bool,
) -> LinkReport:
    report = LinkReport()
    edges: list[Edge] = []
    matcher = PodMatcher(sqlite_conn)
    pod_columns = {
        str(row[1]) for row in sqlite_conn.execute("PRAGMA table_info(m_pod)")
    }
    required = {
        "pod_id_seq",
        "pod_id",
        "pod_letter_num",
        "pod_name",
        "is_latest",
        "approval_date",
        "superseded_by",
    }
    if not required <= pod_columns:
        raise sqlite3.OperationalError("m_pod v2 columns are incomplete")

    pod_rows = sqlite_conn.execute(
        "SELECT pod_id_seq, pod_id, pod_letter_num, pod_name, is_latest, "
        "approval_date, superseded_by FROM m_pod ORDER BY pod_id_seq"
    ).fetchall()
    pod_by_seq = {}
    for row in pod_rows:
        if _norm(row["pod_id"]):
            pod_by_seq[int(row["pod_id_seq"])] = row
        else:
            report.unresolved.append(
                {"type": "pod", "id": str(row["pod_id_seq"]), "reason": "unissued"}
            )

    project_rows = sqlite_conn.execute(
        "SELECT project_name,project_id FROM m_project"
    ).fetchall()
    projects = _unique_name_lookup([(name, ident) for name, ident in project_rows])
    project_ids = {str(ident) for _, ident in project_rows if _norm(ident)}
    fields = _canonical_names(sqlite_conn, "field_name")
    wks = _canonical_names(sqlite_conn, "wk_name")
    latest_resources: dict[str, list[sqlite3.Row]] = {}
    for row in _v2_resource_rows(sqlite_conn):
        project_id = str(row["project_id"])
        if project_id in project_ids:
            group = latest_resources.setdefault(project_id, [])
            if not group or group[0]["report_year"] == row["report_year"]:
                group.append(row)

    dates = {}
    for doc in _v2_document_rows(sqlite_conn):
        doc_columns = set(doc.keys())
        doc_id = str(doc["doc_id"])
        dates[doc_id] = doc["doc_date"] if "doc_date" in doc_columns else None
        pod_id, method = matcher.resolve_exact(
            doc_number=doc["doc_number"] if "doc_number" in doc_columns else None,
            pod_names=(
                _as_list(doc["pod_name"]) if "pod_name" in doc_columns else None
            ),
        )
        if pod_id is not None:
            evidence = (
                f"doc_number={doc['doc_number']}"
                if method == "letter_num_exact"
                else f"pod_name={doc['pod_name']}"
            )
            if method == "letter_num_exact" and "pod_name" in doc_columns:
                name_match, _ = matcher.resolve_exact(
                    pod_names=_as_list(doc["pod_name"])
                )
                if name_match == pod_id:
                    edges.append(
                        Edge(
                            "document",
                            doc_id,
                            "ABOUT_POD",
                            "pod",
                            pod_id,
                            method="pod_name_exact_unique",
                            evidence=f"pod_name={doc['pod_name']}",
                        )
                    )
            edges.append(
                Edge(
                    "document",
                    doc_id,
                    "ABOUT_POD",
                    "pod",
                    pod_id,
                    confidence=1.0,
                    method=method or "exact_current_identity",
                    evidence=evidence,
                )
            )
        elif method or ("pod_name" in doc_columns and _as_list(doc["pod_name"])):
            report.unresolved.append(
                {"type": "pod", "id": doc_id, "reason": method or "no_current_match"}
            )
        for col, rel, dst_type, canon in (
            ("project_name", "ABOUT_PROJECT", "project", projects),
            ("field_name", "ABOUT_FIELD", "field", fields),
            ("wk_name", "ABOUT_WK", "working_area", wks),
        ):
            if col not in doc_columns:
                continue
            for name in _as_list(doc[col]):
                canonical = canon.get(_norm(name))
                if canonical:
                    edges.append(
                        Edge(
                            "document",
                            doc_id,
                            rel,
                            dst_type,
                            canonical,
                            confidence=1.0,
                            method="metadata_exact_current",
                            evidence=f"{col}={name}",
                        )
                    )
                elif _norm(name):
                    report.unresolved.append(
                        {
                            "type": dst_type,
                            "id": doc_id,
                            "reason": "unknown_or_ambiguous",
                        }
                    )

    # Existing pod_document rows are retained as verified explicit links.
    if _sqlite_has_table(sqlite_conn, "pod_document"):
        for row in sqlite_conn.execute(
            "SELECT pd.doc_id, m.pod_id FROM pod_document pd "
            "LEFT JOIN m_pod m ON m.pod_id_seq=pd.pod_id_seq "
        ).fetchall():
            if not _norm(row["pod_id"]) or row["doc_id"] not in dates:
                report.unresolved.append(
                    {
                        "type": "pod_document",
                        "id": str(row["doc_id"]),
                        "reason": "missing_endpoint",
                    }
                )
                continue
            edges.append(
                Edge(
                    "document",
                    str(row["doc_id"]),
                    "ABOUT_POD",
                    "pod",
                    str(row["pod_id"]),
                    confidence=1.0,
                    method="pod_document_explicit",
                    evidence="verified pod_document bridge",
                )
            )

    if _sqlite_has_table(sqlite_conn, "pod_project"):
        for row in sqlite_conn.execute(
            "SELECT m.pod_id, pp.project_id FROM pod_project pp "
            "LEFT JOIN m_pod m ON m.pod_id_seq=pp.pod_id_seq "
        ).fetchall():
            if not _norm(row["pod_id"]) or str(row["project_id"]) not in project_ids:
                report.unresolved.append(
                    {
                        "type": "pod_project",
                        "id": str(row["project_id"]),
                        "reason": "missing_endpoint",
                    }
                )
                continue
            edges.append(
                Edge(
                    "pod",
                    str(row["pod_id"]),
                    "HAS_PROJECT",
                    "project",
                    str(row["project_id"]),
                    confidence=1.0,
                    method="registry_current",
                    source="pod_project",
                )
            )

    for old in pod_rows:
        new_seq = old["superseded_by"]
        if new_seq is None:
            continue
        if int(new_seq) not in pod_by_seq or not _norm(old["pod_id"]):
            report.unresolved.append(
                {
                    "type": "revision",
                    "id": str(old["pod_id_seq"]),
                    "reason": "unissued_endpoint",
                }
            )
            continue
        edges.extend(_revision_edges(old, pod_by_seq[int(new_seq)], report))

    for row in (r for group in latest_resources.values() for r in group):
        project_id = str(row["project_id"])
        resource_columns = set(row.keys())
        field_names = (
            _as_list(row["field_name"]) if "field_name" in resource_columns else []
        )
        wk_names = _as_list(row["wk_name"]) if "wk_name" in resource_columns else []
        source = f"api_project_resources:{project_id}:{row['report_year']}"
        areas = {wks[_norm(name)] for name in wk_names if _norm(name) in wks}
        for name in field_names:
            field = fields.get(_norm(name))
            if not field:
                continue
            edges.append(
                Edge(
                    "project",
                    project_id,
                    "IN_FIELD",
                    "field",
                    field,
                    confidence=1.0,
                    method="registry_current",
                    source=source,
                )
            )
            if len(areas) == 1:
                edges.append(
                    Edge(
                        "field",
                        field,
                        "IN_WK",
                        "working_area",
                        next(iter(areas)),
                        confidence=1.0,
                        method="registry_current",
                        source=source,
                    )
                )
            elif areas:
                report.unresolved.append(
                    {"type": "working_area", "id": project_id, "reason": "ambiguous"}
                )

    edges = [
        replace(
            edge,
            evidence_date=dates.get(edge.src_id),
            source="pod_document"
            if edge.method == "pod_document_explicit"
            else "documents",
        )
        if edge.src_type == "document"
        else edge
        for edge in edges
    ]
    store.begin_change()
    report.supports_added, report.supports_removed = reconcile(
        sqlite_conn, edges, methods=LINK_METHODS, changes=report.support_changes
    )
    report.edges_written = len(edges)
    if commit:
        sqlite_conn.commit()
    return report


def run_deterministic_linking(
    sqlite_conn: sqlite3.Connection,
    duck_conn: duckdb.DuckDBPyConnection | None,
    store: KnowledgeStore,
    *,
    commit: bool = True,
) -> LinkReport:
    """Rebuild registry-derived knowledge from the single current schema.

    ``duck_conn`` is kept for caller compatibility while the instance graph is
    still on its pending conversion; the current path reads only SQLite truth.

    The source is validated with the shared registry validator before anything is
    written: a wrong or missing current schema is refused, never reinterpreted or
    repaired here.
    """
    _validate_existing_v2_registry(sqlite_conn)
    owned = not sqlite_conn.in_transaction
    if owned:
        sqlite_conn.execute("BEGIN IMMEDIATE")
    try:
        report = _run_v2_deterministic_linking(sqlite_conn, store, commit=commit)
    except BaseException:
        if owned:
            sqlite_conn.rollback()
        raise
    logger.info(
        "[Learn] deterministic_linking | edges=%d pod_document_added=%d",
        report.edges_written,
        report.pod_document_added,
    )
    return report
