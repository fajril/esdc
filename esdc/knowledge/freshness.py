"""Dependency-basis freshness for POD knowledge derived from SQLite truth."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from esdc.knowledge.guideline import default_guideline_path, load_guideline

_STATE_TABLE = "pod_knowledge_state"
_DEPENDENCIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "m_project",
        ("project_id", "project_name", "field_name", "wk_name", "is_active"),
    ),
    (
        "m_pod",
        (
            "pod_id_seq",
            "pod_id",
            "pod_uuid",
            "approval_date",
            "institution_id",
            "pod_type_id",
            "rev_num",
            "is_latest",
            "superseded_by",
            "pod_name",
            "pod_letter_num",
            "pod_stage_id",
        ),
    ),
    ("pod_project", ("pod_id_seq", "project_id")),
    ("pod_document", ("pod_id_seq", "doc_id")),
    (
        "api_project_resources",
        (
            "project_id",
            "project_name",
            "report_year",
            "project_remarks",
            "field_name",
            "wk_name",
        ),
    ),
    (
        "documents",
        (
            "doc_id",
            "file_hash",
            "doc_type",
            "doc_date",
            "subject",
            "sender",
            "recipient",
            "doc_level",
            "doc_number",
            "field_name",
            "wk_name",
            "project_name",
            "pod_name",
            "markdown",
        ),
    ),
)


@dataclass(frozen=True, slots=True)
class KnowledgeFreshness:
    """Current knowledge-generation state compared with live source inputs."""

    fresh: bool
    source_generation: int | None
    knowledge_generation: int | None
    basis_sha256: str | None
    stored_basis_sha256: str | None


class BasisGuard:
    """Run-local optimization. A publication must still verify the full basis."""

    def __init__(self, conn: sqlite3.Connection, guideline_hash: str, enabled: bool):
        self.conn = conn
        self.guideline_hash = guideline_hash
        self.enabled = enabled
        # Sample BEFORE opening the baseline read snapshot. A concurrent commit
        # between the two reads may cause an extra hash, never a missed change.
        self.version = self._version()
        self.changes = conn.total_changes

    def _version(self) -> tuple[int, int]:
        return (
            self.conn.execute("PRAGMA data_version").fetchone()[0],
            self.conn.execute("PRAGMA schema_version").fetchone()[0],
        )

    def staged(self) -> None:
        """Acknowledge only our own writes while still holding the writer lock."""
        if not self.conn.in_transaction:
            raise RuntimeError("staging requires an active transaction")
        self.changes = self.conn.total_changes

    def matches(self, basis: str) -> bool:
        from esdc.configs import Config

        version = self._version()
        changes = self.conn.total_changes
        guideline = hashlib.sha256(default_guideline_path().read_bytes()).hexdigest()
        config_changed = (
            guideline != self.guideline_hash
            or Config.get_iris_config()["section_learning"] != self.enabled
        )
        if config_changed or version != self.version or changes != self.changes:
            if compute_knowledge_basis(self.conn) != basis or config_changed:
                return False
            # Use the stamp preceding the successful check. Never pick up a
            # writer that committed during or immediately after the full hash.
            self.version = version
            self.changes = changes
        return True


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", [table]
        ).fetchone()
        is not None
    )


def _available_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {
        str(row[1]) for row in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
    }


def compute_knowledge_basis(conn: sqlite3.Connection) -> str:
    """Hash only real inputs to entity resolution, extraction, and dossiers.

    Monitoring/forecast values, generated edges/claims/suggestions, learn state,
    and dossiers are deliberately excluded so numeric-only changes do not cause
    another LLM pass and generated output cannot invalidate its own basis.
    """
    from esdc.configs import Config

    inputs: list[Any] = [
        ["guideline", load_guideline().content_hash],
        ["sections", Config.get_iris_config()["section_learning"], 1],
        ["prompt", 2],
        ["resolution", 2],
        ["linker", 2],
        ["dossier", 2],
    ]
    for table, desired_columns in _DEPENDENCIES:
        if not _table_exists(conn, table):
            inputs.append([table, None])
            continue
        columns = _available_columns(conn, table)
        selected = tuple(column for column in desired_columns if column in columns)
        if not selected:
            inputs.append([table, (), ()])
            continue
        projection = ", ".join(f'"{column}"' for column in selected)
        selected_order = tuple(
            name
            for name in (
                "project_id",
                "report_year",
                "pod_id_seq",
                "doc_id",
                "project_name",
                "project_remarks",
                "field_name",
                "wk_name",
            )
            if name in selected
        )
        order_columns = selected_order + tuple(
            name for name in selected if name not in selected_order
        )
        order_sql = ", ".join(f'"{name}"' for name in order_columns)
        distinct = "DISTINCT " if table == "api_project_resources" else ""
        rows = [
            tuple(row)
            for row in conn.execute(
                f'SELECT {distinct}{projection} FROM "{table}" ORDER BY {order_sql}'
            ).fetchall()
        ]
        inputs.append([table, selected, rows])
    payload = json.dumps(inputs, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def ensure_knowledge_state_table(conn: sqlite3.Connection) -> None:
    """Create the technical basis marker inside the caller-owned transaction."""
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_STATE_TABLE} (
            singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1),
            basis_sha256 TEXT NOT NULL,
            source_generation INTEGER NOT NULL,
            updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
        )
        """
    )


def knowledge_freshness(conn: sqlite3.Connection) -> KnowledgeFreshness:
    """Read generation and basis state against the current registry schema."""
    if not _table_exists(conn, "pod_registry_state"):
        return KnowledgeFreshness(False, None, None, None, None)
    state = conn.execute(
        "SELECT source_generation, knowledge_generation FROM pod_registry_state "
        "WHERE singleton_id=1"
    ).fetchone()
    if state is None:
        return KnowledgeFreshness(False, None, None, None, None)
    source_generation = int(state[0])
    knowledge_generation = None if state[1] is None else int(state[1])
    current_basis = compute_knowledge_basis(conn)
    if not _table_exists(conn, _STATE_TABLE):
        return KnowledgeFreshness(
            False, source_generation, knowledge_generation, current_basis, None
        )
    stored = conn.execute(
        f"SELECT basis_sha256 FROM {_STATE_TABLE} WHERE singleton_id=1"
    ).fetchone()
    stored_basis = None if stored is None else str(stored[0])
    fresh = knowledge_generation == source_generation and stored_basis == current_basis
    return KnowledgeFreshness(
        fresh,
        source_generation,
        knowledge_generation,
        current_basis,
        stored_basis,
    )


def knowledge_freshness_markers(conn: sqlite3.Connection) -> KnowledgeFreshness:
    """Read compact committed markers without hashing corpus source rows."""
    if not _table_exists(conn, "pod_registry_state"):
        return KnowledgeFreshness(False, None, None, None, None)
    state = conn.execute(
        "SELECT source_generation, knowledge_generation "
        "FROM pod_registry_state WHERE singleton_id=1"
    ).fetchone()
    if state is None:
        return KnowledgeFreshness(False, None, None, None, None)
    source_generation = int(state[0])
    knowledge_generation = None if state[1] is None else int(state[1])
    if not _table_exists(conn, _STATE_TABLE):
        return KnowledgeFreshness(
            False, source_generation, knowledge_generation, None, None
        )
    marker = conn.execute(
        f"SELECT basis_sha256, source_generation FROM {_STATE_TABLE} "
        "WHERE singleton_id=1"
    ).fetchone()
    if marker is None:
        return KnowledgeFreshness(
            False, source_generation, knowledge_generation, None, None
        )
    stored_basis = str(marker[0])
    marker_generation = int(marker[1])
    fresh = (
        knowledge_generation == source_generation
        and marker_generation == source_generation
    )
    return KnowledgeFreshness(
        fresh,
        source_generation,
        knowledge_generation,
        None,
        stored_basis,
    )


def committed_marker_metadata(conn: sqlite3.Connection) -> tuple[Any, ...] | None:
    """Read the committed state markers as stored, without hashing corpus rows.

    The registry schema, contract and reference-seed versions with the state
    updated marker, plus the knowledge state updated marker. A disposable reader
    compares these against the marker fingerprint it built from, so a committed
    transition is observed without re-hashing the corpus. Returns ``None`` when
    either marker row is absent; the caller owns the read transaction.
    """
    if not _table_exists(conn, "pod_registry_state"):
        return None
    state = conn.execute(
        "SELECT schema_version, contract_id, contract_version, dictionary_version, "
        "reference_seed_version, updated_at FROM pod_registry_state "
        "WHERE singleton_id=1"
    ).fetchone()
    if state is None or not _table_exists(conn, _STATE_TABLE):
        return None
    knowledge = conn.execute(
        f"SELECT updated_at FROM {_STATE_TABLE} WHERE singleton_id=1"
    ).fetchone()
    if knowledge is None:
        return None
    marker = tuple(value if value is None else str(value) for value in state)
    return marker + (str(knowledge[0]),)


def archive_generation(conn: sqlite3.Connection) -> None:
    """Retain the last complete snapshot across invalidation and interrupted runs."""
    if (
        not knowledge_freshness_markers(conn).fresh
        and not conn.execute(
            "SELECT 1 FROM learn_generation WHERE active IS NOT NULL"
        ).fetchone()
    ):
        return
    for table in (
        "kg_edge",
        "kg_edge_evidence",
        "kg_claim",
        "kg_claim_evidence",
        "learn_state",
        "kg_proposal",
        "pod_knowledge_state",
        "learn_generation",
    ):
        conn.execute(f"DROP TABLE IF EXISTS previous_{table}")
        where = " WHERE retired_at IS NULL" if table == "kg_edge_evidence" else ""
        conn.execute(f"CREATE TABLE previous_{table} AS SELECT * FROM {table}{where}")


def _clear_derived(conn: sqlite3.Connection) -> None:
    from esdc.knowledge.evidence import LINK_METHODS, reconcile
    from esdc.knowledge.publication import advance_knowledge_revision
    from esdc.knowledge.store import KnowledgeStore

    advance_knowledge_revision(conn)
    KnowledgeStore(conn).ensure_tables(commit=False)
    archive_generation(conn)
    reconcile(conn, [], methods=LINK_METHODS | {"llm_extracted"}, invalidate=True)
    for table in (
        "kg_claim_evidence",
        "kg_claim",
        "learn_state",
        "learn_candidate_doc",
    ):
        conn.execute(f"DELETE FROM {table}")
    conn.execute("DELETE FROM kg_proposal WHERE status='pending'")
    conn.execute("UPDATE learn_generation SET active=NULL,candidate=NULL")
    if _table_exists(conn, "documents"):
        conn.execute(
            "DELETE FROM learn_section_state "
            "WHERE doc_id NOT IN (SELECT doc_id FROM documents)"
        )


def reconcile_knowledge_after_pod_change(
    conn: sqlite3.Connection,
    *,
    previous_generation: int,
    previous_knowledge_generation: int | None,
    source_generation: int,
    actor: str,
) -> bool:
    """Invalidate derived knowledge atomically when its true inputs changed.

    Returns True when the basis changed. Call inside the active transaction
    that owns the source change; this function never commits.
    """
    if not conn.in_transaction:
        raise RuntimeError("knowledge invalidation requires the source transaction")
    if not actor.strip():
        raise ValueError("knowledge invalidation actor cannot be empty")
    ensure_knowledge_state_table(conn)
    basis = compute_knowledge_basis(conn)
    row = conn.execute(
        f"SELECT basis_sha256 FROM {_STATE_TABLE} WHERE singleton_id=1"
    ).fetchone()
    previous_basis = None if row is None else str(row[0])
    changed = previous_basis != basis
    if changed:
        _clear_derived(conn)
        if _table_exists(
            conn, "documents"
        ) and "suggested_pod_ids" in _available_columns(conn, "documents"):
            conn.execute("UPDATE documents SET suggested_pod_ids=NULL")
        conn.execute(
            "UPDATE pod_registry_state SET knowledge_generation=NULL "
            "WHERE singleton_id=1"
        )
    elif (
        previous_knowledge_generation is not None
        and previous_knowledge_generation == previous_generation
    ):
        conn.execute(
            "UPDATE pod_registry_state SET knowledge_generation=? WHERE singleton_id=1",
            [source_generation],
        )
    conn.execute(
        f"""
        INSERT INTO {_STATE_TABLE} (singleton_id, basis_sha256, source_generation)
        VALUES (1, ?, ?)
        ON CONFLICT (singleton_id) DO UPDATE SET
            basis_sha256=excluded.basis_sha256,
            source_generation=excluded.source_generation,
            updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        [basis, source_generation],
    )
    return changed


def invalidate_knowledge_after_dependency_change(
    conn: sqlite3.Connection, *, actor: str, force: bool = False
) -> bool:
    """Invalidate derived knowledge after a corpus input changes.

    Call from the same SQLite transaction as a document insert/update/delete.
    Corpus changes do not advance the POD registry generation, but they still
    invalidate every derived edge, claim, proposal, and learn marker whose
    basis included the prior corpus.
    """
    if not conn.in_transaction:
        raise RuntimeError("knowledge invalidation requires the source transaction")
    if not actor.strip():
        raise ValueError("knowledge invalidation actor cannot be empty")
    if not _table_exists(conn, "pod_registry_state"):
        return False

    state = conn.execute(
        "SELECT source_generation FROM pod_registry_state WHERE singleton_id=1"
    ).fetchone()
    if state is None:
        return False
    generation = int(state[0])
    ensure_knowledge_state_table(conn)
    basis = compute_knowledge_basis(conn)
    row = conn.execute(
        f"SELECT basis_sha256 FROM {_STATE_TABLE} WHERE singleton_id=1"
    ).fetchone()
    previous_basis = None if row is None else str(row[0])
    changed = previous_basis != basis

    if changed or force:
        _clear_derived(conn)
        if _table_exists(
            conn, "documents"
        ) and "suggested_pod_ids" in _available_columns(conn, "documents"):
            conn.execute("UPDATE documents SET suggested_pod_ids=NULL")
        conn.execute(
            "UPDATE pod_registry_state SET knowledge_generation=NULL "
            "WHERE singleton_id=1"
        )

    conn.execute(
        f"""
        INSERT INTO {_STATE_TABLE} (singleton_id, basis_sha256, source_generation)
        VALUES (1, ?, ?)
        ON CONFLICT (singleton_id) DO UPDATE SET
            basis_sha256=excluded.basis_sha256,
            source_generation=excluded.source_generation,
            updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        [basis, generation],
    )
    return changed


def mark_knowledge_current(
    conn: sqlite3.Connection, expected_basis: str, *, candidate: str | None = None
) -> bool:
    """Mark knowledge fresh in the caller transaction if its inputs still match."""
    if not conn.in_transaction:
        raise RuntimeError("knowledge freshness update requires an active transaction")
    pending = None
    if _table_exists(conn, "learn_generation"):
        row = conn.execute(
            "SELECT candidate FROM learn_generation WHERE singleton_id=1"
        ).fetchone()
        pending = row[0] if row else None
    if candidate != pending:
        return False
    if (
        candidate is not None
        and _table_exists(conn, "documents")
        and conn.execute(
            "SELECT doc_id FROM documents EXCEPT SELECT doc_id "
            "FROM learn_candidate_doc WHERE generation=? LIMIT 1",
            (candidate,),
        ).fetchone()
    ):
        return False
    current_basis = compute_knowledge_basis(conn)
    if current_basis != expected_basis:
        return False
    state = conn.execute(
        "SELECT source_generation FROM pod_registry_state WHERE singleton_id=1"
    ).fetchone()
    if state is None:
        return False
    from esdc.knowledge.publication import advance_knowledge_revision

    advance_knowledge_revision(conn)
    if candidate is not None:
        conn.execute(
            "UPDATE learn_generation SET active=candidate,candidate=NULL,"
            "active_model=model_key WHERE candidate=?",
            (candidate,),
        )
    generation = int(state[0])
    ensure_knowledge_state_table(conn)
    conn.execute(
        f"""
        INSERT INTO {_STATE_TABLE} (singleton_id, basis_sha256, source_generation)
        VALUES (1, ?, ?)
        ON CONFLICT (singleton_id) DO UPDATE SET
            basis_sha256=excluded.basis_sha256,
            source_generation=excluded.source_generation,
            updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')
        """,
        [current_basis, generation],
    )
    conn.execute(
        "UPDATE pod_registry_state SET knowledge_generation=? WHERE singleton_id=1",
        [generation],
    )
    return True
