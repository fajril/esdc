"""Durable candidate documents, with a single transactional publication boundary."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from uuid import uuid4

from esdc.knowledge.evidence import LINK_METHODS, reconcile
from esdc.knowledge.freshness import (
    BasisGuard,
    archive_generation,
    compute_knowledge_basis,
    mark_knowledge_current,
)
from esdc.knowledge.linker import run_deterministic_linking
from esdc.knowledge.publication import advance_knowledge_revision
from esdc.knowledge.store import Claim, Edge, KnowledgeStore


@contextmanager
def write(conn: sqlite3.Connection):
    conn.execute("BEGIN IMMEDIATE")
    try:
        yield
        conn.commit()
    except BaseException:
        conn.rollback()
        raise


def start(conn: sqlite3.Connection, basis: str, model_key: str, force: bool) -> str:
    """Fence earlier writers; resume only a matching, incomplete inventory."""
    generation = uuid4().hex
    row = conn.execute(
        "SELECT candidate FROM learn_generation WHERE basis=? AND model_key=?",
        (basis, model_key),
    ).fetchone()
    if row and row[0] and not force:
        conn.execute(
            "UPDATE learn_candidate_doc SET generation=? WHERE generation=?",
            (generation, row[0]),
        )
    else:
        conn.execute("DELETE FROM learn_candidate_doc")
    if force:
        conn.execute("DELETE FROM learn_section_state")
    conn.execute(
        """INSERT INTO learn_generation(singleton_id,candidate,basis,model_key)
           VALUES(1,?,?,?) ON CONFLICT(singleton_id) DO UPDATE SET
           candidate=excluded.candidate,basis=excluded.basis,model_key=excluded.model_key""",
        (generation, basis, model_key),
    )
    return generation


def check_candidate(
    conn: sqlite3.Connection,
    generation: str,
    basis: str,
    guard: BasisGuard | None = None,
) -> None:
    if not conn.execute(
        "SELECT 1 FROM learn_generation WHERE candidate=? AND basis=?",
        (generation, basis),
    ).fetchone() or (guard is not None and not guard.matches(basis)):
        raise RuntimeError("knowledge dependencies or candidate changed while learning")


def _apply(
    conn: sqlite3.Connection,
    store: KnowledgeStore,
    doc_id: str,
    payload: dict,
    basis: str,
) -> None:
    reconcile(
        conn,
        [Edge(**e) for e in payload["edges"]],
        methods={"llm_extracted"},
        document=doc_id,
    )
    store.replace_claims(doc_id, [Claim(**c) for c in payload["claims"]], commit=False)
    for unknown in payload["proposals"]:
        store.bump_proposal(unknown["kind"], unknown["name"], doc_id, commit=False)
    store.mark_learned(doc_id, payload["source_hash"], basis_sha256=basis, commit=False)


def stage(
    conn: sqlite3.Connection,
    store: KnowledgeStore,
    generation: str,
    basis: str,
    doc_id: str,
    payload: dict,
    fresh: bool,
) -> None:
    # Validate result constraints against the actual schema. Only the candidate
    # and (on a stale source) the compatibility progress marker survive.
    conn.execute("SAVEPOINT validate_document")
    _apply(conn, store, doc_id, payload, basis)
    conn.execute("ROLLBACK TO validate_document")
    conn.execute("RELEASE validate_document")
    if not fresh:
        advance_knowledge_revision(conn)
        store.mark_learned(
            doc_id, payload["source_hash"], basis_sha256=basis, commit=False
        )
    conn.execute(
        "INSERT INTO learn_candidate_doc VALUES(?,?,?)",
        (generation, doc_id, json.dumps(payload, allow_nan=False)),
    )


def publish(conn, duck_conn, store, generation, basis, doc_ids):
    with write(conn):
        check_candidate(conn, generation, basis)
        staged = {
            r[0]
            for r in conn.execute(
                "SELECT doc_id FROM learn_candidate_doc WHERE generation=?",
                (generation,),
            )
        }
        if staged != doc_ids:
            raise RuntimeError("incomplete candidate inventory")
        archive_generation(conn)
        if not mark_knowledge_current(conn, basis, candidate=generation):
            raise RuntimeError("knowledge inputs changed before publication")
        report = run_deterministic_linking(conn, duck_conn, store, commit=False)
        conn.execute("DELETE FROM kg_proposal WHERE status='pending'")
        for doc_id, raw in conn.execute(
            "SELECT doc_id,result_json FROM learn_candidate_doc "
            "WHERE generation=? ORDER BY doc_id",
            (generation,),
        ):
            _apply(conn, store, doc_id, json.loads(raw), basis)
        conn.execute("DELETE FROM learn_candidate_doc")
        if compute_knowledge_basis(conn) != basis:
            raise RuntimeError("knowledge inputs changed during publication")
    return report


def restorable_generation(conn: sqlite3.Connection) -> sqlite3.Row | tuple | None:
    """Return a different archived generation only for the exact current inputs."""
    if not conn.in_transaction:
        raise RuntimeError("recovery preview requires a snapshot")
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' "
        "AND name='previous_learn_generation'"
    ).fetchone():
        return None
    previous = conn.execute(
        "SELECT active,basis,active_model FROM previous_learn_generation "
        "WHERE active IS NOT NULL AND active IS NOT "
        "(SELECT active FROM learn_generation WHERE singleton_id=1)"
    ).fetchone()
    if previous is None or compute_knowledge_basis(conn) != previous[1]:
        return None
    return previous


def restore_previous_generation(conn: sqlite3.Connection) -> bool:
    """Restore the preceding complete output only when its inputs still match.

    The caller owns the transaction and the subsequent projection refresh.
    Manual supports and proposal decisions survive a rollback of learned output.
    """
    if not conn.in_transaction:
        raise RuntimeError("recovery requires an active transaction")
    previous = restorable_generation(conn)
    if previous is None:
        return False
    conn.execute("SAVEPOINT recover_generation")
    try:
        conn.execute("UPDATE learn_generation SET candidate=NULL")
        if not mark_knowledge_current(conn, previous[1]):
            raise RuntimeError("knowledge inputs changed during recovery")
        conn.execute(
            "UPDATE learn_generation SET active=?,basis=?,active_model=?,"
            "model_key=?,candidate=NULL",
            (*previous, previous[2]),
        )
        for table in (
            "learn_candidate_doc",
            "learn_section_state",
            "kg_claim_evidence",
            "kg_claim",
            "learn_state",
        ):
            conn.execute(f"DELETE FROM {table}")
        for table in ("kg_claim", "kg_claim_evidence", "learn_state"):
            conn.execute(f"INSERT INTO {table} SELECT * FROM previous_{table}")
        conn.execute("DELETE FROM kg_proposal WHERE status='pending'")
        conn.execute(
            "INSERT OR IGNORE INTO kg_proposal "
            "(proposal_type,name,evidence_count,sample_doc_ids,status) "
            "SELECT proposal_type,name,evidence_count,sample_doc_ids,status "
            "FROM previous_kg_proposal WHERE status='pending'"
        )
        rows = conn.execute(
            "SELECT src_type,src_id,rel,dst_type,dst_id,confidence,method,evidence,"
            "valid_from,valid_to,properties_json,source,evidence_date,time_status "
            "FROM previous_kg_edge_evidence WHERE retired_at IS NULL"
        )
        methods = LINK_METHODS | {"llm_extracted"}
        reconcile(conn, [Edge(*r) for r in rows if r[6] in methods], methods=methods)
    except BaseException:
        conn.execute("ROLLBACK TO recover_generation")
        raise
    finally:
        conn.execute("RELEASE recover_generation")
    return True
