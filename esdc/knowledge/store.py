"""SQLite-backed store for learned knowledge: edges, claims, proposals, state.

Relational tables in esdc.sqlite are the source of truth; the LadybugDB
instance graph used by chat is rebuilt from them at startup and is fully
disposable.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from functools import wraps
from typing import Any

from esdc.knowledge import evidence
from esdc.knowledge.publication import advance_knowledge_revision

_DDL = """
CREATE TABLE IF NOT EXISTS kg_edge (
    src_type   TEXT NOT NULL,
    src_id     TEXT NOT NULL,
    rel        TEXT NOT NULL,
    dst_type   TEXT NOT NULL,
    dst_id     TEXT NOT NULL,
    confidence REAL NOT NULL DEFAULT 1.0,
    method     TEXT NOT NULL,
    evidence   TEXT,
    learned_at TEXT DEFAULT (datetime('now')),
    valid_from TEXT,
    valid_to   TEXT,
    properties_json TEXT,
    UNIQUE (src_type, src_id, rel, dst_type, dst_id)
);
CREATE INDEX IF NOT EXISTS idx_kg_edge_src ON kg_edge (src_type, src_id);
CREATE INDEX IF NOT EXISTS idx_kg_edge_dst ON kg_edge (dst_type, dst_id);

CREATE TABLE IF NOT EXISTS kg_claim (
    claim_id     INTEGER PRIMARY KEY,
    doc_id       TEXT NOT NULL,
    claim_type   TEXT NOT NULL,
    subject_type TEXT,
    subject_id   TEXT,
    predicate    TEXT NOT NULL,
    value_json   TEXT NOT NULL,
    evidence     TEXT,
    confidence   REAL NOT NULL DEFAULT 0.7,
    learned_at   TEXT DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_kg_claim_doc ON kg_claim (doc_id);
CREATE INDEX IF NOT EXISTS idx_kg_claim_subject
    ON kg_claim (subject_type, subject_id);
CREATE TABLE IF NOT EXISTS kg_claim_evidence (
    claim_id INTEGER NOT NULL REFERENCES kg_claim(claim_id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL, section_id TEXT NOT NULL,
    start_char INTEGER NOT NULL, end_char INTEGER NOT NULL, quote TEXT NOT NULL,
    PRIMARY KEY(claim_id, section_id, start_char, end_char)
);
CREATE INDEX IF NOT EXISTS idx_claim_location_doc ON kg_claim_evidence(doc_id);
CREATE TABLE IF NOT EXISTS learn_section_state (
    doc_id TEXT NOT NULL, file_hash TEXT NOT NULL, section_id TEXT NOT NULL,
    start_char INTEGER NOT NULL, end_char INTEGER NOT NULL,
    input_hash TEXT NOT NULL, result_json TEXT NOT NULL,
    PRIMARY KEY(doc_id,file_hash,section_id,start_char,end_char,input_hash)
);
CREATE INDEX IF NOT EXISTS idx_section_input ON learn_section_state(doc_id,input_hash);
CREATE TABLE IF NOT EXISTS learn_generation (
    singleton_id INTEGER PRIMARY KEY CHECK(singleton_id=1),
    active TEXT, candidate TEXT, basis TEXT, model_key TEXT, active_model TEXT
);
CREATE TABLE IF NOT EXISTS learn_candidate_doc (
    generation TEXT NOT NULL, doc_id TEXT NOT NULL,
    result_json TEXT NOT NULL, PRIMARY KEY(generation,doc_id)
);

CREATE TABLE IF NOT EXISTS kg_proposal (
    id             INTEGER PRIMARY KEY,
    proposal_type  TEXT NOT NULL,
    name           TEXT NOT NULL,
    evidence_count INTEGER NOT NULL DEFAULT 0,
    sample_doc_ids TEXT NOT NULL DEFAULT '[]',
    status         TEXT NOT NULL DEFAULT 'pending',
    UNIQUE (proposal_type, name)
);

CREATE TABLE IF NOT EXISTS learn_state (
    doc_id      TEXT PRIMARY KEY,
    source_hash TEXT NOT NULL,
    basis_sha256 TEXT,
    learned_at  TEXT DEFAULT (datetime('now'))
);
"""

ENTITY_TYPES = ("document", "pod", "project", "field", "working_area")
RELATIONS = (
    "ABOUT_POD",
    "ABOUT_FIELD",
    "ABOUT_WK",
    "ABOUT_PROJECT",
    "HAS_PROJECT",
    "REVISES",
    "SUPERSEDES",
    "IN_FIELD",
    "IN_WK",
)


@dataclass(frozen=True)
class Edge:
    src_type: str
    src_id: str
    rel: str
    dst_type: str
    dst_id: str
    confidence: float = 1.0
    method: str = ""
    evidence: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    properties_json: str | None = None
    source: str = ""
    evidence_date: str | None = None
    time_status: str | None = None


@dataclass(frozen=True)
class Claim:
    doc_id: str
    claim_type: str
    predicate: str
    value: Any
    subject_type: str | None = None
    subject_id: str | None = None
    evidence: str | None = None
    confidence: float = 0.7
    locations: tuple[tuple[str, int, int, str], ...] = ()
    qualifiers: str | None = None


def _rollback_owned(method):
    """A failed standalone write must not leave a pending revision or partial rows."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        owned = not self._conn.in_transaction
        try:
            return method(self, *args, **kwargs)
        except BaseException:
            if owned:
                self._conn.rollback()
            raise

    return wrapped


def _snapshot(method):
    """Read the freshness marker, projection and all locations together."""

    @wraps(method)
    def wrapped(self, *args, **kwargs):
        if self._conn.in_transaction:
            return method(self, *args, **kwargs)
        self._conn.execute("BEGIN")
        try:
            return method(self, *args, **kwargs)
        finally:
            self._conn.rollback()

    return wrapped


class KnowledgeStore:
    """CRUD over kg_edge / kg_claim / kg_proposal / learn_state."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        *,
        allow_stale: bool = False,
        revision_managed: bool = False,
    ) -> None:
        self._conn = conn
        self._allow_stale = allow_stale
        self._revision_managed = revision_managed

    def begin_change(self) -> None:
        if not self._conn.in_transaction:
            self._conn.execute("BEGIN IMMEDIATE")
        if not self._revision_managed:
            advance_knowledge_revision(self._conn)

    def _readable(self) -> bool:
        if self._allow_stale:
            return True
        from esdc.knowledge.freshness import knowledge_freshness

        return knowledge_freshness(self._conn).fresh

    def ensure_tables(self, *, commit: bool = True) -> None:
        # executescript commits any pending transaction before it runs. Execute
        # each DDL statement separately so source-change invalidation can own
        # schema initialization and data deletion in one SQLite transaction.
        for statement in (_DDL + evidence.DDL).split(";"):
            if statement.strip():
                self._conn.execute(statement)
        self._migrate_kg_edge()
        if "qualifiers_json" not in {
            r[1] for r in self._conn.execute("PRAGMA table_info(kg_claim)")
        }:
            self._conn.execute("ALTER TABLE kg_claim ADD COLUMN qualifiers_json TEXT")
        self._migrate_learn_state()
        if commit:
            self._conn.commit()

    def _migrate_kg_edge(self) -> None:
        existing = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(kg_edge)").fetchall()
        }
        for column in ("valid_from", "valid_to", "properties_json", "edge_id"):
            if column not in existing:
                self._conn.execute(f"ALTER TABLE kg_edge ADD COLUMN {column} TEXT")
        self._conn.execute(
            "CREATE UNIQUE INDEX IF NOT EXISTS idx_edge_id ON kg_edge(edge_id)"
        )

    def _migrate_learn_state(self) -> None:
        existing = {
            row[1]
            for row in self._conn.execute("PRAGMA table_info(learn_state)").fetchall()
        }
        if "basis_sha256" not in existing:
            self._conn.execute("ALTER TABLE learn_state ADD COLUMN basis_sha256 TEXT")
        if "active_model" not in {
            row[1] for row in self._conn.execute("PRAGMA table_info(learn_generation)")
        }:
            self._conn.execute(
                "ALTER TABLE learn_generation ADD COLUMN active_model TEXT"
            )

    # -- edges ------------------------------------------------------------

    @_rollback_owned
    def upsert_edges(self, edges: list[Edge], *, commit: bool = True) -> int:
        if edges:
            self.begin_change()
            evidence.reconcile(self._conn, edges)
        if commit:
            self._conn.commit()
        return len(edges)

    @_rollback_owned
    def delete_doc_edges(
        self,
        doc_id: str,
        *,
        method: str | None = None,
        commit: bool = True,
    ) -> int:
        self.begin_change()
        _, removed = evidence.reconcile(
            self._conn, [], document=doc_id, methods={method} if method else None
        )
        if commit:
            self._conn.commit()
        return removed

    @_snapshot
    def edges_for(self, entity_type: str, entity_id: str) -> list[Edge]:
        if not self._readable():
            return []
        rows = self._conn.execute(
            """
            SELECT src_type, src_id, rel, dst_type, dst_id,
                   confidence, method, evidence,
                   valid_from, valid_to, properties_json
            FROM kg_edge
            WHERE (src_type = ? AND src_id = ?) OR (dst_type = ? AND dst_id = ?)
            ORDER BY rel, confidence DESC
            """,
            (entity_type, entity_id, entity_type, entity_id),
        ).fetchall()
        return [Edge(*row) for row in rows]

    # -- claims -----------------------------------------------------------

    @_rollback_owned
    def replace_claims(
        self, doc_id: str, claims: list[Claim], *, commit: bool = True
    ) -> int:
        self.begin_change()
        self._conn.execute("DELETE FROM kg_claim_evidence WHERE doc_id=?", (doc_id,))
        self._conn.execute("DELETE FROM kg_claim WHERE doc_id = ?", (doc_id,))
        for c in claims:
            if c.doc_id != doc_id:
                raise ValueError("claim document mismatch")
            row = self._conn.execute(
                """
            INSERT INTO kg_claim
                (doc_id, claim_type, subject_type, subject_id,
                 predicate, value_json, evidence, confidence, qualifiers_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
                (
                    c.doc_id,
                    c.claim_type,
                    c.subject_type,
                    c.subject_id,
                    c.predicate,
                    json.dumps(c.value, ensure_ascii=False),
                    c.evidence,
                    c.confidence,
                    c.qualifiers,
                ),
            )
            self._conn.executemany(
                "INSERT INTO kg_claim_evidence VALUES(?,?,?,?,?,?)",
                [(row.lastrowid, doc_id, *loc) for loc in c.locations],
            )
        if commit:
            self._conn.commit()
        return len(claims)

    def _claim_rows(self, where: str, params: tuple[Any, ...]) -> list[Claim]:
        rows = self._conn.execute(
            f"""
            SELECT doc_id, claim_type, predicate, value_json,
                   subject_type, subject_id, evidence, confidence,
                   claim_id, qualifiers_json
            FROM kg_claim WHERE {where}
            """,
            params,
        ).fetchall()
        return [
            Claim(
                r[0],
                r[1],
                r[2],
                json.loads(r[3]),
                r[4],
                r[5],
                r[6],
                r[7],
                tuple(
                    tuple(loc)
                    for loc in self._conn.execute(
                        "SELECT section_id,start_char,end_char,quote "
                        "FROM kg_claim_evidence "
                        "WHERE claim_id=? ORDER BY start_char,end_char",
                        (r[8],),
                    )
                ),
                r[9],
            )
            for r in rows
        ]

    @_snapshot
    def claims_for(self, subject_type: str, subject_id: str) -> list[Claim]:
        if not self._readable():
            return []
        return self._claim_rows(
            "subject_type = ? AND subject_id = ?", (subject_type, subject_id)
        )

    @_snapshot
    def claims_for_doc(self, doc_id: str) -> list[Claim]:
        if not self._readable():
            return []
        return self._claim_rows("doc_id = ?", (doc_id,))

    # -- proposals --------------------------------------------------------

    @_rollback_owned
    def bump_proposal(
        self, proposal_type: str, name: str, doc_id: str, *, commit: bool = True
    ) -> None:
        self.begin_change()
        row = self._conn.execute(
            "SELECT sample_doc_ids FROM kg_proposal "
            "WHERE proposal_type = ? AND name = ?",
            (proposal_type, name),
        ).fetchone()
        if row is None:
            self._conn.execute(
                "INSERT INTO kg_proposal "
                "(proposal_type, name, evidence_count, sample_doc_ids) "
                "VALUES (?, ?, 1, ?)",
                (proposal_type, name, json.dumps([doc_id])),
            )
        else:
            docs = set(json.loads(row[0]))
            if doc_id in docs:
                if commit:
                    self._conn.commit()
                return
            docs.add(doc_id)
            self._conn.execute(
                "UPDATE kg_proposal SET evidence_count = ?, sample_doc_ids = ? "
                "WHERE proposal_type = ? AND name = ?",
                (len(docs), json.dumps(sorted(docs)), proposal_type, name),
            )
        if commit:
            self._conn.commit()

    @_snapshot
    def pending_proposals(self) -> list[dict[str, Any]]:
        if not self._readable():
            return []
        rows = self._conn.execute(
            "SELECT proposal_type, name, evidence_count, sample_doc_ids "
            "FROM kg_proposal WHERE status = 'pending' "
            "ORDER BY evidence_count DESC"
        ).fetchall()
        return [
            {
                "proposal_type": r[0],
                "name": r[1],
                "evidence_count": r[2],
                "sample_doc_ids": json.loads(r[3]),
            }
            for r in rows
        ]

    # -- learn state ------------------------------------------------------

    def needs_learn(
        self, doc_id: str, source_hash: str, basis_sha256: str | None = None
    ) -> bool:
        row = self._conn.execute(
            "SELECT source_hash, basis_sha256 FROM learn_state WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        return (
            row is None
            or row[0] != source_hash
            or (basis_sha256 is not None and row[1] != basis_sha256)
        )

    @_rollback_owned
    def mark_learned(
        self,
        doc_id: str,
        source_hash: str,
        *,
        basis_sha256: str | None = None,
        commit: bool = True,
    ) -> None:
        self.begin_change()
        self._conn.execute(
            "INSERT INTO learn_state (doc_id, source_hash, basis_sha256) "
            "VALUES (?, ?, ?) "
            "ON CONFLICT (doc_id) DO UPDATE SET "
            "source_hash = excluded.source_hash, "
            "basis_sha256 = excluded.basis_sha256, "
            "learned_at = datetime('now')",
            (doc_id, source_hash, basis_sha256),
        )
        if commit:
            self._conn.commit()

    def learned_count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM learn_state").fetchone()[0])
