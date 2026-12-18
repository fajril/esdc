"""Bind the disposable DuckDB knowledge tables to a committed SQLite result."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import duckdb

from esdc.configs import Config
from esdc.data_cache import data_revision
from esdc.knowledge.guideline import default_guideline_path
from esdc.pod_registry.store import get_esdc_sqlite_path, get_sqlite_readonly_connection

MIRRORED_TABLES = ("kg_edge", "kg_claim")
_STALE = (
    "Knowledge projection is stale or unavailable. Run `esdc corpus sync` "
    "after a complete `esdc corpus learn`."
)


def advance_knowledge_revision(conn: sqlite3.Connection) -> None:
    """Version output changes in their transaction, even on identical inputs."""
    if not conn.in_transaction:
        raise RuntimeError("knowledge publication requires an active transaction")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS knowledge_revision ("
        "singleton_id INTEGER PRIMARY KEY CHECK (singleton_id = 1), "
        "revision TEXT NOT NULL)"
    )
    conn.execute(
        "INSERT INTO knowledge_revision VALUES (1, ?) "
        "ON CONFLICT(singleton_id) DO UPDATE SET revision = excluded.revision",
        [uuid4().hex],
    )


def knowledge_revision(conn: sqlite3.Connection) -> str | None:
    """Read the published result marker; older sources have no such marker."""
    if conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='knowledge_revision'"
    ).fetchone():
        row = conn.execute(
            "SELECT revision FROM knowledge_revision WHERE singleton_id=1"
        ).fetchone()
        if row is None or not row[0]:
            raise ValueError("missing knowledge revision")
        return str(row[0])
    return None


def _output_revision(conn: sqlite3.Connection) -> str:
    if revision := knowledge_revision(conn):
        return revision
    # Existing registries can be synced read-only before the next learn.
    # Their input hash alone cannot distinguish two forced extractions.
    digest = hashlib.sha256()
    for name in MIRRORED_TABLES:
        if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", [name]
        ).fetchone():
            digest.update(name.encode())
            for row in conn.execute(f'SELECT * FROM "{name}" ORDER BY rowid'):
                digest.update(repr(tuple(row)).encode())
    return digest.hexdigest()


def source_revision(path: Path, *, verify_basis: bool = True) -> str | None:
    """Read both the basis and the result identifier from one WAL snapshot."""
    from esdc.knowledge.freshness import (
        knowledge_freshness,
        knowledge_freshness_markers,
    )

    source = get_sqlite_readonly_connection(path)
    if source is None:
        return None
    with closing(source):
        source.execute("BEGIN")
        state = knowledge_freshness_markers(source)
        if not state.fresh or not state.stored_basis_sha256:
            return None
        if verify_basis and not knowledge_freshness(source).fresh:
            return None
        return f"{state.stored_basis_sha256}:{_output_revision(source)}"


@lru_cache(maxsize=16)
def _verified_source(
    path: Path, database_version: str, guideline: str, section_learning: bool
) -> str | None:
    # Rehash input rows only once per database/WAL and guideline revision.
    return source_revision(path)


def current_revision() -> str | None:
    """Return the verified SQLite knowledge revision for the current settings."""
    path = get_esdc_sqlite_path().resolve()
    return _verified_source(
        path,
        data_revision(path),
        data_revision(default_guideline_path()),
        Config.get_iris_config()["section_learning"],
    )


def _dependencies(conn: duckdb.DuckDBPyConnection, query: str) -> set[str]:
    try:
        return {name.casefold() for name in conn.get_table_names(query)}
    except duckdb.BinderException:
        # DuckDB's name extractor substitutes dummy columns. USING and
        # NATURAL JOIN (even inside views) need the real column names. Bind
        # the original query without running it; optimized plans can discard
        # scans entirely, e.g. COUNT(*) or a constant-false predicate.
        setting = conn.execute("SELECT current_setting('explain_output')").fetchone()
        if not setting:
            raise
        change = setting[0].casefold() != "all"
        try:
            if change:
                conn.execute("SET explain_output = 'all'")
            plans = dict(conn.execute("EXPLAIN (FORMAT JSON) " + query).fetchall())
        finally:
            if change:
                conn.execute("SET explain_output = ?", [setting[0]])
        if "logical_plan" not in plans:
            raise
        pending = json.loads(plans["logical_plan"])
        tables = set()
        while pending:
            node = pending.pop()
            pending.extend(node["children"])
            name = node["extra_info"].get("Table")
            if name:
                tables.add(name.rsplit(".", 1)[-1].strip('"').casefold())
            elif node["name"] == "SEQ_SCAN":
                raise
        return tables


def require_current_projection(
    conn: duckdb.DuckDBPyConnection, query: str
) -> str | None:
    """Check physical dependencies, including nested views, before cache lookup."""
    tables = _dependencies(conn, query)
    if "knowledge_dossiers" in tables:
        # The dossier cache is not part of refresh_all. Its source hash must
        # be verified per POD by get_dossier(), even after a successful sync.
        raise RuntimeError("Use explore_entity for source-verified POD dossiers.")
    if tables.isdisjoint(MIRRORED_TABLES):
        return None
    try:
        row = conn.execute("SELECT revision FROM _knowledge_publication").fetchone()
        if row and row[0] and row[0] == current_revision():
            return str(row[0])
    except (duckdb.Error, sqlite3.Error, OSError, ValueError, TypeError) as exc:
        raise RuntimeError(_STALE) from exc
    raise RuntimeError(_STALE)


def verify_read_revision(revision: str | None) -> None:
    """Discard results if a concurrent source publication overtook the read."""
    if revision is not None and revision != current_revision():
        raise RuntimeError(_STALE)
