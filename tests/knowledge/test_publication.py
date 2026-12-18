"""Knowledge publications across SQLite, DuckDB, cache and SQL views."""

from __future__ import annotations

import hashlib
import json
import time
from contextlib import closing
from unittest.mock import patch

import duckdb
import pytest
from typer.testing import CliRunner

from esdc.chat import tools
from esdc.configs import Config
from esdc.corpus import mirror
from esdc.corpus.store import _SQLITE_DOC_DDL
from esdc.esdc import app
from esdc.knowledge.learn import LearnReport, run_learn
from esdc.knowledge.publication import advance_knowledge_revision, source_revision
from esdc.metrics import RequestMetrics, current_request
from esdc.pod_registry.store import get_sqlite_writer_connection

_QUERY = "SELECT value_json FROM kg_claim WHERE predicate='status'"
_VIEW = "SELECT * FROM status_view"
_JOIN = "SELECT * FROM joined_status"


@pytest.fixture
def pair(tmp_path, monkeypatch):
    database = tmp_path / "esdc.duckdb"
    source = tmp_path / "esdc.sqlite"
    monkeypatch.setattr(Config, "get_db_dir", lambda: tmp_path)
    monkeypatch.setattr(Config, "get_chat_db_path", lambda: database)
    monkeypatch.setattr(Config, "get_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(tools, "_sql_cache", None)
    monkeypatch.setattr(tools, "_tool_cache", None)
    monkeypatch.setenv("ESDC_SQL_CACHE_TTL", "600")
    with closing(get_sqlite_writer_connection(source)) as conn:
        text = "The status was pending before it became approved."
        digest = hashlib.sha256(text.encode()).hexdigest()
        conn.execute(_SQLITE_DOC_DDL)
        conn.execute(
            "INSERT INTO documents(doc_id, file_name, file_path, file_hash, "
            "doc_type, markdown, extraction_method, embedding_model) "
            "VALUES (?, 'one.md', 'one.md', ?, 'letter', ?, 'native', 'local')",
            (digest[:16], digest, text),
        )
        conn.commit()

        def learn(status: str):
            claim = {
                "type": "issue",
                "predicate": "status",
                "value": status,
                "evidence": text,
            }
            with duckdb.connect(str(database)) as target:
                report = run_learn(
                    sqlite_conn=conn,
                    duck_conn=target,
                    llm_caller=lambda _: json.dumps({"claims": [claim]}),
                    force=True,
                    progress=False,
                )
            assert not report.docs_failed
            assert json.loads(conn.execute(_QUERY).fetchone()[0]) == status
            return report

        learn("pending")
        with duckdb.connect(str(database)) as target:
            target.execute(f"CREATE VIEW statuses AS {_QUERY}")
            target.execute("CREATE VIEW status_view AS SELECT * FROM statuses")
            target.execute(
                "CREATE VIEW joined_status AS SELECT value_json FROM kg_claim "
                "JOIN documents USING (doc_id)"
            )
        try:
            yield conn, learn, database, source
        finally:
            if tools._sql_cache is not None:
                tools._sql_cache.close()
            if tools._tool_cache is not None:
                tools._tool_cache.close()


async def test_force_failure_refuses_cached_and_uncached_reads_until_sync(pair):
    _, learn, database, source = pair
    token = current_request.set(RequestMetrics(time.monotonic(), {}))

    async def read(query: str) -> str:
        return await tools.execute_sql.ainvoke({"query": query})

    try:
        before = source_revision(source)
        assert before
        for query in (_QUERY, _VIEW, _JOIN):
            assert "pending" in await read(query)
        assert "kg_claim (1 rows)" in await tools.list_tables.ainvoke({})
        with patch.object(mirror, "refresh_all", side_effect=RuntimeError("locked")):
            report = learn("approved")
        assert report.projection_error and "locked" in report.projection_error
        assert source_revision(source) not in (None, before)
        hits = tools._get_cache().stats()
        for query in (
            _QUERY,
            _VIEW,
            _JOIN,
            "SELECT count(*) FROM joined_status WHERE false",
            "SELECT * FROM statuses NATURAL JOIN status_view",
            'SELECT * FROM main."KG_CLAIM"',
            "SELECT count(*) FROM kg_edge",
            "SELECT * FROM query_table('status_view')",
            "SELECT (SELECT max(value_json) FROM status_view)",
        ):
            result = await read(query)
            assert "stale" in result and "pending" not in result
        assert tools._get_cache().stats() == hits
        assert "kg_claim (stale" in await tools.list_tables.ainvoke({})
        assert "unrelated" in await read("SELECT 'unrelated'")
        with duckdb.connect(str(database)) as target:
            mirror.refresh_all(target, source)
        assert "approved" in await read(_VIEW)
        assert "approved" in await read(_QUERY)
    finally:
        current_request.reset(token)


def test_rollback_and_raw_edit_are_detected_without_mirror_changes(pair):
    conn, _, _, source = pair
    revision = source_revision(source)
    assert revision
    conn.execute("BEGIN IMMEDIATE")
    advance_knowledge_revision(conn)
    conn.rollback()
    assert source_revision(source) == revision
    assert "pending" in tools._execute_sql_sync(_VIEW)
    conn.execute("UPDATE documents SET markdown='Replaced'")
    conn.commit()
    assert "stale" in tools._execute_sql_sync(_VIEW)


def test_late_publication_cannot_authorize_an_earlier_copy(pair, monkeypatch):
    conn, _, database, source = pair
    refresh = mirror.refresh_registry

    def concurrent_learn(*args):
        copied = refresh(*args)
        conn.execute("BEGIN IMMEDIATE")
        advance_knowledge_revision(conn)
        conn.commit()
        return copied

    monkeypatch.setattr(mirror, "refresh_registry", concurrent_learn)
    with (
        duckdb.connect(str(database)) as target,
        pytest.raises(RuntimeError, match="changed during publication"),
    ):
        mirror.refresh_all(target, source)
    assert "stale" in tools._execute_sql_sync(_VIEW)


def test_changed_during_read_is_not_cached(pair, monkeypatch):
    conn, _, _, _ = pair
    preview = tools.fetch_preview

    def race(*args):
        result = preview(*args)
        conn.execute("BEGIN IMMEDIATE")
        advance_knowledge_revision(conn)
        conn.commit()
        return result

    monkeypatch.setattr(tools, "fetch_preview", race)
    assert "stale" in tools._execute_sql_sync(_QUERY)
    assert not list(tools._get_cache().iterkeys())


def test_cli_distinguishes_publication_failure_from_extraction():
    report = LearnReport(docs_total=1, docs_processed=1, projection_error="locked")
    with patch("esdc.knowledge.learn.run_learn", return_value=report):
        result = CliRunner().invoke(app, ["corpus", "learn"])
    assert result.exit_code == 1
    assert "locked" in result.output and "corpus sync" in result.output
    assert "1 processed" in result.output


def test_cli_reports_an_incomplete_generation():
    report = LearnReport(docs_total=2, docs_processed=1, docs_failed=1)
    with patch("esdc.knowledge.learn.run_learn", return_value=report):
        result = CliRunner().invoke(app, ["corpus", "learn"])
    assert result.exit_code == 1
    assert "No new generation published" in result.output


def test_rollback_switch_invalidates_warm_knowledge_reads(pair, monkeypatch):
    settings = Config.get_iris_config()
    assert "pending" in tools._execute_sql_sync(_QUERY)
    monkeypatch.setattr(
        Config, "get_iris_config", lambda: {**settings, "section_learning": False}
    )
    assert "stale" in tools._execute_sql_sync(_QUERY)


def test_cli_recovery_previews_and_resynchronizes_unchanged_sources(pair, monkeypatch):
    conn, learn, database, source = pair
    monkeypatch.setattr(Config, "get_db_file", lambda: database)
    runner = CliRunner()
    cmd = ["corpus", "restore-knowledge"]
    assert runner.invoke(app, cmd).exit_code == 1
    learn("approved")
    before = source_revision(source)
    preview = runner.invoke(app, cmd)
    assert preview.exit_code == 0 and "--apply" in preview.output
    assert source_revision(source) == before
    assert "approved" in tools._execute_sql_sync(_VIEW)
    restored = runner.invoke(app, [*cmd, "--apply"])
    assert restored.exit_code == 0, restored.output
    assert source_revision(source) not in (None, before)
    assert "pending" in tools._execute_sql_sync(_VIEW)
    assert conn.execute("SELECT count(*) FROM documents").fetchone()[0] == 1
    assert runner.invoke(app, [*cmd, "--apply"]).exit_code == 1
