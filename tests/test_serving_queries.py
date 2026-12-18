"""Data-plane behavior with a persistent tool cache and real read-only DuckDB."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import diskcache
import duckdb
import pytest
from pydantic import ValidationError

import esdc.chat.tools as tools
from esdc.chat.tool_output import MAX_TOOL_RESULT_CHARS, tool_result
from esdc.configs import Config
from esdc.data_cache import bump_data_revision
from esdc.metrics import RequestMetrics, current_request
from esdc.query_results import fetch_preview

QUERY = "SELECT val FROM items"


def _seed(path: Path, value: str) -> None:
    with duckdb.connect(str(path)) as conn:
        conn.execute("CREATE TABLE items(val VARCHAR)")
        conn.execute("INSERT INTO items VALUES (?)", [value])


@pytest.fixture
def db(tmp_path, monkeypatch):
    path = tmp_path / "a.duckdb"
    _seed(path, "first")
    monkeypatch.setattr(Config, "get_chat_db_path", lambda: path)
    monkeypatch.setattr(Config, "get_db_file", lambda: path)
    monkeypatch.setattr(Config, "get_cache_dir", lambda: tmp_path / "cache")
    monkeypatch.setattr(tools, "_sql_cache", None)
    monkeypatch.setattr(tools, "_tool_cache", None)
    yield path
    for cache in (tools._sql_cache, tools._tool_cache):
        if cache is not None:
            cache.close()


def test_live_handle_does_not_mix_paths_generations_or_missing_files(db):
    other = db.with_name("b.duckdb")
    _seed(other, "second")
    assert "first" in tools._execute_sql_sync(QUERY)
    assert "second" in tools._execute_sql_sync(QUERY, str(other))
    cache = tools._get_cache()
    assert cache.stats() == (0, 2)
    assert "first" in tools._execute_sql_sync(QUERY, str(db))
    assert cache.stats() == (1, 2)
    with duckdb.connect(str(db)) as writer:
        writer.execute("UPDATE items SET val = 'third'")
    assert "third" in tools._execute_sql_sync(QUERY)
    old_key = tools._get_cache_key(QUERY)
    bump_data_revision(db)
    assert old_key != tools._get_cache_key(QUERY)
    assert "third" in tools._execute_sql_sync(QUERY)
    other.replace(db)
    assert "second" in tools._execute_sql_sync(QUERY)
    db.unlink()
    assert "Database file not found" in tools._execute_sql_sync(QUERY)


async def test_serving_rejects_database_override_before_cache_lookup(db):
    other = db.with_name("b.duckdb")
    _seed(other, "second")
    assert "second" in tools._execute_sql_sync(QUERY, str(other))
    cache = tools._get_cache()
    stats = cache.stats()
    token = current_request.set(RequestMetrics(time.monotonic(), {}))
    try:
        result = await tools.execute_sql.ainvoke(
            {"query": QUERY, "db_path": str(other)}
        )
        assert result == "Error: Only the configured chat database is available."
        assert cache.stats() == stats
        assert "first" in await tools.execute_sql.ainvoke({"query": QUERY})
    finally:
        current_request.reset(token)


async def test_serving_sql_isolated_from_local_files_and_other_readers(db):
    from esdc.dbmanager import get_duckdb_connection

    external = db.with_name("local.csv")
    external.write_text("val\noutside-value\n")
    filename = str(external).replace("'", "''")
    with duckdb.connect(str(db)) as writer:
        writer.execute(
            f"CREATE VIEW local_view AS SELECT * FROM read_csv('{filename}')"
        )
        writer.execute("LOAD vss; SET hnsw_enable_experimental_persistence = true")
        writer.execute(
            "CREATE TABLE vectors(v FLOAT[2]); INSERT INTO vectors VALUES ([1,2])"
        )
        writer.execute("CREATE INDEX ix ON vectors USING HNSW(v)")
    # Even a simple SELECT over a local view can reference an external file.
    query = "SELECT val FROM local_view"
    assert "outside-value" in tools._execute_sql_sync(query)
    token = current_request.set(RequestMetrics(time.monotonic(), {}))
    try:
        with get_duckdb_connection(db) as other:
            for statement in (query, f"SELECT * FROM read_csv('{filename}')"):
                result = await tools.execute_sql.ainvoke({"query": statement})
                assert "Permission Error" in result and "outside-value" not in result
            with tools.get_db_connection(str(db), isolated=True) as isolated:
                assert isolated.execute("SELECT v FROM vectors").fetchone() == ((1, 2),)
                with pytest.raises(duckdb.Error):
                    isolated.execute("DELETE FROM items")
                with pytest.raises(duckdb.Error):
                    isolated.execute("SET enable_external_access=true")
                assert other.execute(
                    "SELECT current_setting('enable_external_access')"
                ).fetchone() == (True,)
                other.execute("LOAD spatial")
        assert "first" in await tools.execute_sql.ainvoke({"query": QUERY})
    finally:
        current_request.reset(token)
    with duckdb.connect(str(db)) as writer:
        writer.execute("LOAD vss")
        writer.execute("INSERT INTO items VALUES ('after isolated reads')")


def test_invalidation_leaves_existing_diskcache_handles_usable(db):
    from esdc.dbmanager import invalidate_sql_cache

    tools._execute_sql_sync(QUERY)
    tools.list_tables.invoke({})
    for cache, invalidate in (
        (tools._get_cache(), invalidate_sql_cache),
        (tools._get_tool_cache(), tools.invalidate_tool_cache),
    ):
        with diskcache.Cache(cache.directory) as reader:
            assert list(reader.iterkeys())
            invalidate()
            assert not list(reader.iterkeys())
            reader["after"] = 123
            assert cache.get("after") == 123


def test_invalidation_only_clears_active_cache_directory(db, monkeypatch):
    first = tools._get_cache()
    first.set("keep", "other directory")
    new_root = db.parent / "new"
    monkeypatch.setattr(Config, "get_cache_dir", lambda: new_root)
    with diskcache.Cache(str(new_root / "sql_results")) as second:
        second.set("clear", "this directory")
        tools.reset_sql_cache()
        assert first.get("keep") == "other directory"
        assert second.get("clear") is None


def test_cleanup_error_cannot_mask_a_committed_write(db, monkeypatch):
    old_key = tools._get_cache_key(QUERY)
    monkeypatch.setattr(tools._get_cache(), "clear", Mock(side_effect=PermissionError))
    tools.reset_sql_cache()
    assert old_key != tools._get_cache_key(QUERY)


def test_cli_invalidation_is_visible_in_live_server_with_open_handles(db):
    assert "first" in tools._execute_sql_sync(QUERY)
    assert "items (1 rows)" in tools.list_tables.invoke({})
    sql, tool = tools._get_cache(), tools._get_tool_cache()
    old_key = tools._get_cache_key(QUERY)
    writer = """
import os
import duckdb
from esdc.data_cache import bump_data_revision
with duckdb.connect(os.environ['ESDC_DB_FILE']) as conn:
    conn.execute("UPDATE items SET val = 'reloaded'")
    conn.execute("INSERT INTO items VALUES ('another')")
bump_data_revision()
"""
    subprocess.run(
        [sys.executable, "-c", writer],
        env={
            **os.environ,
            "ESDC_CONFIG_DIR": str(db.parent),
            "ESDC_DB_FILE": str(db),
            "ESDC_CACHE_DIR": str(Config.get_cache_dir()),
        },
        check=True,
        timeout=30,
    )
    assert tools._get_cache() is sql and tools._get_tool_cache() is tool
    assert tools._get_cache_key(QUERY) != old_key
    assert "reloaded" in tools._execute_sql_sync(QUERY)
    assert "items (2 rows)" in tools.list_tables.invoke({})


def test_sql_ttl_and_volatile_bypass(db, monkeypatch):
    monkeypatch.setenv("ESDC_SQL_CACHE_TTL", "61")
    before = time.time()
    tools._execute_sql_sync(QUERY)
    cache = tools._get_cache()
    value, expires = cast(
        tuple[str, float], cache.get(tools._get_cache_key(QUERY), expire_time=True)
    )
    assert "first" in value
    assert before + 61 <= expires <= time.time() + 61
    assert tools._execute_sql_sync("SELECT random()") != tools._execute_sql_sync(
        "SELECT random()"
    )
    assert list(cache.iterkeys()) == [tools._get_cache_key(QUERY)]
    monkeypatch.setenv("ESDC_SQL_CACHE_TTL", "0")
    stats = cache.stats()
    assert "first" in tools._execute_sql_sync(QUERY)
    assert cache.stats() == stats


def test_sql_executor_rejects_multiple_statements_but_preserves_literals(db):
    assert "Only SELECT" in tools._execute_sql_sync("SELECT 1; SELECT 2")
    assert "Only SELECT" in tools._execute_sql_sync("DELETE FROM items")
    assert "a;b" in tools._execute_sql_sync("SELECT 'a;b' AS val; -- OK")
    assert "SQL Error" in tools._execute_sql_sync("SELECT invalid FROM items")
    assert "first" in tools._execute_sql_sync(QUERY)


@pytest.mark.parametrize("size", [0, 1, 49, 50, 51, 562, 250_000])
def test_exact_count_and_bounded_python_conversion(size):
    with duckdb.connect() as conn:
        cursor = conn.execute("SELECT i FROM range(?) AS r(i)", [size])
        spy = Mock(wraps=cursor)
        rows, total = fetch_preview(spy)
        assert total == size
        assert rows == [(i,) for i in range(min(50, size))]
        spy.fetchall.assert_not_called()
        assert max(c.args[0] for c in spy.fetchmany.call_args_list) <= 512


def test_exact_sql_total_respects_order_limit_offset(db):
    result = tools._execute_sql_sync(
        "SELECT i AS n FROM range(3000) t(i) ORDER BY i DESC LIMIT 1050 OFFSET 9"
    )
    assert result.startswith("n\n-\n2990\n2989\n")
    assert result.endswith(
        "2941\n\n... (1000 more rows not shown)\n\n(1050 rows returned)"
    )


def test_wide_rows_keep_exact_total_in_both_views(db):
    table = tools._execute_sql_sync("SELECT repeat('x', 1000) FROM range(120)")
    result = tool_result("SQL Executor", "sql-1", table)
    assert isinstance(result.content, str)
    assert len(result.content) <= MAX_TOOL_RESULT_CHARS
    for text in (result.content, result.artifact["client_result"]):
        assert "Result truncated" in text
        assert text.endswith("(120 rows returned)")


def test_model_search_limits_apply_before_retrieval(db):
    for tool, params in [
        (tools.search_documents, {"query": "q", "limit": 101}),
        (tools.aggregate_documents, {"semantic_candidates": -1}),
        (tools.semantic_search, {"query": "q", "limit": 0}),
        (
            tools.resolve_spatial,
            {"query_type": "proximity", "target": "a", "limit": 101},
        ),
    ]:
        with pytest.raises(ValidationError):
            tool.invoke(params)
    data = tools.resolve_spatial.invoke(
        {"query_type": "adjacent_wk", "target": {"wk_name": "a", "limit": 101}}
    )
    assert json.loads(data)["status"] == "error"
    assert "limit must be between" in data


@pytest.mark.asyncio
async def test_worker_completion_racing_a_disconnect_cannot_publish(db, monkeypatch):
    async def disconnect_after_execution(func, timeout):
        assert "first" in await asyncio.to_thread(func)
        raise asyncio.CancelledError

    monkeypatch.setattr(tools, "run_sql_worker", disconnect_after_execution)
    with pytest.raises(asyncio.CancelledError):
        await tools.execute_sql.ainvoke({"query": QUERY})
    assert not list(tools._get_cache().iterkeys())


@pytest.mark.asyncio
async def test_database_tool_adapter_preserves_async_invocation_and_schema(
    db, monkeypatch
):
    from langchain_core.utils.function_calling import convert_to_openai_tool

    from esdc.chat.smart_query import simple_data_query

    schema = convert_to_openai_tool(simple_data_query)["function"]
    assert schema["name"] == "Simple Data Query"
    assert schema["parameters"]["required"] == ["query_type", "entity_level"]
    assert "items: val" in await tools.get_schema.ainvoke({})
    assert "items (1 rows)" in await tools.list_tables.ainvoke({})

    async def timeout(*args, **kwargs):
        raise asyncio.TimeoutError

    monkeypatch.setattr("esdc.query_results.run_sql_worker", timeout)
    assert "timed out" in await tools.get_schema.ainvoke({})
    assert "timed out" in await tools.knowledge_traversal.ainvoke({"topic": "level"})
    assert "timed out" in await simple_data_query.ainvoke(
        {"query_type": "reserves", "entity_level": "national"}
    )


async def test_factual_lookup_scopes_year_uncertainty_and_literal_name(db, monkeypatch):
    from esdc.chat.smart_query import simple_data_query

    monkeypatch.setattr(Config, "get_db_file", lambda: db.with_name("cli.duckdb"))
    with duckdb.connect(str(db)) as conn:
        conn.execute("""
            CREATE TABLE field_resources AS
            SELECT report_year, field_name, uncert_level, 'Reserves' project_class,
                   'Development' project_stage, qty rec_oc_risked, 1 rec_an_risked,
                   3 res_oc, 2 res_an
            FROM (VALUES
                (2023, 'Duri_A', '2. Middle Value', 10),
                (2024, 'Duri_A', '2. Middle Value', 20),
                (2024, 'Duri_A', '3. High Value', 90),
                (2025, 'DuriXA', '2. Middle Value', 80)
            ) AS r(report_year, field_name, uncert_level, qty)
        """)
    options = {
        "query_type": "resources",
        "entity_level": "field",
        "entity_name": "duri_A",
    }
    trend = json.loads(
        await simple_data_query.ainvoke({**options, "report_year": [2023, 2024]})
    )
    assert [(r["report_year"], r["resources_mstb"]) for r in trend["results"]] == [
        (2023, 10),
        (2024, 20),
    ]
    assert "2023 / Reserves / Development" in trend["summary"]
    assert "2024 / Reserves / Development" in trend["summary"]
    high = json.loads(
        await simple_data_query.ainvoke({**options, "uncertainty": "p10"})
    )
    assert high["report_year"] == 2024
    assert high["uncertainty"] == "3R (High)"
    assert high["results"][0]["resources_mstb"] == 90
    with pytest.raises(ValueError, match="Invalid uncertainty"):
        await simple_data_query.ainvoke({**options, "uncertainty": "unknown"})
    missing = json.loads(
        await simple_data_query.ainvoke(
            {**options, "query_type": "reserves", "report_year": 2026}
        )
    )
    assert missing["results"] == []
    assert tool_result("simple_data_query", "id", missing).response_metadata[
        "inconclusive"
    ]


def test_chat_database_switch_scopes_search_results_and_keys(db, monkeypatch):
    other = db.with_name("b.duckdb")
    for path, lat in [(db, 1), (other, 2)]:
        with duckdb.connect(str(path)) as conn:
            conn.execute(
                """
                CREATE TABLE project_resources AS
                SELECT 1 field_id, 'Duri' field_name, ? AS field_lat, 101 field_long,
                       'Rokan' wk_name
                """,
                [lat],
            )
    keys = set()
    for path, lat in [(db, 1), (other, 2), (db, 1)]:
        monkeypatch.setattr(Config, "get_chat_db_path", lambda p=path: p)
        keys.add(tools._tool_cache_key("search_remarks", query="water cut"))
        assert tools._get_semantic_resolver()._db_path == path
        result = tools.resolve_spatial.invoke(
            {"query_type": "coordinates", "target": "Duri"}
        )
        assert json.loads(result)["latitude"] == lat
    assert len(keys) == 2


def test_schema_and_counts_are_batched_and_quoted(db, monkeypatch):
    with duckdb.connect(str(db)) as conn:
        conn.execute('CREATE TABLE "request""log" (z INTEGER, a INTEGER)')
        conn.execute('INSERT INTO "request""log" VALUES (1, 2), (2, 1)')
        conn.execute('DELETE FROM "request""log" WHERE z = 1')
        for idx in range(20):
            conn.execute(f"CREATE TABLE other{idx}(i int)")
        conn.execute("CREATE VIEW v AS SELECT val FROM items")

    real = tools.get_db_connection
    spies = []

    def connect(*args, **kwargs):
        spy = Mock(wraps=real(*args, **kwargs))
        spies.append(spy)
        return spy

    monkeypatch.setattr(tools, "get_db_connection", connect)
    schema = tools.get_schema.invoke({})
    assert '- request"log: z, a' in schema
    assert "- v: val" in schema
    assert spies[0].execute.call_count == 1
    listing = tools.list_tables.invoke({})
    assert 'request"log (1 rows)' in listing
    assert "Views:\n  - v" in listing
    assert spies[1].execute.call_count == 3
    assert tools.list_tables.invoke({}) == listing
    assert len(spies) == 2
    with duckdb.connect(str(db)) as writer:
        writer.execute("INSERT INTO items VALUES ('second')")
    assert "items (2 rows)" in tools.list_tables.invoke({})


@pytest.mark.asyncio
async def test_full_queue_returns_retry_message_without_running_sql(db, monkeypatch):
    monkeypatch.setattr("esdc.sql_worker._slots", threading.BoundedSemaphore(0))
    assert "queue full" in await tools.execute_sql.ainvoke({"query": QUERY})
    assert "queue full" in await tools.get_schema.ainvoke({})
    assert tools._sql_cache is None and tools._tool_cache is None


@pytest.mark.asyncio
async def test_concurrent_identical_queries_share_one_worker_and_one_cache_fill(
    db, monkeypatch
):
    # Exercise a cold result, without timing creation and fsync of DiskCache's
    # own SQLite schema inside the concurrency barrier.
    assert not list(tools._get_cache().iterkeys())
    entered, release = threading.Event(), threading.Event()
    real = tools.get_db_connection
    calls = 0

    def connect(path, **kwargs):
        nonlocal calls
        calls += 1
        entered.set()
        assert release.wait(5)
        return real(path, **kwargs)

    monkeypatch.setattr(tools, "get_db_connection", connect)
    request = RequestMetrics(time.monotonic(), {})
    token = current_request.set(request)
    try:
        tasks = [
            asyncio.create_task(tools.execute_sql.ainvoke({"query": QUERY}))
            for _ in range(4)
        ]
        assert await asyncio.to_thread(entered.wait, 5)
        for _ in range(200):
            if request.values.get("sql_coalesced") == 3:
                break
            await asyncio.sleep(0.005)
        tasks[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await tasks[0]
        release.set()
        results = await asyncio.gather(*tasks[1:])
        assert all("first" in text for text in results)
        assert calls == 1
        assert await tools.execute_sql.ainvoke({"query": QUERY}) == results[0]
        assert request.values["sql_cache_miss"] == 1
        assert request.values["sql_cache_hit"] == 1
        assert request.values["sql_coalesced"] == 3
        assert request.values["sql_query_ms"] >= 0
    finally:
        release.set()
        current_request.reset(token)


@pytest.mark.asyncio
@pytest.mark.parametrize("timeout", [False, True])
async def test_interrupted_query_cannot_cache_or_block_a_writer(
    db, monkeypatch, timeout
):
    started = threading.Event()
    real = tools.get_db_connection

    def connect(path, **kwargs):
        conn = real(path, **kwargs)
        spy = Mock(wraps=conn)

        def execute(query):
            started.set()
            return conn.execute(query)

        spy.execute.side_effect = execute
        return spy

    monkeypatch.setattr(tools, "get_db_connection", connect)
    monkeypatch.setattr(tools, "is_cacheable_sql", lambda _: True)
    monkeypatch.setattr(tools, "SQL_TIMEOUT", 2 if timeout else 30)
    # Warm DiskCache and VSS before starting the deadline so this exercises
    # cancellation during the query even on a busy CI machine.
    cache = tools._get_cache()
    with real(str(db)):
        job = asyncio.create_task(
            tools.execute_sql.ainvoke(
                {"query": "SELECT sum(sin(i)) FROM range(1000000000) r(i)"}
            )
        )
        try:
            assert await asyncio.to_thread(started.wait, 10)
            if timeout:
                assert "timed out" in await asyncio.wait_for(job, 5)
            else:
                await asyncio.sleep(0.025)
                job.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(job, 5)
        finally:
            if not job.done():
                job.cancel()
                await asyncio.gather(job, return_exceptions=True)
    assert not list(cache.iterkeys())
    with duckdb.connect(str(db)) as writer:
        writer.execute("INSERT INTO items VALUES ('after cancel')")
