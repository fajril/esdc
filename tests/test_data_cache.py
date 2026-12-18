"""Cache revision, writer invalidation and DuckDB eligibility contracts."""

import os
import sqlite3
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import duckdb
import pytest

from esdc import data_cache
from esdc.data_cache import bump_data_revision, data_revision, is_cacheable_sql


def test_revision_tracks_configured_file_and_aliases(tmp_path, monkeypatch):
    path = tmp_path / "production.duckdb"
    other = tmp_path / "copy.duckdb"
    monkeypatch.setenv("ESDC_DB_FILE", str(path))
    monkeypatch.chdir(tmp_path)
    first = data_revision()
    assert first == data_revision(path.name)
    assert first != data_revision(other)
    assert not list(tmp_path.iterdir())

    path.write_bytes(b"contents")
    alias = tmp_path / "alias"
    alias.symlink_to(path)
    revision = data_revision()
    assert revision != first
    assert revision == data_revision(str(alias))
    assert str(path) not in revision
    other_revision = data_revision(other)
    bump_data_revision(alias)
    assert data_revision() != revision
    assert data_revision() == data_revision(path)
    monkeypatch.setenv("ESDC_DB_FILE", str(other))
    assert data_revision() == other_revision


@pytest.mark.parametrize("suffix", ["", ".wal", "-wal"])
def test_revision_tracks_creation_writes_and_replacement(tmp_path, suffix):
    db = tmp_path / "data.duckdb"
    path = Path(f"{db}{suffix}")
    initial = data_revision(db)
    path.write_bytes(b"one")
    created = data_revision(db)
    assert created != initial
    path.write_bytes(b"edited")
    edited = data_revision(db)
    assert edited != created

    # Backup restores often preserve both file size and modification time.
    stat = path.stat()
    new = tmp_path / "new"
    new.write_bytes(b"latest")
    os.utime(new, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    new.replace(path)
    restored = data_revision(db)
    assert restored != edited
    path.unlink()
    assert data_revision(db) != restored


def test_sqlite_reader_keeps_revision_but_committed_wal_frames_change_it(tmp_path):
    db = tmp_path / "source.sqlite"
    with closing(sqlite3.connect(db)) as writer:
        writer.execute("PRAGMA journal_mode=WAL")
        writer.execute("CREATE TABLE items(id)")
    clean = data_revision(db)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as reader:
        assert reader.execute("SELECT * FROM items").fetchall() == []
        assert data_revision(db) == clean
        with closing(sqlite3.connect(db)) as writer:
            writer.execute("INSERT INTO items VALUES (1)")
            writer.commit()
            assert data_revision(db) != clean


def test_open_duckdb_wal_invalidates_without_checkpoint(tmp_path):
    db = tmp_path / "data.duckdb"
    with duckdb.connect(str(db)) as conn:
        conn.execute("CREATE TABLE items (id INTEGER)")
        conn.execute("CHECKPOINT")
        clean = data_revision(db)
        conn.execute("INSERT INTO items VALUES (1)")
        first = data_revision(db)
        assert Path(f"{db}.wal").exists()
        assert first != clean
        conn.execute("INSERT INTO items VALUES (2)")
        assert data_revision(db) != first


def test_bump_is_shared_across_processes_and_cache_directories(tmp_path, monkeypatch):
    db = tmp_path / "data.duckdb"
    db.touch()
    monkeypatch.setenv("ESDC_DB_FILE", str(db))
    monkeypatch.setenv("ESDC_CONFIG_DIR", str(tmp_path))
    bump_data_revision()
    before = data_revision()
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from esdc.data_cache import data_revision, bump_data_revision\n"
            "print(data_revision())\n"
            "bump_data_revision()\n"
            "print(data_revision())",
        ],
        env={**os.environ, "ESDC_CACHE_DIR": str(tmp_path / "other-cache")},
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    after = data_revision()
    assert before != after
    assert child.stdout.splitlines() == [before, after]


def test_concurrent_bumps_publish_only_complete_generations(tmp_path, monkeypatch):
    db = tmp_path / "data.duckdb"
    db.touch()
    bump_data_revision(db)
    initial = data_revision(db)
    tokens = [data_cache._generation(db)]
    random_bytes = data_cache.secrets.token_bytes

    def new_token(size):
        token = random_bytes(size)
        tokens.append(token)
        return token

    def update(_):
        bump_data_revision(db)
        return data_cache._generation(db)

    monkeypatch.setattr(data_cache.secrets, "token_bytes", new_token)
    with ThreadPoolExecutor(max_workers=8) as pool:
        observed = list(pool.map(update, range(32)))
    assert set(observed) <= set(tokens)
    assert data_revision(db) != initial
    assert len(list(tmp_path.iterdir())) == 2  # DB and one marker


def test_publication_failure_preserves_committed_write(tmp_path, monkeypatch):
    db = tmp_path / "data.duckdb"
    db.write_bytes(b"committed")
    bump_data_revision(db)
    before = data_revision(db)
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", Mock(side_effect=PermissionError("read only")))
        bump_data_revision(db)
    assert data_revision(db) != before
    assert db.read_bytes() == b"committed"
    assert len(list(tmp_path.iterdir())) == 2
    bump_data_revision(db)
    assert data_revision(db) == data_revision(db)


def test_unreadable_state_cannot_hit_an_old_cache_entry(tmp_path):
    db = tmp_path / "data.duckdb"
    db.touch()
    bump_data_revision(db)
    data_cache._marker(db).write_bytes(b"truncated")
    assert data_revision(db) != data_revision(db)
    assert data_revision(":memory:") != data_revision(":memory:")


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT 1;",
        "SELECT val FROM items",
        "SELECT COUNT(*) FROM project_resources WHERE field_name ILIKE '%Duri%'",
        "SELECT t.uuid, round(SUM(t.oil), 2) FROM reserves t GROUP BY 1 ORDER BY 2",
        "WITH x AS (SELECT 1 AS n) SELECT n FROM x",
        "SELECT * FROM range(5)",
        """SELECT 'it''s random(); /* now() */', '中', "uuid" FROM "items" """,
        "SELECT 'read_csv(''x.csv'')', $$; random()$$, 'current_timestamp'",
        "-- now() \n SELECT /* random() /* nested */ ; */ 42 ; -- SELECT 2",
        "SELECT * FROM items WHERE x IN (1, 2) AND y = DATE '2026-12-18'",
    ],
)
def test_deterministic_selects(sql):
    assert is_cacheable_sql(sql)


@pytest.mark.parametrize(
    ("query", "source"),
    [
        ("SELECT 1", None),
        ("SELECT 'FROM project_resources' AS txt FROM wa_resources", "wa_resources"),
        ('SELECT * FROM main."FIELD_RESOURCES"', "field_resources"),
        ("SELECT now() FROM project_timeseries", "project_timeseries"),
        (
            "SELECT * FROM nkri_timeseries WHERE report_year = "
            "(SELECT max(report_year) FROM nkri_timeseries)",
            "nkri_timeseries",
        ),
        ("SELECT * FROM field_resources, wa_resources", None),
        ("SELECT * FROM field_resources, range(2)", None),
        ("SELECT * FROM custom.wa_resources", None),
        ("WITH wa_resources AS (SELECT 1) SELECT * FROM wa_resources", None),
    ],
)
def test_sql_citation_uses_the_parsed_table_or_view(query, source):
    assert data_cache.sql_metadata(query).source_table == source


@pytest.mark.parametrize(
    "sql",
    [
        "",
        "-- only comment",
        "SELECT 1 /*",
        "SELECT 'unterminated",
        "SELECT 1; /* comment */ SELECT 2",
        "SELECT 1\x00; SELECT 2",
        "SELECT 1; DROP TABLE items",
        "INSERT INTO items VALUES (1)",
        "SHOW TABLES",
        "SELECT ?",
        "SELECT RaNdOm /* comment */ ()",
        'SELECT "random"()',
        "SELECT '中', main.random()",
        "SELECT * FROM items ORDER BY random()",
        "SELECT * FROM items USING SAMPLE 5%",
        "SELECT * FROM items TABLESAMPLE RESERVOIR(1 ROWS)",
        "SELECT reservoir_quantile(x, 0.5) FROM items",
        "WITH x AS (SELECT now()) SELECT * FROM x",
        "SELECT 1 UNION SELECT uuid()",
        "SELECT (SELECT uuidv7())",
        "SELECT gen_random_uuid()",
        "SELECT nextval('seq')",
        "SELECT currval('seq')",
        "SELECT current_date",
        "SELECT CURRENT_TIME",
        'SELECT "current_timestamp"',
        "SELECT localtime",
        "SELECT localtimestamp",
        "SELECT today()",
        "SELECT transaction_timestamp()",
        "SELECT 'now'::TIMESTAMP",
        "SELECT current_user",
        "SELECT session_user",
        "SELECT user",
        "SELECT current_catalog",
        "SELECT current_setting('TimeZone')",
        "SELECT getvariable('answer')",
        "SELECT current_connection_id()",
        "SELECT version()",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM duckdb_logs",
        "SELECT * FROM duckdb_settings()",
        "SELECT * FROM pg_catalog.pg_tables",
        "SELECT '中' FROM 'data'",
        "SELECT * FROM $path$data$path$",
        "SELECT * FROM 's3://bucket/data.parquet'",
        'SELECT * FROM "source.csv"',
        "SELECT * FROM file.csv",
        "SELECT * FROM t, 'source.csv'",
        "SELECT * FROM read_csv_auto('data.csv')",
        "SELECT * FROM parquet_scan('data.parquet')",
        "SELECT * FROM read_json('data.json')",
        "SELECT * FROM (SELECT * FROM glob('*'))",
        "SELECT * FROM query('SELECT random()')",
        "SELECT arbitrary_extension_function(x) FROM items",
    ],
)
def test_uncertain_or_nondeterministic_queries_bypass_cache(sql):
    assert not is_cacheable_sql(sql)


def test_repeated_sql_reuses_only_exact_approved_fingerprints(monkeypatch):
    sql = "SELECT 'private value; random()' AS private_example"
    assert is_cacheable_sql(sql)
    unavailable = Mock(side_effect=duckdb.Error("parser unavailable"))
    monkeypatch.setattr(duckdb, "default_connection", unavailable)
    assert is_cacheable_sql(sql)
    unavailable.assert_not_called()
    assert not is_cacheable_sql(sql + ", now()")
    unavailable.assert_called_once()


def test_registry_changeset_bumps_only_after_commit(tmp_path, monkeypatch):
    from esdc.pod_registry import changesets
    from esdc.pod_registry.store import get_sqlite_connection

    path = tmp_path / "registry.sqlite"
    get_sqlite_connection(path).close()
    bump = Mock()
    monkeypatch.setattr(changesets, "bump_data_revision", bump)
    change = {
        "source_generation": 0,
        "inserts": [
            {"project_id": "P-0000001-01", "project_name": "Duri", "is_active": True}
        ],
    }
    assert changesets.apply_changeset("m_project", change, path).source_committed
    assert changesets.apply_changeset("m_project", change, path).conflict
    bump.assert_called_once_with(path)


def test_publish_invalidates_explicit_target_only(tmp_path, monkeypatch):
    from esdc.pod_registry import publish
    from esdc.pod_registry.store import get_sqlite_connection

    db = tmp_path / "projection.duckdb"
    source = tmp_path / "registry.sqlite"
    get_sqlite_connection(source).close()
    monkeypatch.setenv("ESDC_DB_FILE", str(tmp_path / "main.duckdb"))
    monkeypatch.setenv("ESDC_DB_DIR", str(tmp_path))
    before = data_revision()
    bump = Mock(wraps=bump_data_revision)
    monkeypatch.setattr(publish, "bump_data_revision", bump)
    assert publish.publish_pod_registry(source, db).projection_error is None
    failed = publish.publish_pod_registry(tmp_path / "missing.sqlite", db)
    assert failed.projection_error is not None
    bump.assert_called_once_with(db)
    assert data_revision() == before


def test_learn_invalidates_injected_databases_after_dry_run(tmp_path, monkeypatch):
    from esdc.corpus import mirror
    from esdc.corpus.store import _SQLITE_DOC_DDL
    from esdc.knowledge import learn
    from esdc.pod_registry.store import get_sqlite_connection

    db = tmp_path / "knowledge.duckdb"
    sqlite = tmp_path / "registry.sqlite"
    monkeypatch.setenv("ESDC_DB_DIR", str(tmp_path))
    monkeypatch.setenv("ESDC_DB_FILE", str(tmp_path / "unrelated.duckdb"))
    monkeypatch.setattr(mirror, "refresh_all", Mock(side_effect=RuntimeError("locked")))
    bumps = []
    monkeypatch.setattr(
        learn, "bump_data_revision", lambda path: bumps.append(Path(path))
    )
    with (
        closing(get_sqlite_connection(sqlite)) as sconn,
        duckdb.connect(str(db)) as conn,
    ):
        sconn.execute(_SQLITE_DOC_DDL)
        conn.execute(
            "CREATE TABLE project_resources (project_id TEXT, field_name TEXT, "
            "wk_name TEXT, report_year INTEGER)"
        )
        learn.run_learn(sqlite_conn=sconn, duck_conn=conn, dry_run=True, progress=False)
        assert not bumps
        learn.run_learn(
            sqlite_conn=sconn, duck_conn=conn, llm_caller=Mock(), progress=False
        )
    assert set(bumps) == {sqlite, db}


def test_validation_bumps_only_for_applied_fixes(tmp_path, monkeypatch):
    from esdc.validate import rules
    from esdc.validate.rule_re9 import RE9001

    db = tmp_path / "reserves.duckdb"
    monkeypatch.setenv("ESDC_DB_FILE", str(db))
    monkeypatch.setattr(rules, "get_duckdb_connection", duckdb.connect)
    bump = Mock()
    monkeypatch.setattr(rules, "bump_data_revision", bump)
    columns = RE9001.ZERO_COLUMNS  # type: ignore[attr-defined]
    volumes = ", ".join(f"1 AS {col}" for col in columns)
    with duckdb.connect(str(db)) as conn:
        conn.execute(
            "CREATE TABLE project_resources AS SELECT 2024 AS report_year, "
            "'P' AS project_name, 'W' AS wk_name, 'F' AS field_name, "
            f"0 AS project_isactive, {volumes}"
        )
    rules.run_validation(["RE9001"])
    bump.assert_not_called()
    rules.run_validation(["RE9001"], force_fix=True)
    rules.run_validation(["RE9001"], force_fix=True)
    bump.assert_called_once_with(db)
