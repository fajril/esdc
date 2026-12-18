"""DuckDB database lifecycle, import, and export management."""

from __future__ import annotations

import contextlib
import datetime
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

import duckdb

from esdc.configs import Config
from esdc.console import console
from esdc.data_cache import bump_data_revision
from esdc.db_security import SQLSanitizer, _load_sql_script
from esdc.metrics import observe
from esdc.selection import TableName
from esdc.sql_worker import check_cancelled, track_connection

if TYPE_CHECKING:
    import diskcache
    import pandas as pd

_install_lock = threading.Lock()
_FileIdentity = tuple[int, int] | None
_readers: dict[Path, tuple[_FileIdentity, int]] = {}
_reader_lock = threading.RLock()


class _ReaderLease:
    """Pin an inode, never a connection, from before connect through native close.

    DuckDB reuses an open database by path even after os.replace(). Refuse
    to serve the old database under the new file's cache revision.
    """

    def __init__(self, path: Path) -> None:
        self.path = path.expanduser().resolve()
        self.identity = self.file_identity()
        with _reader_lock:
            identity, count = _readers.get(self.path, (self.identity, 0))
            self.verify(identity)
            _readers[self.path] = (identity, count + 1)

    def file_identity(self) -> _FileIdentity:
        try:
            stat = self.path.stat()
        except FileNotFoundError:
            return None
        return stat.st_dev, stat.st_ino

    def verify(self, identity: _FileIdentity) -> None:
        if identity != self.identity:
            raise duckdb.IOException(
                "Database replaced while readers were active; retry after they close"
            )

    def release(self) -> None:
        with _reader_lock:
            identity, count = _readers[self.path]
            if count == 1:
                del _readers[self.path]
            else:
                _readers[self.path] = (identity, count - 1)


def load_duckdb_extension(conn: duckdb.DuckDBPyConnection, name: str) -> None:
    """Load a bundled or provisioned extension, installing only if missing."""
    if name not in {"vss", "spatial", "fts"}:
        raise ValueError(f"Unsupported DuckDB extension: {name}")
    try:
        conn.execute(f"LOAD {name}")
    except duckdb.IOException as exc:
        # Don't retry permission, signature, version or other loader errors.
        message = str(exc).lower()
        if "extension" not in message or (
            "not found" not in message and "not installed" not in message
        ):
            raise
        with _install_lock:
            check_cancelled()
            conn.execute(f"INSTALL {name}")
        conn.execute(f"LOAD {name}")


def get_duckdb_connection(
    db_path: str | Path, read_only: bool = True, *, isolated: bool = False
) -> duckdb.DuckDBPyConnection:
    """Open a DuckDB connection with the VSS extension loaded.

    Read-only by default: DuckDB allows many concurrent read-only
    processes but a read-write connection demands an exclusive lock on
    the file, blocking everything else (`esdc serve` vs `esdc status`).
    Write paths must opt in explicitly with ``read_only=False``; a write
    attempt on a read-only connection fails loudly instead of silently
    holding the exclusive lock. Note: ``read_only=True`` cannot create a
    missing database file.

    The VSS extension must be loaded before any operation on a database
    that contains HNSW indexes, including CHECKPOINT and WAL replay.
    Failing to load VSS before checkpointing causes:
    ``Missing Extension Error: Cannot bind index, unknown index type 'HNSW'``.

    Each caller owns its connection and must close it when done. There is
    no idle reader pool: CLI writers need the file lock between operations.
    File readers are wrapped to track their lifetime. If a file was replaced
    while a reader is open, new opens raise duckdb.IOException until it closes.

    For model-generated SQL, ``isolated`` attaches the local file read-only
    in a private instance. Disabling external access on a shared instance
    would also disable LOAD for concurrent spatial and search readers.
    """
    check_cancelled()
    start = time.monotonic()
    try:
        path = str(db_path)
        lease = None
        if read_only and path and not path.startswith(":") and "://" not in path:
            lease = _ReaderLease(Path(path))
            if lease.identity is not None:
                path = str(lease.path)
        try:
            check_cancelled()
            if isolated:
                if not read_only or lease is None or lease.identity is None:
                    raise ValueError("Isolated SQL requires a local read-only database")
                raw = duckdb.connect(
                    ":memory:",
                    config={"python_enable_replacements": "false", "threads": "2"},
                )
            else:
                raw = duckdb.connect(path, read_only=read_only)
        except BaseException:
            if lease is not None:
                lease.release()
            raise
        conn = track_connection(raw, lease.release if lease is not None else None)
        try:
            load_duckdb_extension(conn, "vss")
            if isolated:
                _attach_read_only(conn, path)
            check_cancelled()
            if lease is not None:
                # A replacement can also race the connect or the initial LOAD.
                lease.verify(lease.file_identity())
            return conn
        except BaseException:
            conn.close()
            raise
    finally:
        observe("db_connect_ms", (time.monotonic() - start) * 1000)


def _attach_read_only(conn: duckdb.DuckDBPyConnection, path: str) -> None:
    """Finish trusted setup before accepting any SQL from the model."""
    # Preserve DuckDB's default catalog name for qualified tables and views.
    # The private instance already owns a catalog named "memory".
    alias = " AS esdc" if Path(path).name.split(".")[0].lower() == "memory" else ""
    escaped = path.replace("'", "''")
    conn.execute(f"ATTACH '{escaped}'{alias} (READ_ONLY, TYPE duckdb)")
    row = conn.execute(
        "SELECT database_name FROM duckdb_databases() WHERE path IS NOT NULL"
    ).fetchone()
    if not row:
        raise RuntimeError("Failed to select the read-only database")
    catalog = row[0].replace('"', '""')
    conn.execute(f'USE "{catalog}"')
    conn.execute("SET autoinstall_known_extensions=false")
    conn.execute("SET autoload_known_extensions=false")
    conn.execute("SET enable_external_access=false")
    conn.execute("SET lock_configuration=true")


def _is_sqlite_database(db_path: Path) -> bool:
    """Check if a database file is in SQLite format."""
    if not db_path.exists():
        return False
    try:
        with open(db_path, "rb") as f:
            header = f.read(16)
        return header[:6] == b"SQLite"
    except OSError:
        return False


def _ensure_duckdb_database(db_path: Path) -> None:
    """Remove old SQLite database if it exists.

    DuckDB cannot open SQLite-format database files. The user needs
    to re-fetch data to rebuild in DuckDB format.
    """
    if _is_sqlite_database(db_path):
        logging.warning(
            "Found SQLite-format database. Removing it for DuckDB migration. "
            "Data will be rebuilt on fetch."
        )
        db_path.unlink()


def _create_fts_indexes(
    conn: duckdb.DuckDBPyConnection,
) -> dict[str, str]:
    """Create Full-Text Search indexes for fast text matching.

    Returns a dict mapping table names to their FTS creation result:
    "ok" on success, or an error message on failure.
    """
    fts_results: dict[str, str] = {}

    try:
        load_duckdb_extension(conn, "fts")
    except duckdb.Error:
        logging.warning("FTS extension not available, skipping FTS index creation")
        for config in [
            {"table": "project_resources"},
            {"table": "project_timeseries"},
        ]:
            fts_results[config["table"]] = "FTS extension not available"
        return fts_results

    fts_configs = [
        {
            "table": "project_resources",
            "id_col": "uuid",
            "index_cols": [
                "project_name",
                "field_name",
                "wk_name",
                "province",
                "basin128",
                "operator_name",
                "project_remarks",
                "vol_remarks",
                "basin86",
                "wk_id",
                "field_id",
                "field_name_previous",
                "project_name_previous",
                "pod_name",
                "operator_group",
                "wk_subgroup",
            ],
        },
        {
            "table": "project_timeseries",
            "id_col": "uuid",
            "index_cols": [
                "project_name",
                "field_name",
                "wk_name",
                "province",
                "basin128",
                "operator_name",
                "project_remarks",
                "vol_remarks",
                "basin86_id",
                "wk_id",
                "field_id",
                "pod_name",
                "operator_group",
                "wk_subgroup",
            ],
        },
    ]

    existing_tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchall()
    }

    for config in fts_configs:
        table_name = config["table"]
        if not table_name or table_name not in existing_tables:
            logging.debug(
                "Skipping FTS index for %s (table not yet loaded)",
                table_name or "<empty>",
            )
            fts_results[table_name or "<empty>"] = "table not loaded"
            continue

        row_count = (
            conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone() or (0,)
        )[0]
        if row_count == 0:
            logging.info("Skipping FTS index for %s (0 rows)", table_name)
            fts_results[table_name] = "skipped (0 rows)"
            continue

        id_col = config["id_col"]
        actual_columns = {
            row[0]
            for row in conn.execute(
                f"SELECT column_name FROM information_schema.columns "
                f"WHERE table_name = '{table_name}'"
            ).fetchall()
        }
        available_cols = [c for c in config["index_cols"] if c in actual_columns]
        if len(available_cols) != len(config["index_cols"]):
            missing = [c for c in config["index_cols"] if c not in actual_columns]
            logging.warning(
                "Skipping missing FTS columns for %s: %s",
                table_name,
                missing,
            )
        if not available_cols:
            logging.warning("No valid FTS columns for %s, skipping", table_name)
            fts_results[table_name] = "no valid FTS columns"
            continue
        cols_str = ", ".join(f"'{c}'" for c in available_cols)
        console.print(f"  Building FTS index for {table_name} ({row_count:,} rows)...")
        try:
            conn.execute(
                f"PRAGMA create_fts_index('{table_name}', "
                f"'{id_col}', {cols_str}, "
                f"lower=1, strip_accents=1, overwrite=1)"
            )
            logging.info("FTS index created for %s", table_name)
            fts_results[table_name] = "ok"
            console.print(f"  [green]✓[/green] FTS index: {table_name}")
        except duckdb.Error as e:
            error_msg = str(e)
            if "Catalog Error" in error_msg and "does not exist" in error_msg:
                logging.error(
                    "DuckDB FTS index creation failed for '%s'. Original error: %s",
                    table_name,
                    error_msg,
                )
            else:
                logging.warning("Failed to create FTS index for %s: %s", table_name, e)
            fts_results[table_name] = str(e)
            console.print(f"  [red]✗[/red] FTS index: {table_name} — {e}")

    btree_indexes = [
        (
            "idx_project_resources_report_year",
            "project_resources",
            "report_year DESC",
        ),
        (
            "idx_project_resources_agg",
            "project_resources",
            "report_year, wk_id, field_id, project_class, project_level",
        ),
        (
            "idx_project_timeseries_report_year",
            "project_timeseries",
            "report_year DESC",
        ),
        (
            "idx_project_timeseries_agg",
            "project_timeseries",
            "report_year, wk_id, field_id, project_class, project_level, year",
        ),
    ]

    if any(t in existing_tables for _, t, _ in btree_indexes):
        console.print("  Creating B-tree indexes...")
    for idx_name, table_name, columns in btree_indexes:
        if table_name not in existing_tables:
            continue
        try:
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS {idx_name} ON {table_name}({columns})"
            )
            logging.debug("B-tree index created: %s", idx_name)
        except duckdb.Error as e:
            logging.warning("Failed to create B-tree index %s: %s", idx_name, e)

    return fts_results


def reindex_fts() -> None:
    """Rebuild FTS and B-tree indexes on existing database tables.

    Connects to the existing DuckDB database and creates/recreates
    Full-Text Search indexes and B-tree indexes without reloading data.

    Drops the HNSW embedding index before checkpointing to avoid
    DuckDB internal errors with duplicate keys in HNSW wrappers.
    Users must run ``esdc reload --embeddings-only`` afterward to
    regenerate embeddings.
    """
    db_path = Config.get_db_file()
    if not db_path.exists():
        logging.error("Database not found at %s. Run 'esdc fetch' first.", db_path)
        return

    start_time = time.monotonic()

    def _step(step: str) -> str:
        elapsed = time.monotonic() - start_time
        return f"[dim]Rebuilding indexes: {step} [elapsed {elapsed:.1f}s][/dim]"

    console.print("[bold]Rebuilding search indexes...[/bold]")
    logging.info("Rebuilding FTS indexes on %s", db_path)
    conn = get_duckdb_connection(db_path, read_only=False)
    try:
        with console.status(_step("dropping HNSW index")):
            conn.execute("DROP INDEX IF EXISTS idx_hnsw_embeddings")

        with console.status(_step("building FTS indexes")):
            fts_results = _create_fts_indexes(conn)

        with console.status(_step("creating B-tree indexes")):
            pass  # B-tree indexes already created inside _create_fts_indexes

        with console.status(_step("checkpointing")):
            conn.execute("CHECKPOINT")

        elapsed = time.monotonic() - start_time
        logging.info("FTS indexes rebuilt successfully.")

        fts_ok = [t for t, r in fts_results.items() if r == "ok"]
        fts_failed = [t for t, r in fts_results.items() if r != "ok"]

        if fts_ok and not fts_failed:
            console.print(
                f"[green]✓[/green] Search indexes rebuilt "
                f"({', '.join(fts_ok)}) in {elapsed:.1f}s"
            )
        elif fts_ok and fts_failed:
            for t in fts_failed:
                console.print(f"[red]✗[/red] FTS index: {t} — {fts_results[t]}")
            console.print(
                "[yellow]:warning:  HNSW embedding index dropped "
                "(required for checkpoint). "
                "Run `[dim]esdc reload --embeddings-only[/dim]` "
                "to regenerate.[/yellow]"
            )
        else:
            console.print(f"[red]✗[/red] FTS indexes failed in {elapsed:.1f}s")
            console.print(
                "[yellow]:warning:  HNSW embedding index dropped "
                "(required for checkpoint). "
                "Run `[dim]esdc reload --embeddings-only[/dim]` "
                "to regenerate.[/yellow]"
            )
    except duckdb.Error as e:
        logging.error("Failed to rebuild FTS indexes: %s", e)
        console.print(f"[red]✗[/red] Failed to rebuild indexes: {e}")
    finally:
        conn.close()
        # DDL here autocommits; even a failed rebuild may have dropped indexes.
        bump_data_revision(db_path)


def get_last_updated(conn: duckdb.DuckDBPyConnection) -> str | None:
    """Retrieve the last_updated timestamp from the _metadata table.

    Returns the ISO 8601 timestamp string of the last successful data fetch,
    or None if the _metadata table does not exist or has no entry.
    """
    try:
        result = conn.execute(
            "SELECT value FROM _metadata WHERE key = 'last_updated'"
        ).fetchone()
        return result[0] if result else None
    except duckdb.Error:
        return None


def load_data_to_db(
    content: list[list[str]], header: list[str], table_name: str
) -> None:
    """Load data into the ESDC database.

    Args:
        content: The data rows to load into the database.
        header: Column names for the data.
        table_name: The name of the table to load the data into.

    Raises:
        duckdb.Error: If there is an error connecting to the database
            or executing a query.
    """
    create_table_query = {
        "project_resources": "create_table_project_resources.sql",
        "project_timeseries": "create_table_project_timeseries.sql",
    }
    start_time = time.monotonic()
    label = f"Loading {table_name}" if len(content) > 1000 else f"{table_name}"

    def _status(step: str) -> str:
        elapsed = time.monotonic() - start_time
        return f"[dim]{label}: {step} [elapsed {elapsed:.1f}s][/dim]"

    db_path = Config.get_db_file()
    _ensure_duckdb_database(db_path)
    if not Config.get_db_dir().exists():
        Config.get_db_dir().mkdir(parents=True, exist_ok=True)
    with console.status(_status("preparing")) as status:
        conn = get_duckdb_connection(db_path, read_only=False)
        try:
            status.update(_status("creating schema"))
            _execute_sql_script(conn, create_table_query[table_name])

            status.update(_status(f"inserting {len(content):,} rows"))
            placeholders = ", ".join(["?" for _ in header])
            stmt = (
                f"INSERT INTO {table_name} "
                f"({', '.join(header)}) VALUES ({placeholders})"
            )
            conn.executemany(stmt, content)

            status.update(_status("creating uuid columns"))
            _execute_sql_script(
                conn,
                "create_column_uuid.sql",
                replacements={"{table_name}": table_name},
            )

            if table_name == "project_resources":
                status.update(_status("creating resource views"))
                _execute_sql_script(conn, "create_project_resources_uuid.sql")
                _execute_sql_script(conn, "create_project_resources_is_discovered.sql")
                _execute_sql_script(conn, "create_project_resources_project_stage.sql")
                _execute_sql_script(conn, "create_esdc_view.sql")

            if table_name == "project_timeseries":
                status.update(_status("creating timeseries views"))
                _execute_sql_script(conn, "create_timeseries_views.sql")

            if table_name in ("project_resources", "project_timeseries"):
                status.update(_status("building search indexes"))
                _create_fts_indexes(conn)

            status.update(_status("recording metadata"))
            _execute_sql_script(conn, "create_table_metadata.sql")

            status.update(_status("checkpointing"))
            conn.execute("CHECKPOINT")

            elapsed = time.monotonic() - start_time
            console.print(
                f"[green]✓[/green] {label}: "
                f"{len(content):,} rows loaded in {elapsed:.1f}s"
            )
        finally:
            conn.close()
            # Schema changes and inserts autocommit. Advance the revision shared
            # by SQL and tool caches even if a later step (e.g. indexing) fails.
            invalidate_sql_cache(db_path)


def run_query(
    table: TableName,
    where: str | None = None,
    like: str | None = None,
    years: list[int] | None = None,
    details: list[str] | None = None,
    columns: str | list[str] = "",
) -> pd.DataFrame | None:
    """Execute a parameterized query on the specified table in the database.

    Args:
        table: The table to query.
        where: The column name for the WHERE clause. Defaults to None.
        like: The value for the ILIKE clause. Defaults to None.
        years: The years to filter by. Defaults to None.
        details: Detail levels to show (reserves, resources,
            inplace, cumprod, rate, all).
        columns: The columns to select. Defaults to "".

    Returns:
        The query results as a pandas DataFrame, or None if the query fails.
    """
    if not Config.get_db_file().exists():
        logging.error(
            """
        Database file does not exist. Try to run this command first:

            esdc fetch --save
        """
        )
        return None

    if _is_sqlite_database(Config.get_db_file()):
        logging.error(
            "Database is in SQLite format. "
            "Run 'esdc fetch --save' to rebuild in DuckDB format."
        )
        return None

    try:
        query, params = SQLSanitizer.build_query(
            table, where=where, like=like, years=years, details=details, columns=columns
        )
        conn = get_duckdb_connection(Config.get_db_file(), read_only=True)
        try:
            df = conn.execute(query, params).fetchdf()
        finally:
            conn.close()
    except duckdb.Error as e:
        logging.error("Cannot query data. Message: %s", e)
        return None

    return df


def _execute_sql_script(
    conn: duckdb.DuckDBPyConnection,
    script: str | Path,
    replacements: dict[str, str] | None = None,
) -> None:
    """Execute a SQL script that may contain multiple statements.

    Splits on ';' and executes each non-empty statement.

    Args:
        conn: Active duckdb connection.
        script: Either a SQL script filename (in esdc/sql/) or
            raw SQL content to execute directly.
        replacements: Optional dict of template replacements.
            e.g. {"{table_name}": "project_resources"}
    """
    if isinstance(script, Path) or not script.strip().startswith(
        ("-", "C", "D", "A", "S", "I", "U")
    ):
        sql_content = _load_sql_script(str(script))
    else:
        sql_content = script

    if replacements:
        for placeholder, value in replacements.items():
            sql_content = sql_content.replace(placeholder, value)

    statements = [s.strip() for s in sql_content.split(";") if s.strip()]
    for stmt in statements:
        conn.execute(stmt)


def check_indexes(conn: duckdb.DuckDBPyConnection) -> dict:
    """Check the status of FTS, B-tree, and embedding indexes.

    Returns a dict with keys:
        fts_indexes: list of dicts with table, exists, column_count
        btree_indexes: list of dicts with name, table, exists
        embeddings: dict with table_exists, row_count, hnsw_exists
    """
    result: dict = {
        "fts_indexes": [],
        "btree_indexes": [],
        "embeddings": {
            "table_exists": False,
            "row_count": 0,
            "hnsw_exists": False,
        },
    }

    fts_tables = ["project_resources", "project_timeseries"]
    existing_tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchall()
    }

    fts_schemas = {
        row[0]
        for row in conn.execute(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name LIKE 'fts_main_%'"
        ).fetchall()
    }

    for table in fts_tables:
        fts_schema = f"fts_main_{table}"
        col_count = 0
        if fts_schema in fts_schemas:
            try:
                cols = conn.execute(
                    f"SELECT column_name FROM information_schema.columns "
                    f"WHERE table_schema = '{fts_schema}' AND table_name = 'fields'"
                ).fetchall()
                col_count = len(cols)
            except duckdb.Error:
                col_count = 0
        result["fts_indexes"].append(
            {
                "table": table,
                "exists": fts_schema in fts_schemas,
                "column_count": col_count,
            }
        )

    btree_expected = [
        ("idx_project_resources_report_year", "project_resources"),
        ("idx_project_resources_agg", "project_resources"),
        ("idx_project_timeseries_report_year", "project_timeseries"),
        ("idx_project_timeseries_agg", "project_timeseries"),
    ]

    existing_indexes = {
        row[0]
        for row in conn.execute("SELECT index_name FROM duckdb_indexes()").fetchall()
    }

    for idx_name, table in btree_expected:
        result["btree_indexes"].append(
            {
                "name": idx_name,
                "table": table,
                "exists": idx_name in existing_indexes,
            }
        )

    if "project_embeddings" in existing_tables:
        result["embeddings"]["table_exists"] = True
        try:
            row = conn.execute("SELECT COUNT(*) FROM project_embeddings").fetchone()
            result["embeddings"]["row_count"] = (row or (0,))[0]
        except duckdb.Error:
            result["embeddings"]["row_count"] = 0

    result["embeddings"]["hnsw_exists"] = "idx_hnsw_embeddings" in existing_indexes

    return result


def check_table_stats(conn: duckdb.DuckDBPyConnection) -> list[dict]:
    """Check row counts per report_year for each data table.

    Returns list of dicts with keys:
        table: table name
        total: total row count
        years: list of (report_year, count) tuples
    """
    tables = ["project_resources", "project_timeseries"]
    result = []

    existing_tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchall()
    }

    for table in tables:
        if table not in existing_tables:
            result.append({"table": table, "total": 0, "years": []})
            continue

        total = (conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone() or (0,))[0]
        rows = conn.execute(
            f"SELECT report_year, COUNT(*) FROM {table} "
            f"GROUP BY report_year ORDER BY report_year"
        ).fetchall()

        result.append(
            {
                "table": table,
                "total": total,
                "years": [(row[0], row[1]) for row in rows],
            }
        )

    return result


def verify_indexes(conn: duckdb.DuckDBPyConnection) -> dict:
    """Run functional verification on FTS, HNSW, and B-tree indexes.

    Returns a dict with keys:
        fts: list of dicts with table, functional, result_count
        hnsw: dict with functional, result_count
        btree: list of dicts with name, functional
    """
    result: dict = {
        "fts": [],
        "hnsw": {"functional": False, "result_count": 0},
        "btree": [],
    }

    existing_tables = {
        row[0]
        for row in conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'main'"
        ).fetchall()
    }

    fts_schemas = {
        row[0]
        for row in conn.execute(
            "SELECT schema_name FROM information_schema.schemata "
            "WHERE schema_name LIKE 'fts_main_%'"
        ).fetchall()
    }

    fts_tests = [
        ("project_resources", "duri"),
        ("project_timeseries", "duri"),
    ]
    if fts_schemas:
        with contextlib.suppress(duckdb.Error):
            load_duckdb_extension(conn, "fts")
    for table, test_query in fts_tests:
        fts_schema = f"fts_main_{table}"
        if table not in existing_tables or fts_schema not in fts_schemas:
            result["fts"].append(
                {"table": table, "functional": False, "result_count": 0}
            )
            continue

        try:
            count = (
                conn.execute(
                    f"SELECT COUNT(*) FROM {table} "
                    f"WHERE {fts_schema}.match_bm25(uuid, '{test_query}') "
                    f"IS NOT NULL"
                ).fetchone()
                or (0,)
            )[0]
            result["fts"].append(
                {
                    "table": table,
                    "functional": count > 0,
                    "result_count": count,
                }
            )
        except duckdb.Error:
            result["fts"].append(
                {"table": table, "functional": False, "result_count": 0}
            )

    if "project_embeddings" in existing_tables:
        try:
            dim = (
                conn.execute(
                    "SELECT array_length(embedding) FROM project_embeddings LIMIT 1"
                ).fetchone()
                or (0,)
            )[0]

            import numpy as np

            test_vec = ",".join(str(v) for v in np.random.rand(dim))
            count = (
                conn.execute(
                    f"SELECT COUNT(*) FROM project_embeddings "
                    f"WHERE array_cosine_similarity(embedding, "
                    f"[{test_vec}]::FLOAT[{dim}]) > 0.5"
                ).fetchone()
                or (0,)
            )[0]
            result["hnsw"] = {"functional": True, "result_count": count}
        except (duckdb.Error, Exception):
            result["hnsw"] = {"functional": False, "result_count": 0}

    btree_expected = [
        ("idx_project_resources_report_year", "project_resources"),
        ("idx_project_resources_agg", "project_resources"),
        ("idx_project_timeseries_report_year", "project_timeseries"),
        ("idx_project_timeseries_agg", "project_timeseries"),
    ]

    existing_indexes = {
        row[0]
        for row in conn.execute("SELECT index_name FROM duckdb_indexes()").fetchall()
    }

    for idx_name, table in btree_expected:
        if table not in existing_tables:
            result["btree"].append({"name": idx_name, "functional": False})
            continue

        if idx_name not in existing_indexes:
            result["btree"].append({"name": idx_name, "functional": False})
            continue

        try:
            col = "report_year" if "report_year" in idx_name else "wk_id"
            conn.execute(
                f"SELECT COUNT(*) FROM {table} WHERE {col} = 2024 LIMIT 1"
            ).fetchone()
            result["btree"].append({"name": idx_name, "functional": True})
        except duckdb.Error:
            result["btree"].append({"name": idx_name, "functional": False})

    return result


def invalidate_sql_cache(db_path: str | Path | None = None) -> None:
    """Advance the data revision and clear entries without unlinking live caches."""
    bump_data_revision(db_path)
    _clear_disk_cache(Config.get_cache_dir() / "sql_results")


def _clear_disk_cache(cache_dir: Path, live: diskcache.Cache | None = None) -> None:
    """Best-effort cleanup after invalidation, scoped to the active cache directory."""
    import sqlite3

    import diskcache

    try:
        if live is not None and live.directory == str(cache_dir):
            live.clear()
        elif cache_dir.is_dir():
            with diskcache.Cache(str(cache_dir)) as cache:
                cache.clear()
    except (OSError, sqlite3.Error, diskcache.Timeout) as exc:
        # Reads already use the new revision. Cache maintenance must never
        # turn a committed load into a failure or mask the load error.
        logging.warning("Could not clear cache %s: %s", cache_dir, exc)
    _record_cache_invalidation(cache_dir)


def _record_cache_invalidation(cache_dir: Path) -> None:
    """Record the timestamp of cache invalidation.

    Stores the timestamp in a sibling file for cache diagnostics.
    """
    cache_root = cache_dir.parent
    timestamp_file = cache_root / ".last_invalidated"
    now = datetime.datetime.now().isoformat()
    try:
        cache_root.mkdir(parents=True, exist_ok=True)
        timestamp_file.write_text(now)
    except OSError as e:
        logging.warning("Could not record cache invalidation timestamp: %s", e)


def get_last_cache_invalidation() -> str | None:
    """Get the timestamp of the last cache invalidation.

    Returns:
        ISO timestamp string or None if never invalidated.
    """
    cache_root = Config.get_cache_dir()
    timestamp_file = cache_root / ".last_invalidated"
    if timestamp_file.exists():
        try:
            return timestamp_file.read_text().strip()
        except OSError:
            return None
    return None
