"""Database revisions shared by ESDC writers and cached serving reads."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import stat
import tempfile
from collections import OrderedDict
from contextlib import suppress
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from esdc.configs import Config

logger = logging.getLogger(__name__)

# A failed invalidation must never turn a committed write into a reported
# failure. Preserve local invalidation even if we cannot publish the marker.
_local_generations: dict[Path, bytes] = {}


def _database_path(db_path: str | Path | None) -> Path | None:
    path = Config.get_db_file() if db_path is None else db_path
    if not str(path) or str(path).startswith(":memory:"):
        return None
    return Path(path).expanduser().resolve()


def _marker(path: Path) -> Path:
    return path.with_name(f".{path.name}.esdc-revision")


def _generation(path: Path) -> bytes:
    marker = _marker(path)
    try:
        if not stat.S_ISREG(marker.lstat().st_mode):
            raise OSError("Invalid revision marker type")
        with marker.open("rb") as f:
            token = f.read(17)
    except FileNotFoundError:
        return b""
    if len(token) != 16:
        raise OSError("Invalid revision marker")
    return token


def _signature(path: Path, *, sqlite_wal: bool = False) -> tuple[int, ...] | None:
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    # The first mode=ro connection can create an empty SQLite WAL. It holds
    # no frames and has the same visible contents as an absent sidecar.
    if sqlite_wal and st.st_size == 0:
        return None
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def data_revision(db_path: str | Path | None = None) -> str:
    """Fingerprint an authorized local database, defaulting to the main DB.

    Callers select and authorize the actual file before looking up a result.
    Observe external replacements and writes, including uncheckpointed DuckDB
    and SQLite WALs. Reading a revision never opens the DB or creates a file.
    """
    try:
        path = _database_path(db_path)
        if path is None:
            return secrets.token_hex(32)
        identity = (
            os.path.normcase(path),
            _signature(path),
            _signature(Path(f"{path}.wal")),
            _signature(Path(f"{path}-wal"), sqlite_wal=True),
            _generation(path),
            _local_generations.get(path),
        )
    except (OSError, RuntimeError, ValueError):
        # Unreadable state must never match an earlier successful lookup.
        return secrets.token_hex(32)
    return hashlib.sha256(ascii(identity).encode("ascii")).hexdigest()


def bump_data_revision(db_path: str | Path | None = None) -> None:
    """Publish a fresh generation after a write, independently of DiskCache.

    Atomic replacement beside the canonical DB works across processes and
    cache directories. Random generations avoid read-modify-write races and
    do not depend on clock resolution.
    """
    token = secrets.token_bytes(16)
    path = None
    temporary = None
    try:
        path = _database_path(db_path)
        if path is None:
            return
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            temporary = Path(tmp.name)
            tmp.write(token)
        os.replace(temporary, _marker(path))
        _local_generations.pop(path, None)
    except (OSError, RuntimeError, ValueError) as exc:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink()
        if path is not None:
            _local_generations[path] = token
        logger.warning("Could not publish data revision: %s", exc)


# DuckDB reports several session-dependent functions as CONSISTENT. Admit
# known analytical functions; extensions, macros and new builtins default to
# bypassing the result cache. Operators also appear as functions in the AST.
_FUNCTIONS = frozenset(
    """
    + - * / // % ^ ** || ~~ ~~* !~~ !~~*
    abs ceil ceiling floor greatest least ln log log10 pow power round sign sqrt
    trunc truncate
    avg count count_star countif max median min quantile_cont quantile_disc
    stddev stddev_pop stddev_samp sum var_pop var_samp variance
    concat concat_ws contains ends_with left length lower ltrim regexp_extract
    regexp_matches regexp_replace replace right rtrim starts_with substr substring
    trim upper
    date_diff date_part date_trunc day month strftime year
    coalesce if ifnull nullif generate_series range unnest
    """.split()  # noqa: SIM905
)
_SESSION_NAMES = {"localtime", "localtimestamp", "session_user", "system_user", "user"}


class SqlMetadata(NamedTuple):
    cacheable: bool = False
    source_table: str | None = None


# Keep statement fingerprints and public table names, never the SQL literals.
_sql_metadata: OrderedDict[bytes, SqlMetadata] = OrderedDict()
_approval_lock = Lock()


def _source_table(statement: dict) -> str | None:
    """Identify one unambiguous ESDC table or view in the parsed SELECT."""
    pending: list[object] = [statement]
    table = None
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, dict):
            # A CTE can shadow an actual view; table functions can read other
            # sources. Do not attribute these or joins to a single table.
            if "cte_map" in node or node.get("type") == "TABLE_FUNCTION":
                return None
            if node.get("type") == "BASE_TABLE":
                name = node["table_name"].lower()
                if (
                    node.get("schema_name", "main").lower() != "main"
                    or (table is not None and name != table)
                    or not re.fullmatch(
                        r"(?:project|field|wa|nkri)_(?:resources|timeseries)", name
                    )
                ):
                    return None
                table = name
            pending.extend(node.values())
    return table


def _cacheable_node(node: object, sql: bytes) -> bool:
    if isinstance(node, list):
        return all(_cacheable_node(item, sql) for item in node)
    if not isinstance(node, dict):
        return True
    if "sample" in node or node.get("type") in ("SHOW_REF", "VALUE_PARAMETER"):
        return False
    if node.get("type") == "BASE_TABLE":
        # DuckDB parses file literals as plain table names. query_location
        # is a UTF-8 byte offset. Even unquoted file.csv can trigger a scan.
        name = node["table_name"].lower()
        if (
            sql[node["query_location"]] in b"'$"
            or node.get("schema_name")
            or node.get("catalog_name")
            or not re.fullmatch(r"[a-z_][a-z_0-9]*", name)
            or name.startswith(("duckdb_", "pg_", "pragma_", "sqlite_"))
        ):
            return False
    if node.get("class") in ("FUNCTION", "WINDOW") and (
        node.get("function_name") not in _FUNCTIONS
        or node.get("catalog")
        or node.get("schema", "main") != "main"
    ):
        return False
    if node.get("class") == "CAST":
        target = node["cast_type"]["id"]
        if "TIME ZONE" in target:
            return False
        literal = node["child"].get("value", {}).get("value")
        if target.startswith(("DATE", "TIME")) and str(literal).lower() in (
            "now",
            "today",
            "tomorrow",
            "yesterday",
        ):
            return False
    if node.get("class") == "COLUMN_REF":
        # CURRENT_TIMESTAMP and its quoted variant are parsed as column refs.
        name = node["column_names"][-1].lower()
        if name.startswith("current_") or name in _SESSION_NAMES:
            return False
    return all(_cacheable_node(value, sql) for value in node.values())


def sql_metadata(query: str) -> SqlMetadata:
    """Recognize a single, ordinary DuckDB read over ESDC tables and views.

    Parse the SQL as a bound string, without executing it or opening the
    target DB. This distinguishes comments and literals from identifiers even
    in nested subqueries. Assumes trusted, deterministic local view definitions;
    cache eligibility is independent of authorization to execute a query.
    """
    import duckdb

    if not query or len(query) > 65536 or "\x00" in query:
        return SqlMetadata()
    try:
        sql = query.encode()
        digest = hashlib.sha256(sql).digest()
        with _approval_lock:
            if digest in _sql_metadata:
                _sql_metadata.move_to_end(digest)
                return _sql_metadata[digest]

        # Use an independent cursor for each worker; never execute on the
        # shared default connection itself.
        with duckdb.default_connection().cursor() as parser:
            row = parser.execute(
                "SELECT json_serialize_sql(?, skip_empty := true, skip_null := true)",
                [query],
            ).fetchone()
        if not row:
            return SqlMetadata()
        parsed = json.loads(row[0])
        if parsed["error"] or len(parsed["statements"]) != 1:
            return SqlMetadata()
        statement = parsed["statements"][0]
        if statement["node"]["type"] not in ("SELECT_NODE", "SET_OPERATION_NODE"):
            return SqlMetadata()
        metadata = SqlMetadata(
            _cacheable_node(statement, sql), _source_table(statement)
        )
    except (
        duckdb.Error,
        AttributeError,
        LookupError,
        OverflowError,
        TypeError,
        ValueError,
        RecursionError,
    ):
        return SqlMetadata()

    with _approval_lock:
        _sql_metadata[digest] = metadata
        if len(_sql_metadata) > 256:
            _sql_metadata.popitem(last=False)
    return metadata


def is_cacheable_sql(query: str) -> bool:
    return sql_metadata(query).cacheable
