"""LangChain tools backing the chat agent's domain actions."""

# Standard library
import asyncio
import hashlib
import json
import logging
import re
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Annotated, Any
from weakref import WeakValueDictionary

# Third-party
import diskcache
import duckdb
from langchain.tools import tool
from pydantic import Field

# First-party (no circular deps — doc_schema.py only imports yaml/stdlib)
from esdc import embedders
from esdc.chat.domain_knowledge.doc_schema import enum_values, render_tool_context
from esdc.configs import Config
from esdc.data_cache import bump_data_revision, data_revision, is_cacheable_sql
from esdc.knowledge.publication import (
    MIRRORED_TABLES,
    require_current_projection,
    verify_read_revision,
)
from esdc.metrics import current_request, observe
from esdc.pod_registry.store import get_esdc_sqlite_path
from esdc.query_results import (
    MAX_QUERY_ROWS,
    SQL_TIMEOUT,
    database_tool,
    fetch_preview,
    share_query,
)
from esdc.sql_worker import SqlQueueFull, check_cancelled, run_sql_worker

logger = logging.getLogger("esdc.chat.tools")

_MAX_SEARCH_RESULTS = 100
_SearchLimit = Annotated[int, Field(ge=1, le=_MAX_SEARCH_RESULTS)]

_sql_cache: diskcache.Cache | None = None
_tool_cache: diskcache.Cache | None = None
_cache_lock = threading.Lock()
# Only remember query fingerprints whose bound dependencies were inspected
# against this exact catalog revision. No SQL text or connection is retained.
_ordinary_reads: OrderedDict[str, None] = OrderedDict()
_MISSING = object()
_FORMAT_VERSION = 4


def _rewrite_with_fts(query: str) -> str:
    """Compatibility hook: a token index cannot prefilter arbitrary substrings.

    Even a non-empty BM25 match can omit rows and change aggregates. Token
    search is explicit in the semantic search tool and in caller-supplied SQL.
    """
    return query


def _get_cache() -> diskcache.Cache:
    """Reuse the SQL cache handle across readers of the same cache directory."""
    global _sql_cache
    cache_dir = str(Config.get_cache_dir() / "sql_results")
    with _cache_lock:
        if _sql_cache is None or _sql_cache.directory != cache_dir:
            _sql_cache = diskcache.Cache(
                cache_dir, size_limit=500_000_000, statistics=True
            )
        return _sql_cache


def _get_cache_key(sql: str, db_path: str | Path | None = None) -> str:
    revision = data_revision(db_path or Config.get_chat_db_path())
    source = data_revision(get_esdc_sqlite_path())
    scope = "server" if current_request.get() is not None else "local"
    payload = (
        f"sql:{_FORMAT_VERSION}:{scope}:{MAX_QUERY_ROWS}:{revision}:{source}:{sql}"
    )
    return hashlib.sha256(payload.encode()).hexdigest()


def _get_tool_cache() -> diskcache.Cache:
    """Reuse the tool cache handle; data revisions select the current keys."""
    global _tool_cache
    cache_dir = str(Config.get_cache_dir() / "tool_results")
    with _cache_lock:
        if _tool_cache is None or _tool_cache.directory != cache_dir:
            _tool_cache = diskcache.Cache(
                cache_dir, size_limit=500_000_000, statistics=True
            )
        return _tool_cache


def _lookup(cache: diskcache.Cache, key: str, kind: str = "tool") -> str | None:
    """Use a single DiskCache lookup so statistics include misses."""
    value = cache.get(key, _MISSING)
    if isinstance(value, str):
        observe(f"{kind}_cache_hit")
        return value
    observe(f"{kind}_cache_miss")
    return None


def _save_tool_result(cache: diskcache.Cache, key: str, result: str) -> None:
    check_cancelled()
    cache.set(key, result)


_corpus_embedder = None
_corpus_embedder_signature: tuple | None = None
_embedder_lock = threading.Lock()


def _get_corpus_embedder():
    """Resolve one service client for corpus tools, reused while the config stands.

    Corpus tools embed through the configured HTTP service, so this goes through the
    factory rather than constructing an in-process model. The client is cached for the
    process because a chat turn should not rebuild it per tool call, and it is rebuilt
    as soon as the effective config changes — backend, host, wire model or credential —
    because the client on hand was built for a config that no longer applies.
    """
    global _corpus_embedder, _corpus_embedder_signature

    with _embedder_lock:
        signature = embedders.config_signature()
        if _corpus_embedder is None or signature != _corpus_embedder_signature:
            _corpus_embedder = embedders.get_embedder()
            _corpus_embedder_signature = signature
        return _corpus_embedder


_semantic_resolver_tls = threading.local()


def _get_semantic_resolver():
    """Reuse one SemanticResolver PER THREAD for the semantic_search tool.

    Reusing the resolver instance (not just the embedder) is what lets its
    DB-signature-keyed semantic_meta pin memo actually pay off: a fresh
    SemanticResolver() per call meant the memo never survived past a single
    tool invocation. semantic_search is a sync LangChain tool run on a
    threadpool worker, and the chat server serves requests concurrently, so
    a single module-global resolver would let two threads share one
    DuckDBPyConnection -- a non-thread-safe object -- and race on
    resolver.close() (thread X nulling self._conn while thread Y is
    mid-query). Caching per-thread instead keeps the memo win without any
    cross-thread sharing: each thread gets its own resolver (and its own
    connection), and resolver.close() in the caller's finally block only
    ever affects that thread's own connection.
    """
    resolver = getattr(_semantic_resolver_tls, "resolver", None)
    db_path = Config.get_chat_db_path()
    if resolver is None or getattr(_semantic_resolver_tls, "path", None) != db_path:
        from esdc.search.semantic_resolver import SemanticResolver

        resolver = SemanticResolver(db_path=db_path, read_only=True)
        _semantic_resolver_tls.resolver = resolver
        _semantic_resolver_tls.path = db_path
    return resolver


def _get_disk_cache_stats(
    cache: diskcache.Cache | None,
    cache_dir_name: str,
    size_limit: int = 500_000_000,
) -> dict[str, Any]:
    """Get statistics from a diskcache.Cache instance.

    Opens a temporary read-only handle (without statistics=True) so that
    esdc status does not interfere with the live cache's hit/miss counters.
    Stats are persisted by diskcache in its internal SQLite database, so
    hits/misses are readable even from a separate process.

    Args:
        cache: The global cache handle, or None if not yet initialized.
        cache_dir_name: Subdirectory name (e.g. "sql_results" or "tool_results").
        size_limit: Maximum cache size in bytes.

    Returns:
        Dict with cache diagnostics.
    """
    cache_dir = Config.get_cache_dir() / cache_dir_name

    if not cache_dir.exists():
        return {
            "directory": str(cache_dir),
            "entries": 0,
            "size_bytes": 0,
            "size_limit": size_limit,
            "hits": 0,
            "misses": 0,
            "hit_rate": None,
        }

    # Open a temporary handle to read stats from disk.
    # Use statistics=False (default) to avoid incrementing counters
    # in this process — we only want to read what the live process wrote.
    try:
        temp_cache = diskcache.Cache(str(cache_dir))
    except (FileNotFoundError, OSError):
        return {
            "directory": str(cache_dir),
            "entries": 0,
            "size_bytes": 0,
            "size_limit": size_limit,
            "hits": 0,
            "misses": 0,
            "hit_rate": None,
        }
    try:
        stats = temp_cache.stats()  # type: ignore[union-attr]
        hits: int = stats[0]  # type: ignore[assignment]
        misses: int = stats[1]  # type: ignore[assignment]
        entries = len(temp_cache)  # type: ignore[arg-type]
        volume = temp_cache.volume()  # type: ignore[union-attr]
        limit = temp_cache.size_limit  # type: ignore[attr-defined]
    except (FileNotFoundError, OSError):
        hits, misses, entries, volume, limit = 0, 0, 0, 0, size_limit
    finally:
        temp_cache.close()
    total = hits + misses
    return {
        "directory": str(cache_dir),
        "entries": entries,
        "size_bytes": volume,
        "size_limit": limit,
        "hits": hits,
        "misses": misses,
        "hit_rate": hits / total if total > 0 else None,
    }


def get_sql_cache_stats() -> dict[str, Any]:
    """Get SQL cache statistics for diagnostics.

    Returns:
        Dict with cache size, entries, hits, misses, and hit rate.
    """
    return _get_disk_cache_stats(_sql_cache, "sql_results")


def get_tool_cache_stats() -> dict[str, Any]:
    """Get tool cache statistics for diagnostics.

    Returns:
        Dict with cache size, entries, hits, misses, and hit rate.
    """
    return _get_disk_cache_stats(_tool_cache, "tool_results")


def _tool_cache_key(tool_name: str, **kwargs: Any) -> str:
    """Fingerprint the actual sources and options affecting the returned data."""
    inputs: dict[str, Any] = {
        "version": _FORMAT_VERSION,
        "revision": data_revision(Config.get_chat_db_path()),
        "args": kwargs,
    }
    if tool_name == "explore_entity":
        inputs["graph"] = _knowledge_revision()
    if tool_name == "list_tables":
        from esdc.knowledge.guideline import default_guideline_path

        inputs["source"] = data_revision(get_esdc_sqlite_path())
        inputs["guideline"] = data_revision(default_guideline_path())
        inputs["section_learning"] = Config.get_iris_config()["section_learning"]
    vector_aggregate = (
        tool_name == "aggregate_documents"
        and kwargs.get("query") is not None
        and kwargs.get("match") in {"semantic", "hybrid"}
    )
    if tool_name in {"search_remarks", "search_documents"} or vector_aggregate:
        inputs["model"] = embedders.MODEL_ID
        try:
            inputs["service"] = embedders.config_signature()
        except embedders.EmbeddingConfigError:
            # Let readiness checks and keyword fallback run without a service.
            inputs["service"] = None
    if tool_name == "search_documents" or vector_aggregate:
        from esdc.corpus.store import _QUERY_INSTRUCT

        cfg = Config.get_corpus_config()
        inputs["instruction"] = _QUERY_INSTRUCT if cfg.get("query_instruct") else ""
        if tool_name == "search_documents":
            from esdc.model_settings import ModelConfigurationRequired

            inputs["ranking"] = {
                k: cfg.get(k) for k in ("rerank_pool", "max_chunks_per_doc")
            }
            try:
                task = Config.resolve_model_task("rerank")
            except ModelConfigurationRequired:
                task = None
            if task and task.enabled and task.mode == "model" and task.primary:
                target = task.primary
                inputs["reranker"] = (
                    target.connection,
                    target.model,
                    target.provider.get("provider_type"),
                    target.provider.get("base_url"),
                    hashlib.sha256(
                        str(target.provider.get("api_key")).encode()
                    ).hexdigest(),
                )
    payload = json.dumps(inputs, sort_keys=True, default=str)
    return f"{tool_name}:{hashlib.sha256(payload.encode()).hexdigest()}"


def invalidate_tool_cache() -> bool:
    """Advance the revision and report whether tool cache cleanup succeeded."""
    from esdc.dbmanager import _clear_disk_cache

    bump_data_revision()
    return _clear_disk_cache(Config.get_cache_dir() / "tool_results", _tool_cache)


def reset_sql_cache() -> bool:
    """Advance the revision and report whether SQL cache cleanup succeeded."""
    from esdc.dbmanager import _clear_disk_cache

    bump_data_revision()
    return _clear_disk_cache(Config.get_cache_dir() / "sql_results", _sql_cache)


def _validate_table_name(name: str | None) -> str | None:
    """Validate table name to prevent SQL injection.

    Only allows alphanumeric characters, underscores, and hyphens.
    """
    if not name:
        return None
    if re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        return name
    return None


def get_db_connection(
    db_path: str | None = None, *, isolated: bool = False
) -> duckdb.DuckDBPyConnection:
    """Get a database connection.

    Caller is responsible for closing the connection.
    For context manager usage, wrap with 'with get_db_connection() as conn:'
    """
    if not db_path:
        db_path = str(Config.get_chat_db_path())

    path_obj = Path(db_path)
    if not path_obj.is_file():
        raise FileNotFoundError(
            f"Database file not found: {db_path}\n"
            f"Please run 'esdc fetch' to download the database, "
            f"or check your configuration in ~/.esdc/config.yaml"
        )

    with open(path_obj, "rb") as f:
        if f.read(6) == b"SQLite":
            raise RuntimeError(
                f"Database at {db_path} is in SQLite format. "
                f"Run 'esdc fetch --save' to rebuild in DuckDB format."
            )

    from esdc.dbmanager import get_duckdb_connection

    return get_duckdb_connection(db_path, read_only=True, isolated=isolated)


@dataclass
class _SqlRequest:
    path: str
    key: str | None
    ttl: int
    pending: str | None = None

    def publish(self) -> None:
        """Publish only complete results, using the revision observed at start."""
        if self.key is not None and self.pending is not None:
            _get_cache().set(self.key, self.pending, expire=self.ttl)


def _prepare_sql(query: str, db_path: str | None) -> _SqlRequest:
    # A model-supplied argument must never select a different server database,
    # including a file already cached by the CLI. Authorize before cache lookup.
    if current_request.get() is not None:
        path = Config.get_chat_db_path().resolve()
        if db_path and Path(db_path) != path:
            raise PermissionError("Only the configured chat database is available.")
    else:
        path = (Path(db_path) if db_path else Config.get_chat_db_path()).resolve()
    ttl = int(Config.get_sql_cache_ttl())
    key = None
    if ttl > 0 and path.is_file() and is_cacheable_sql(query):
        key = _get_cache_key(query, path)
    return _SqlRequest(str(path), key, ttl)


@tool("SQL Executor")
async def execute_sql(
    query: Annotated[
        str, "A valid SQL SELECT query to execute against the ESDC database."
    ],
    db_path: Annotated[str | None, "Local use only. Omit for server requests."] = None,
) -> str:
    """Execute a SQL query against the ESDC database.

    Returns results as a formatted table. Use this tool when the user wants
    to query data from the database.
    Only SELECT queries are allowed for safety.

    For spatial questions, resolve entities with Spatial Resolver first and
    inspect ``spatial_layer_catalog`` for published overlay tables. The
    ``project_resources`` projection has no geometry columns; coordinates or
    catalogued spatial layers provide geometry when available. Discover the
    actual published table before querying it::

        SELECT layer_id, name, source_crs, table_name
        FROM spatial_layer_catalog;

    Inspect the returned table schema to identify its geometry column before
    using spatial SQL functions.

    For domain context about KSMI levels, entities, or transitions,
    call knowledge_traversal first.

    This is an async tool that runs the query in a thread pool to avoid blocking
    the event loop, keeping the UI responsive during database operations.
    """
    query = query.strip()
    try:
        request = await asyncio.to_thread(_prepare_sql, query, db_path)

        async def run() -> str:
            result = await run_sql_worker(
                lambda: _execute_sql_sync(query, db_path, _request=request),
                timeout=SQL_TIMEOUT,
            )
            # A cancelled or timed-out worker can finish just as interrupt()
            # arrives. Only this successful await can publish its result.
            if request.pending is not None:
                await asyncio.to_thread(request.publish)
            return result

        return await share_query(request.key, run)
    except SqlQueueFull as exc:
        return f"Error: {exc}"
    except asyncio.TimeoutError:
        logger.warning("[SQL] Query timed out after %ss", SQL_TIMEOUT)
        return (
            f"Error: Query timed out after {SQL_TIMEOUT} seconds. "
            "Try simplifying your query."
        )
    except Exception as e:
        return f"Error: {e}"


def _execute_sql_sync(
    query: str, db_path: str | None = None, *, _request: _SqlRequest | None = None
) -> str:
    """Synchronous SQL execution (runs in thread pool to avoid blocking)."""
    query = query.strip()

    if not re.match(r"select\b", query, re.IGNORECASE):
        return "Error: Only SELECT queries are allowed. Attempted to execute: " + query

    try:
        request = _request or _prepare_sql(query, db_path)
        if request.key is not None:
            with _cache_lock:
                ordinary = request.key in _ordinary_reads
            if ordinary:
                cached = _lookup(_get_cache(), request.key, "sql")
                if cached is not None:
                    return cached
        else:
            ordinary = False
        conn = get_db_connection(
            request.path, isolated=current_request.get() is not None
        )
        start = perf_counter()
        try:
            if ";" in query and len(conn.extract_statements(query)) != 1:
                return "Error: Only SELECT queries are allowed. Use a single statement."
            check_cancelled()
            revision = require_current_projection(conn, query)
            if request.key is not None and not ordinary:
                cached = _lookup(_get_cache(), request.key, "sql")
                if revision is None:
                    with _cache_lock:
                        _ordinary_reads[request.key] = None
                        if len(_ordinary_reads) > 512:
                            _ordinary_reads.popitem(last=False)
                if cached is not None:
                    verify_read_revision(revision)
                    return cached
            result = conn.execute(query)
            if not result.description:
                return "Query executed successfully. No results to display."
            header = " | ".join(col[0] for col in result.description)
            rows, total = fetch_preview(result, MAX_QUERY_ROWS)
            verify_read_revision(revision)
        finally:
            conn.close()
            observe("sql_query_ms", (perf_counter() - start) * 1000)

        if not rows:
            text = "Query executed successfully. No results returned."
        else:
            lines = [header, "-" * len(header)]
            lines.extend(" | ".join(map(str, row)) for row in rows)
            if total > len(rows):
                lines.append(f"\n... ({total - len(rows)} more rows not shown)")
            lines.append(f"\n({total} rows returned)")
            text = "\n".join(lines)

        if request.key is not None:
            request.pending = text
            if _request is None:
                request.publish()
        return text
    except FileNotFoundError as e:
        return str(e)
    except duckdb.Error as e:
        return f"SQL Error: {e}"
    except Exception as e:
        return f"Error: {e}"


@database_tool("Schema Inspector")
def get_schema(
    table_name: Annotated[
        str | None,
        "The name of the table to get schema for. If not provided, returns schema for all tables.",  # noqa: E501
    ] = None,
) -> str:
    """Get the schema (column names and types) for tables in the ESDC database.

    Use this tool to understand the structure of tables.
    """
    safe_table_name = _validate_table_name(table_name)
    if table_name and not safe_table_name:
        return f"Error: Invalid table name '{table_name}'. Only alphanumeric, underscore, and hyphen allowed."  # noqa: E501

    cache = _get_tool_cache()
    cache_key = _tool_cache_key("get_schema", table_name=safe_table_name)
    cached = _lookup(cache, cache_key)
    if cached is not None:
        return cached

    conn = None
    try:
        conn = get_db_connection()

        if safe_table_name:
            result = conn.execute(f'DESCRIBE "{safe_table_name}"')
            columns = result.fetchall()

            if not columns:
                return f"Table '{table_name}' not found."

            output = f"Schema for '{table_name}':\n"
            output += "Column | Type | Nullable | Default\n"
            output += "-" * 50 + "\n"

            for col in columns:
                nullable = "Yes" if col[2] == "YES" else "No"
                default_val = col[4] if col[4] is not None else ""
                output += f"{col[0]} | {col[1]} | {nullable} | {default_val}\n"

        else:
            result = conn.execute(
                "SELECT table_name, string_agg(column_name, ', ' ORDER BY "
                "ordinal_position) FROM information_schema.columns "
                "WHERE table_schema = 'main' AND table_catalog = current_database() "
                "GROUP BY table_name ORDER BY table_name"
            )
            output = "Available tables:\n"
            for name, columns_list in result.fetchall():
                output += f"- {name}: {columns_list}\n"

        _save_tool_result(cache, cache_key, output)
        return output

    except FileNotFoundError as e:
        return str(e)
    except duckdb.Error as e:
        return f"SQL Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"
    finally:
        if conn:
            conn.close()


@database_tool("Table Lister")
def list_tables() -> str:
    """List all available tables and views in the ESDC database.

    Use this tool to see what data is available.
    """
    cache = _get_tool_cache()
    cache_key = _tool_cache_key("list_tables")
    cached = _lookup(cache, cache_key)
    if cached is not None:
        return cached

    conn = None
    try:
        conn = get_db_connection()

        result = conn.execute(
            "SELECT table_name as name, table_type as type "
            "FROM information_schema.tables "
            "WHERE table_schema = 'main' AND table_catalog = current_database() "
            "ORDER BY table_type, table_name"
        )
        items = result.fetchall()

        if not items:
            return "No tables or views found in the database."

        output = "Available tables and views:\n\n"

        hidden = {"knowledge_dossiers", "_knowledge_publication"}
        tables = [
            item
            for item in items
            if item[1] == "BASE TABLE" and item[0].casefold() not in hidden
        ]
        views = [item for item in items if item[1] == "VIEW"]

        graph = [t for t in tables if t[0].casefold() in MIRRORED_TABLES]
        revision = None
        if tables:
            output += "Tables:\n"
            if graph:
                try:
                    revision = require_current_projection(
                        conn, f'SELECT * FROM "{graph[0][0]}"'
                    )
                except RuntimeError:
                    tables = [t for t in tables if t not in graph]
                    for name, _ in graph:
                        output += f"  - {name} (stale; run esdc corpus sync)\n"
            # Catalog estimates can include deleted rows. Batch exact counts,
            # quoting catalog identifiers and keeping UNION depth bounded.
            for start in range(0, len(tables), 128):
                batch = tables[start : start + 128]
                parts = []
                for index, (name, _) in enumerate(batch):
                    identifier = name.replace('"', '""')
                    parts.append(
                        f'SELECT {index} AS idx, count(*) FROM main."{identifier}"'
                    )
                counts = dict(conn.execute(" UNION ALL ".join(parts)).fetchall())
                for index, (name, _) in enumerate(batch):
                    output += f"  - {name} ({counts[index]} rows)\n"

        if views:
            output += "\nViews:\n"
            for view in views:
                output += f"  - {view[0]}\n"

        from esdc.dbmanager import get_last_updated

        last_updated = get_last_updated(conn)
        if last_updated:
            output += f"\nData last updated: {last_updated}\n"

        verify_read_revision(revision)
        if not graph or revision is not None:
            _save_tool_result(cache, cache_key, output)
        return output

    except FileNotFoundError as e:
        return str(e)
    except duckdb.Error as e:
        return f"SQL Error: {str(e)}"
    except Exception as e:
        return f"Error: {str(e)}"
    finally:
        if conn:
            conn.close()


@tool("Model Checker")
def list_available_models(provider_type: str = "ollama") -> str:
    """List available models for a given provider type.

    Args:
        provider_type: The provider type (ollama, openai, openai_compatible)
    """
    try:
        from esdc.providers import get_provider

        provider_class = get_provider(provider_type)
        if not provider_class:
            return f"Unknown provider type: {provider_type}"

        models = provider_class.list_models()

        if not models:
            return f"No models available for {provider_type}. The provider may not be configured."  # noqa: E501

        result = f"Available models for {provider_type}:\n"
        for model in models:
            result += f"  - {model}\n"

        return result

    except Exception as e:
        return f"Error: {str(e)}"


@tool("Table Selector")
def get_recommended_table(
    entity_type: Annotated[
        str,
        "Type of entity being queried: 'field', 'work_area', 'wa', 'national', 'nkri', or 'project'. "  # noqa: E501
        "Use 'field' for field-level queries, 'work_area' or 'wa' for work area queries, "  # noqa: E501
        "'national' or 'nkri' for national-level queries, 'project' for project-specific queries.",  # noqa: E501
    ],
    needs_project_detail: Annotated[
        bool,
        "Set to True if you need project-specific columns like project_name, project_remarks, "  # noqa: E501
        "or project-level breakdowns. When False (default), uses pre-aggregated views for better performance.",  # noqa: E501
    ] = False,
) -> str:
    """Get the recommended database table or view for a query.

    This tool helps optimize query performance by selecting the right aggregation level.
    Pre-aggregated views (field_resources, wa_resources, nkri_resources) are much faster
    than querying project_resources when you don't need project-level details.

    WHEN TO USE:
    - Call this BEFORE writing SQL queries to select the optimal table
    - Use for field-level, work area-level, or national-level aggregate queries

    Returns:
    JSON string with:
    - table: Recommended table name
    - explanation: Why this table is recommended
    - hierarchy: The aggregation level of this table

    Examples:
    - Field totals: entity_type='field' → {'table': 'field_resources', ...}
    - Work area summary: entity_type='work_area' → {'table': 'wa_resources', ...}
    - National statistics: entity_type='national' → {'table': 'nkri_resources', ...}
    - Project breakdown: entity_type='field',
    needs_project_detail=True → {'table': 'project_resources', ...}
    """
    import json

    from esdc.chat.domain_knowledge import get_table_for_query

    try:
        table = get_table_for_query(
            entity_type=entity_type, require_detail=needs_project_detail
        )

        hierarchy = {
            "project_resources": "project-level (most detailed)",
            "field_resources": "field-level (pre-aggregated)",
            "wa_resources": "work area-level (pre-aggregated)",
            "nkri_resources": "national-level (pre-aggregated)",
        }

        entity_descriptions = {
            "field": "field-level data",
            "work_area": "work area-level data",
            "wa": "work area-level data",
            "national": "national-level data",
            "nkri": "national-level data",
            "project": "project-specific data",
        }

        entity_key = entity_type.lower().replace(" ", "_")
        if entity_key in ["wilayah_kerja", "work_area", "wa"]:
            entity_desc = "work area-level data"
        elif entity_key in ["lapangan", "field"]:
            entity_desc = "field-level data"
        elif entity_key in ["nasional", "national", "nkri"]:
            entity_desc = "national-level data"
        else:
            entity_desc = entity_descriptions.get(entity_key, "aggregated data")

        explanation = f"Recommended for {entity_desc}"
        if needs_project_detail:
            explanation += " with project-level breakdown"

        return json.dumps(
            {
                "table": table,
                "explanation": explanation,
                "hierarchy": hierarchy.get(table, "aggregation"),
            }
        )

    except Exception as e:
        return json.dumps(
            {
                "table": "project_resources",
                "explanation": f"Defaulting to project_resources due to error: {str(e)}",  # noqa: E501
                "hierarchy": "project-level (most detailed)",
            }
        )


@tool("Uncertainty Resolver")
def resolve_uncertainty_level(
    level: Annotated[
        str,
        "Uncertainty level from user query. Examples: '1P', '2P', '3P', 'proven', 'probable', 'possible', "  # noqa: E501
        "'1C', '2C', '3C', '1R', '2R', '3R', '1U', '2U', '3U', 'terbukti' (proven), 'mungkin' (probable), "  # noqa: E501
        "'harapan' (possible). Case-insensitive.",
    ],
    volume_type: Annotated[
        str,
        "Type of volume being queried: 'reserves' or 'cadangan' for reserves, "
        "'resources' or 'sumber_daya' for resources, 'grr' for GRR, "
        "'contingent' for Contingent Resources, 'prospective' for Prospective Resources.",  # noqa: E501
    ] = "reserves",
) -> str:
    """Resolve uncertainty level to database filter values and SQL conditions.

    CRITICAL for 'probable' and 'possible' which are
    CALCULATED values (not in database):
    - 'probable' = 2P - 1P (Middle - Low) - REQUIRES CASE statements
    - 'possible' = 3P - 2P (High - Middle) - REQUIRES CASE statements

    These calculated values ONLY apply to RESERVES (not resources!).

    WHEN TO USE:
    - Call this when user mentions uncertainty levels (1P/2P/3P,
    proven/probable/possible)
    - Use the returned SQL fragment in WHERE clauses or CASE statements
    - Check 'warnings' field for validation errors

    Returns:
    JSON string with:
    - db_value: Filter value for uncert_level column (or None for calculated)
    - type: 'direct' or 'calculated'
    - calculation: Formula for calculated values (e.g., '2P - 1P')
    - sql_template: SQL fragment for calculated values
    - warnings: List of validation warnings
    - filter_column: Column to filter (always 'uncert_level')

    Examples:
    - resolve_uncertainty_level('2P', 'reserves') → direct value '2. Middle Value'
    - resolve_uncertainty_level('probable', 'reserves') → calculated,
    returns CASE template
    - resolve_uncertainty_level('probable', 'resources') → ERROR, reserves only
    """
    import json

    from esdc.chat.domain_knowledge import get_uncertainty_filter, get_uncertainty_spec

    try:
        spec = get_uncertainty_spec(level, volume_type=volume_type)

        if spec is None:
            valid_levels = "1P, 2P, 3P, proven, probable, possible, 1C, 2C, 3C, 1R, 2R, 3R, 1U, 2U, 3U"  # noqa: E501
            return json.dumps(
                {
                    "error": f"Unknown uncertainty level: '{level}'",
                    "valid_levels": valid_levels,
                    "suggestion": f"Try one of: {valid_levels}",
                }
            )

        result = {
            "level": level.lower(),
            "volume_type": volume_type,
            "type": spec.type,
            "db_value": spec.db_value,
            "calculation": spec.calculation,
            "is_cumulative": spec.is_cumulative,
            "reserves_only": spec.reserves_only,
            "description": spec.description,
            "warnings": [],
        }

        if spec.type == "calculated" and spec.sql_template:
            result["sql_template"] = spec.sql_template
            result["usage"] = (
                "Use this SQL template in your SELECT clause. "
                "Replace {column} with your column name (e.g., res_oc, res_an)."
            )

        filter_value = get_uncertainty_filter(level)
        result["filter_column"] = "uncert_level"
        result["filter_value"] = filter_value

        if spec.reserves_only and volume_type.lower() not in [
            "reserves",
            "cadangan",
            "reserve",
        ]:
            result["warnings"].append(
                f"'{level}' only applies to reserves. For {volume_type}, use 1C/2C/3C (contingent) or 1U/2U/3U (prospective)."  # noqa: E501
            )

        return json.dumps(result, indent=2)

    except ValueError as e:
        return json.dumps({"error": str(e), "level": level, "volume_type": volume_type})
    except Exception as e:
        return json.dumps(
            {
                "error": f"Unexpected error: {str(e)}",
                "level": level,
                "volume_type": volume_type,
            }
        )


@tool("Timeseries Column Guide")
def get_timeseries_columns(
    data_type: Annotated[
        str,
        "Type of timeseries data needed: 'forecast' (future production volumes), "
        "'historical' (cumulative production), or 'rate' (production rates per year). "
        "Default is 'forecast'.",
    ] = "forecast",
    forecast_type: Annotated[
        str,
        "Type of forecast when data_type='forecast': 'tpf' (Total Potential Forecast), "
        "'slf' (Sales Forecast), 'spf' (Sales Potential Forecast), 'crf' (Contingent Resources Forecast), "  # noqa: E501
        "'prf' (Prospective Resources Forecast), 'ciof' (Consumed in Operation Forecast), "  # noqa: E501
        "or 'lossf' (Loss Production Forecast). Default is 'tpf'.",
    ] = "tpf",
    substance: Annotated[
        str,
        "Substance suffix: 'oil' (oil only), 'con' (condensate only), 'ga' (associated gas), "  # noqa: E501
        "'gn' (non-associated gas), 'oc' (oil + condensate combined), or 'an' (total gas). "  # noqa: E501
        "Default is 'oc'.",
    ] = "oc",
) -> str:
    """Get the correct column names for timeseries queries.

    CRITICAL: This tool prevents common errors where the model confuses rate_* columns
    (historical production RATES) with tpf_* columns (forecast VOLUMES).

    WHEN TO USE:
    - ALWAYS call this BEFORE writing SQL for timeseries/forecast queries
    - When user asks about "forecast", "perkiraan", "proyeksi", "peak production"
    - When querying project_timeseries, field_timeseries, wa_timeseries,
    or nkri_timeseries

    COLUMN CATEGORIES:
    1. Forecast VOLUMES (USE FOR FORECASTS): tpf_*, slf_*, spf_*, crf_*, prf_*
       - Units: MSTB (oil), BSCF (gas) - these are VOLUMES, not rates
       - Example: tpf_oc = forecast oil+condensate volume in MSTB

    2. Production RATES: rate_*
       - Units: MSTB/Y (oil), BSCF/Y (gas) - RATES per year, NOT volumes
       - Example: rate_oc = production rate in MSTB per year
       - NEVER use for forecast queries!

    ⚠️ CUMULATIVE PRODUCTION (cprd_grs_*, cprd_sls_*) are NOT available via this tool.
    Use get_resources_columns(volume_type="cumulative_production") instead.
    Cumulative production must ALWAYS be queried from *_resources, NEVER *_timeseries.

    UNIT DIFFERENCE:
    - tpf_oc = 1000 MSTB means 1 million barrels total volume
    - rate_oc = 1000 MSTB/Y means 1000 barrels per year production rate
    These are completely different measurements!

    Returns:
    JSON string with:
    - column: The column name to use (e.g., "tpf_oc")
    - description: Human-readable description
    - unit: Unit abbreviation (MSTB, BSCF, MSTB/Y, BSCF/Y)
    - unit_description: Detailed unit explanation
    - category: Column category (forecast, historical, rate)
    - tables: Applicable tables
    - warning: Important warning about column usage
    - incorrect_alternatives: Columns NOT to use (commonly confused)
    - examples: Example SQL queries

    Examples:
    - get_timeseries_columns("forecast", "tpf", "oc") → tpf_oc for forecast volumes
    - get_timeseries_columns("forecast", "slf", "an") → slf_an for sales forecast gas
    - get_timeseries_columns("rate", substance="oc") → rate_oc for production rate
    - get_timeseries_columns("rate", substance="oc") → rate_oc for production rate

    IMPORTANT: For forecast queries, the model often incorrectly selects rate_* columns.
    ALWAYS use this tool to validate your column selection before writing SQL.
    """
    import json

    from esdc.chat.domain_knowledge import (
        get_timeseries_columns as _get_timeseries_columns,
    )

    try:
        result = _get_timeseries_columns(
            data_type=data_type,
            forecast_type=forecast_type,
            substance=substance,
        )

        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps(
            {
                "error": f"Error getting timeseries columns: {str(e)}",
                "data_type": data_type,
                "forecast_type": forecast_type,
                "substance": substance,
            }
        )


@tool("Resources Column Guide")
def get_resources_columns(
    volume_type: Annotated[
        str,
        "Type of volume: 'reserves' (commercial reserves only), 'resources' (GRR/Contingent/Prospective), "  # noqa: E501
        "or 'risked' (prospective resources with geological chance factor applied). Default is 'reserves'.",  # noqa: E501
    ] = "reserves",
    substance: Annotated[
        str,
        "Substance suffix: 'oil' (oil only), 'con' (condensate only), 'ga' (associated gas), "  # noqa: E501
        "'gn' (non-associated gas), 'oc' (oil + condensate combined), or 'an' (total gas). "  # noqa: E501
        "Default is 'oc'.",
    ] = "oc",
) -> str:
    """Get the correct column names for static resource queries.

    CRITICAL: This tool prevents confusion between
    res_* (reserves) and rec_* (resources) columns.
    The model often confuses these two similar prefixes.

    WHEN TO USE:
    - ALWAYS call this BEFORE writing SQL for resource/reserves queries
    - When user asks about "cadangan" (reserves), "sumber daya" (resources), or "GRR"
    - When querying project_resources, field_resources, wa_resources, or nkri_resources

    COLUMN CATEGORIES:
    1. Reserves (res_*): Commercial reserves only - use for "cadangan" queries
       - Columns: res_oil, res_con, res_ga, res_gn, res_oc, res_an
       - Only projects with project_class = '1. Reserves & GRR'

    2. Resources (rec_*): All recoverable resources - use for "sumber daya" queries
       - Columns: rec_oil, rec_con, rec_ga, rec_gn, rec_oc, rec_an, rec_mboe
       - Includes Reserves + GRR + Contingent + Prospective

    3. Risked Resources (rec_*_risked): Universal shortcut for all resource classes
       - Columns: rec_oil_risked, rec_con_risked, etc.
       - GRR/Contingent: GCF=1, identical to rec_*
       - Prospective: GCF<1, differs from rec_*
       - Use for "all resources" without project_class filter

    PREFIX CONFUSION:
    - res_* = Reserves (commercial only, "cadangan")
    - rec_* = Resources (all recoverable, "sumber daya")
    - These are completely different! res_oc ≠ rec_oc

    Returns:
    JSON string with:
    - column: The column name to use (e.g., "res_oc" or "rec_oc")
    - description: Human-readable description
    - unit: Unit (MSTB or BSCF)
    - category: Column category (reserves, resources, resources_risked)
    - tables: Applicable tables
    - warning: Important warning about res/rec confusion
    - incorrect_alternatives: Columns NOT to use
    - examples: Example SQL queries

    Examples:
    - get_resources_columns("reserves", "oc") → res_oc for reserves
    - get_resources_columns("resources", "an") → rec_an for resources
    - get_resources_columns("risked", "oil") → rec_oil_risked for risked prospective

    IMPORTANT: Always call this tool to validate column selection.
    The difference between res_* and rec_* is critical - they are NOT interchangeable.
    """
    import json

    from esdc.chat.domain_knowledge import (
        get_resources_columns as _get_resources_columns,
    )

    try:
        result = _get_resources_columns(
            volume_type=volume_type,
            substance=substance,
        )

        return json.dumps(result, indent=2)

    except Exception as e:
        return json.dumps(
            {
                "error": f"Error getting resources columns: {str(e)}",
                "volume_type": volume_type,
                "substance": substance,
            }
        )


@tool("Problem Cluster Search")
def search_problem_cluster(
    query: Annotated[
        str,
        "Search term for problem cluster. Can be partial name (e.g., 'subsurface', 'uneconomic'), "  # noqa: E501
        "cluster code (e.g., '1.1.1', '2.2'), or keyword from the problem description.",
    ],
) -> str:
    """Search for problem cluster definitions when user asks about project issues.

    CRITICAL: Use this tool when user asks about:
    - Problem cluster definitions (e.g., "apa arti subsurface uncertainty?")
    - What specific problem terms mean (e.g., "what is uneconomic?")
    - Questions about project problems or obstacles
    - Any cluster code references (e.g., "1.1.1", "2.2", "3.1.2")

    This tool searches the official problem cluster taxonomy with 20 categories
    covering Technical, Economics, Legal, and Social/Environment issues.

    Returns:
    JSON string with:
    - clusters: List of matching problem clusters (max 3)
    - explanation: Full formatted explanation of the top result
    - code: Problem cluster code (e.g., "1.1.1")
    - name: Problem cluster name
    - category: Hierarchical category (e.g., "Technical > Subsurface")
    - definition: Full Indonesian definition
    - examples: List of example scenarios

    Examples:
    - search_problem_cluster("subsurface") → Subsurface Uncertainty (1.1.1)
    - search_problem_cluster("uneconomic") → Uneconomic (2.2)
    - search_problem_cluster("1.1.1") → Exact code match for Subsurface Uncertainty
    - search_problem_cluster("AMDAL") → AMDAL (3.1.2)
    """
    import json

    from esdc.chat.domain_knowledge import (
        get_cluster_explanation,
        search_problem_clusters,
    )

    try:
        results = search_problem_clusters(query, limit=3)

        if not results:
            return json.dumps(
                {
                    "error": f"No problem cluster found matching '{query}'",
                    "suggestion": "Try searching for keywords like: subsurface, data, uneconomic, AMDAL, permit, etc.",  # noqa: E501
                    "available_categories": [
                        "Technical > Subsurface (1.1.x)",
                        "Technical > Non Subsurface (1.2.x)",
                        "Economics (2.x)",
                        "Legal > Law and Regulations (3.1.x)",
                        "Legal > T&C Contracts (3.2.x)",
                        "Social and Environment (4.x)",
                    ],
                }
            )

        # Get detailed explanation for top result
        top_result = results[0]
        explanation = get_cluster_explanation(top_result["code"])

        return json.dumps(
            {
                "clusters": [
                    {
                        "code": r["code"],
                        "name": r["name"],
                        "category": r["category"],
                        "match_score": r.get("match_score", 0),
                    }
                    for r in results
                ],
                "top_result": {
                    "code": top_result["code"],
                    "name": top_result["name"],
                    "category": top_result["category"],
                },
                "explanation": explanation,
            },
            indent=2,
            ensure_ascii=False,  # Preserve Indonesian characters
        )

    except Exception as e:
        return json.dumps(
            {
                "error": f"Error searching problem clusters: {str(e)}",
                "query": query,
            }
        )


@database_tool("Entity Resolver")
def entity_resolver(
    query: Annotated[
        str,
        "Natural language query to resolve entities and match patterns "
        "against the knowledge graph. Examples: 'cadangan Duri 2024', "
        "'profil produksi Abadi', 'top 5 lapangan di WK Rokan'.",
    ],
    return_multiple: Annotated[
        bool,
        "If True, return all matching entities instead of single best match. "
        "Defaults to True so ambiguous or partial entity names surface all "
        "matches. Set False only when a single best match is required.",
    ] = True,
) -> str:
    """Resolve entities and match query patterns from the ESDC knowledge graph.

    This tool resolves entity names (fields, working areas, operators, years)
    and matches query patterns from natural language. It returns structured
    context that enables single-shot SQL generation, reducing multi-round
    tool calling to 1-2 calls.

    WHEN TO USE:
    - Call this BEFORE writing SQL queries to resolve entity names
    - When user mentions specific field names, working areas, operators, or years
    - When user asks about reserves (cadangan), production (produksi), etc.
    - When you need to determine the correct table/view and WHERE conditions

    FALLBACK: If this tool returns status='failed' or status='ambiguous',
    fall back to multi-round tool calling (get_schema,
    get_recommended_table, resolve_uncertainty_level, etc.)

    Returns:
    JSON string with:
    - status: "success", "ambiguous", or "failed"
    - entities: List of resolved entities with type, id, name, confidence
    - pattern: Best matching query pattern from graph schema
    - suggested_table: Recommended table/view for the query
    - where_conditions: Suggested WHERE clauses
    - required_columns: Columns likely needed
    - confidence: Overall confidence score (0.0-1.0)

    Examples:
    - entity_resolver("cadangan Duri 2024")
      → Entity: Field=Duri, Year=2024, Pattern: cadangan, Table: field_resources
    - entity_resolver("profil produksi Abadi")
      → Entity: Field=Abadi, Pattern: profil_produksi, Table: field_timeseries
    - entity_resolver("isu water cut di lapangan Duri")
      → Entity: Field=Duri, Pattern: issues_remarks, Table: field_resources
    """
    import json

    from esdc.chat.domain_knowledge.entity_resolver_lib import EntityResolver

    cache = _get_tool_cache()
    cache_key = _tool_cache_key(
        "entity_resolver", query=query, return_multiple=return_multiple
    )
    cached = _lookup(cache, cache_key)
    if cached is not None:
        return cached

    try:
        conn = get_db_connection()
        try:
            resolver = EntityResolver(db=conn)
            result = resolver.resolve(query=query, return_multiple=return_multiple)
            result["query"] = query

            result_str = json.dumps(result, indent=2, ensure_ascii=False)
            if result.get("status") in ("success", "ambiguous"):
                _save_tool_result(cache, cache_key, result_str)
                logger.debug(
                    "[CACHE] stored | tool=entity_resolver key=%s", cache_key[:16]
                )
            return result_str
        finally:
            conn.close()

    except FileNotFoundError as e:
        return json.dumps(
            {
                "status": "failed",
                "fallback": "multi_round",
                "message": str(e),
                "query": query,
            }
        )
    except Exception as e:
        logger.error("[KG] traversal_error | error=%s", type(e).__name__)
        return json.dumps(
            {
                "status": "failed",
                "fallback": "multi_round",
                "message": f"Entity resolver error: {str(e)}",
                "query": query,
            }
        )


def _spatial_limit(params: dict[str, Any], default: int) -> int:
    """Apply the same limit to legacy requests with a nested target."""
    value = int(params.get("limit", default))
    if not 1 <= value <= _MAX_SEARCH_RESULTS:
        raise ValueError(f"limit must be between 1 and {_MAX_SEARCH_RESULTS}")
    return value


@database_tool("Spatial Resolver")
def resolve_spatial(
    query_type: Annotated[
        str,
        "Type of spatial query: 'proximity' (fields near a field), "
        "'working_area' (fields in a working area), 'distance' (between two fields), "
        "'coordinates' (get field coordinates), 'nearest_from_coords' (find nearest from lat/long), "  # noqa: E501
        "'field_clusters' (cluster fields by proximity), 'adjacent_wk' (find adjacent working areas), "  # noqa: E501
        "or 'average_distance' (average distance between multiple fields).",
    ],
    target: Annotated[
        str | dict,
        "For proximity: field name. For working_area: working area name. "
        "For distance: comma-separated 'field1, field2'. For coordinates: field name. "
        "For nearest_from_coords: dict with 'lat', 'long', 'entity_type' ('field' or 'working_area'). "  # noqa: E501
        "For field_clusters: dict with 'max_distance_km', 'min_cluster_size'. "
        "For adjacent_wk: dict with 'wk_name', 'max_distance_km'. "
        "For average_distance: dict with 'field_names' as list.",
    ],
    radius_km: Annotated[
        float,
        "For proximity queries: search radius in kilometers (default: 20).",
    ] = 20.0,
    limit: Annotated[
        _SearchLimit,
        "Maximum number of results to return (default: 10).",
    ] = 10,
    wk_name: Annotated[
        str | None,
        "Optional working area name to scope results. "
        "When provided, field lookups filter to the specified working area. "
        "Use when the query mentions a working area context like "
        "'lapangan X di WK Y' or 'field X in working area Y'.",
    ] = None,
) -> str:
    """Execute spatial queries using DuckDB's native spatial capabilities.

    Use this tool for:
    - Finding fields within a radius of another field
    - Getting fields in a working area
    - Calculating distance between fields
    - Getting field coordinates
    - Finding nearest entities from arbitrary coordinates
    - Clustering fields by proximity
    - Finding adjacent working areas
    - Calculating average distance between multiple fields

    Returns:
    JSON string with query results.

    Examples:
    - resolve_spatial("proximity", "Duri", 20) -> Fields within 20km of Duri
    - resolve_spatial("working_area", "Rokan") -> All fields in Rokan working area
    - resolve_spatial("distance", "Duri, Bekapai") -> Distance between Duri and Bekapai
    - resolve_spatial("coordinates", "Duri") -> Lat/long of Duri field
    - resolve_spatial("nearest_from_coords", '{"lat": 1.5, "long": 101.3,
    "entity_type": "field", "radius_km": 20}')
    - resolve_spatial("field_clusters", '{"max_distance_km": 20,
    "min_cluster_size": 2}')
    - resolve_spatial("adjacent_wk", '{"wk_name": "Rokan", "max_distance_km": 20}')
    - resolve_spatial("average_distance", '{"field_names": ["Duri", "Rokan",
    "Belanak"]}')
    """
    import json

    from esdc.search.spatial_resolver import SpatialResolver

    logger.debug("[SPATIAL_START] query_type=%s", query_type)

    cache = _get_tool_cache()
    cache_key = _tool_cache_key(
        "resolve_spatial",
        query_type=query_type,
        target=target,
        radius_km=radius_km,
        limit=limit,
        wk_name=wk_name,
    )
    cached = _lookup(cache, cache_key)
    if cached is not None:
        return cached

    resolver = SpatialResolver(db_path=Config.get_chat_db_path())

    target_str: str = ""
    target_dict: dict[str, Any] = {}
    if isinstance(target, dict):
        target_dict = target
    else:
        target_str = str(target)

    try:
        if query_type == "proximity":
            result = resolver.find_fields_near_field(
                field_name=target_str,
                radius_km=radius_km,
                limit=limit,
                wk_name=wk_name,
            )
        elif query_type == "working_area":
            result = resolver.find_fields_in_working_area(
                wk_name=target_str, limit=limit
            )
        elif query_type == "distance":
            parts = [p.strip() for p in target_str.split(",")]
            if len(parts) != 2:
                logger.debug("[SPATIAL_ERR] error=invalid_format")
                return json.dumps(
                    {
                        "status": "error",
                        "message": "Distance query requires 'field1, field2' format",
                    }
                )
            result = resolver.calculate_distance(
                from_field=parts[0],
                to_field=parts[1],
                wk_name=wk_name,
            )
        elif query_type == "coordinates":
            result = resolver.get_field_coordinates(
                field_name=target_str,
                wk_name=wk_name,
            )
        elif query_type == "nearest_from_coords":
            try:
                params = target_dict or json.loads(target_str)
                result = resolver.find_nearest_from_coordinates(
                    lat=float(params.get("lat", 0.0)),
                    long=float(params.get("long", 0.0)),
                    entity_type=params.get("entity_type", "field"),
                    radius_km=float(params.get("radius_km", radius_km)),
                    limit=_spatial_limit(params, limit),
                )
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.debug("[SPATIAL_ERR] error=invalid_params")
                return json.dumps(
                    {
                        "status": "error",
                        "message": f"Invalid format for nearest_from_coords: {e}. Expected dict with lat, long, entity_type",  # noqa: E501
                    }
                )
        elif query_type == "field_clusters":
            try:
                params = target_dict or json.loads(target_str)
                result = resolver.find_field_clusters(
                    max_distance_km=float(params.get("max_distance_km", radius_km)),
                    min_cluster_size=int(params.get("min_cluster_size", 2)),
                )
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.debug("[SPATIAL_ERR] error=invalid_params")
                return json.dumps(
                    {
                        "status": "error",
                        "message": f"Invalid format for field_clusters: {e}. Expected dict with max_distance_km, min_cluster_size",  # noqa: E501
                    }
                )
        elif query_type == "adjacent_wk":
            try:
                params = target_dict or json.loads(target_str)
                result = resolver.find_adjacent_working_areas(
                    wk_name=params.get("wk_name", ""),
                    max_distance_km=float(params.get("max_distance_km", radius_km)),
                    limit=_spatial_limit(params, limit),
                )
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.debug("[SPATIAL_ERR] error=invalid_params")
                return json.dumps(
                    {
                        "status": "error",
                        "message": f"Invalid format for adjacent_wk: {e}. Expected dict with wk_name, max_distance_km",  # noqa: E501
                    }
                )
        elif query_type == "average_distance":
            try:
                params = target_dict or json.loads(target_str)
                field_names = params.get("field_names", [])
                if not isinstance(field_names, list) or len(field_names) < 2:
                    logger.debug("[SPATIAL_ERR] error=insufficient_fields")
                    return json.dumps(
                        {
                            "status": "error",
                            "message": "average_distance requires at least 2 field names in 'field_names' list",  # noqa: E501
                        }
                    )
                result = resolver.calculate_average_distance(field_names=field_names)
            except (json.JSONDecodeError, ValueError, TypeError) as e:
                logger.debug("[SPATIAL_ERR] error=invalid_params")
                return json.dumps(
                    {
                        "status": "error",
                        "message": f"Invalid format for average_distance: {e}. Expected dict with field_names list",  # noqa: E501
                    }
                )
        else:
            logger.debug("[SPATIAL_ERR] error=unknown_query_type")
            return json.dumps(
                {
                    "status": "error",
                    "message": f"Unknown query_type: {query_type}. "
                    "Use: proximity, working_area, distance, coordinates, nearest_from_coords, field_clusters, adjacent_wk, or average_distance",  # noqa: E501
                }
            )

        result_count = (
            len(result.get("nearby_fields", [])) if isinstance(result, dict) else 0
        )
        logger.debug(
            "[SPATIAL_OK] query_type=%s | results=%d", query_type, result_count
        )
        result_str = json.dumps(result, indent=2, ensure_ascii=False)
        if isinstance(result, dict) and result.get("status") in (
            "success",
            "no_results",
        ):
            _save_tool_result(cache, cache_key, result_str)
            logger.debug("[CACHE] stored | tool=resolve_spatial key=%s", cache_key[:16])
        return result_str

    except Exception as e:
        logger.error(
            "[SPATIAL_ERR] query_failed | type=%s error=%s",
            query_type,
            type(e).__name__,
        )
        return json.dumps(
            {
                "status": "error",
                "message": str(e),
                "query_type": query_type,
                "target": target,
            }
        )
    finally:
        resolver.close()


# Actionable ingestion path appended to corpus readiness failures so the
# agent can tell the user how to make the corpus servable.
_CORPUS_INGEST_HINT = (
    "Run: esdc corpus extract <folder>, review the sidecars, "
    "then esdc corpus commit <folder>"
)


_search_locks: WeakValueDictionary[str, Any] = WeakValueDictionary()


def _cached_search(key: str, search: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run at most one lookup per source and key while a cache fill is in flight."""
    cache = _get_tool_cache()
    with _cache_lock:
        lock = _search_locks.setdefault(key, threading.Lock())
    while not lock.acquire(timeout=0.05):
        check_cancelled()
    try:
        check_cancelled()
        cached = _lookup(cache, key)
        if cached is not None:
            return json.loads(cached)
        result = search()
        if (
            result.get("status") in ("success", "no_results")
            and not result.get("truncated")
            and result.get("complete", True)
            and not result.get("warnings")
        ):
            _save_tool_result(
                cache, key, json.dumps(result, ensure_ascii=False, default=str)
            )
        return result
    finally:
        lock.release()


def _search_remarks(query: str, limit: int, filters: dict[str, Any]) -> dict[str, Any]:
    resolver = _get_semantic_resolver()
    try:
        return resolver.hybrid_search(query=query, limit=limit, filters=filters or None)
    finally:
        resolver.close()


def _chat_corpus(*, embedder: Any = None):
    from esdc.corpus.store import CorpusStore

    return CorpusStore(
        db_path=Config.get_chat_db_path(),
        embedder=embedder,
        read_only=True,
    )


def _document_cache_key(operation: str, **options: Any) -> str:
    from esdc.chat.evidence import access_scope
    from esdc.corpus.document_index import PARSER_VERSION
    from esdc.pod_registry.store import get_esdc_sqlite_path

    return _tool_cache_key(
        operation,
        corpus_revision=data_revision(get_esdc_sqlite_path()),
        parser_version=PARSER_VERSION,
        scope=access_scope.get(),
        navigation=Config.get_iris_config()["document_navigation"],
        **options,
    )


def _search_documents_result(
    query: str, limit: int, filters: dict[str, Any]
) -> dict[str, Any]:
    """Share definitive document hits across both search tools."""

    def search() -> dict[str, Any]:
        # A missing corpus must report not_available even without embeddings.
        readiness = _chat_corpus()
        try:
            # Only letter identifiers containing a slash can bypass the
            # normal readiness check on a metadata-only mirror.
            if "/" in query:
                exact = readiness.search_letter_number(query, limit, filters or None)
                if exact is not None:
                    return exact
            readiness.validate_readiness("search")
        finally:
            readiness.close()
        store = _chat_corpus(embedder=_get_corpus_embedder())
        try:
            return store.search(query=query, limit=limit, filters=filters or None)
        finally:
            store.close()

    key = _document_cache_key("search_documents", query=query, limit=limit, **filters)
    return _cached_search(key, search)


@database_tool("Semantic Search", timeout=120)
def semantic_search(
    query: Annotated[
        str,
        "Bilingual Indonesian/English concept query (5+ words) describing issues, "
        "problems, or characteristics in project_remarks or groovy_report. The "
        "database contains bilingual narrative (Indonesian + English technical terms). "
        "Examples: 'proyek dengan masalah reservoir heterogen', "
        "'kendala teknis water injection'. "
        "DO NOT use for keyword matching on project_name (EOR, waterflood, water cut) "
        "or single words. For those, use execute_sql with ILIKE on project_name.",
    ],
    limit: Annotated[
        _SearchLimit,
        "Maximum number of results (default: 10).",
    ] = 10,
    report_year: Annotated[
        int | None,
        "Filter by report year (e.g., 2024). Optional.",
    ] = None,
    field_name: Annotated[
        str | None,
        "Filter by field name (ILIKE pattern, e.g., '%Duri%'). Optional.",
    ] = None,
    pod_name: Annotated[
        str | None,
        "Filter by POD name (ILIKE pattern, e.g., '%POD%'). Optional.",
    ] = None,
    wk_name: Annotated[
        str | None,
        "Filter by working area name (ILIKE pattern, e.g., '%Rokan%'). Optional.",
    ] = None,
    province: Annotated[
        str | None,
        "Filter by province (ILIKE pattern, e.g., '%Riau%'). Optional.",
    ] = None,
    basin128: Annotated[
        str | None,
        "Filter by basin (ILIKE pattern, e.g., '%Sumatera%'). Optional.",
    ] = None,
    project_class: Annotated[
        str | None,
        "Filter by project class (ILIKE pattern, e.g., '%Contigent%'). Optional.",
    ] = None,
    project_stage: Annotated[
        str | None,
        "Filter by project stage (ILIKE pattern, e.g., '%Exploration%'). Optional.",
    ] = None,
    project_level: Annotated[
        str | None,
        "Filter by project level (ILIKE pattern, e.g., '%E0%'). Optional.",
    ] = None,
    operator_name: Annotated[
        str | None,
        "Filter by operator name (ILIKE pattern, e.g., '%Pertamina%'). Optional.",
    ] = None,
    operator_group: Annotated[
        str | None,
        "Filter by operator group (ILIKE pattern, e.g., '%Pertamina Hulu%'). Optional.",
    ] = None,
    wk_subgroup: Annotated[
        str | None,
        "Filter by working area subgroup (ILIKE pattern, e.g., '%Upstream%'). Optional.",  # noqa: E501
    ] = None,
    wk_regionisasi_ngi: Annotated[
        str | None,
        "Filter by NGI region (ILIKE pattern, e.g., '%Sumatera%'). Optional.",
    ] = None,
    wk_area_perwakilan_skkmigas: Annotated[
        str | None,
        "Filter by SKK Migas region (ILIKE pattern, e.g., '%Duri%'). Optional.",
    ] = None,
) -> str:
    """Search project narrative and official documents by semantic similarity.

    Every call fans out to two sources and returns both:
    - project_remarks and groovy_report (via hybrid semantic + FTS search)
    - the ingested document corpus (surat, MoM, berita acara)

    Use this tool when:
    - User asks about concepts, meanings, or topics (not exact keywords)
    - User queries like: "proyek dengan masalah X", "lapangan yang sulit"
    - FTS returns no results or insufficient results
    - User wants to filter by year, field, working area, etc.

    Returns:
    JSON string with two top-level sections:
    - remarks: {status, results, count, message} — same shape as before,
      status is "success", "no_results", "not_available", "fallback_to_fts",
      or "error"
    - documents: {status, results, count, message} — hits from the document
      corpus, or status="not_available"/"error" if no corpus is ingested or
      the corpus lookup failed. A corpus failure never affects the remarks
      section. If documents is "not_available", do not mention documents in
      the answer unless the user specifically asked about them.

    Examples:
    - semantic_search("proyek dengan reservoir kompleks") ->
    Find projects with complex reservoir
    - semantic_search("masalah produksi", 5) -> Top 5 production issues
    - semantic_search("tidak ekonomis", report_year=2024) -> Economic issues in 2024
    - semantic_search("kendala teknis", field_name="%Duri%") ->
    Technical issues in Duri field
    """
    import json

    # Build filters dict from optional parameters
    filters: dict[str, Any] = {}
    if report_year is not None:
        filters["report_year"] = report_year
    if field_name is not None:
        filters["field_name"] = field_name
    if pod_name is not None:
        filters["pod_name"] = pod_name
    if wk_name is not None:
        filters["wk_name"] = wk_name
    if province is not None:
        filters["province"] = province
    if basin128 is not None:
        filters["basin128"] = basin128
    if project_class is not None:
        filters["project_class"] = project_class
    if project_stage is not None:
        filters["project_stage"] = project_stage
    if project_level is not None:
        filters["project_level"] = project_level
    if operator_name is not None:
        filters["operator_name"] = operator_name
    if operator_group is not None:
        filters["operator_group"] = operator_group
    if wk_subgroup is not None:
        filters["wk_subgroup"] = wk_subgroup
    if wk_regionisasi_ngi is not None:
        filters["wk_regionisasi_ngi"] = wk_regionisasi_ngi
    if wk_area_perwakilan_skkmigas is not None:
        filters["wk_area_perwakilan_skkmigas"] = wk_area_perwakilan_skkmigas

    try:
        key = _tool_cache_key("search_remarks", query=query, limit=limit, **filters)
        remarks_result = _cached_search(
            key, lambda: _search_remarks(query, limit, filters)
        )
        # An empty keyword fallback is not a definitive semantic miss.
        if remarks_result.get("status") == "not_available":
            check_cancelled()
            remarks_result = _search_remarks_via_fts(
                query, limit, "project_resources", filters=filters
            )
    except Exception as e:
        logger.error("[Semantic] search failed | error=%s", type(e).__name__)
        remarks_result = {
            "status": "error",
            "message": str(e),
            "query": query,
        }

    check_cancelled()
    from esdc.corpus.store import CorpusNotReadyError

    try:
        documents_result = _search_documents_result(
            query, 5, _map_remarks_filters_to_corpus(filters)
        )
    except CorpusNotReadyError as e:
        logger.info("[SemanticSearch] corpus not ready: %s", e)
        documents_result = {
            "status": "not_available",
            "message": f"{e} {_CORPUS_INGEST_HINT}",
        }
    except Exception as e:
        logger.warning("[SemanticSearch] corpus fan-out failed: %s", type(e).__name__)
        documents_result = {"status": "error", "message": str(e)}

    return json.dumps(
        {"remarks": remarks_result, "documents": documents_result},
        indent=2,
        ensure_ascii=False,
        default=str,
    )


def _search_remarks_via_fts(
    query: str,
    limit: int = 10,
    table_name: str | None = None,
    filters: dict[str, Any] | None = None,
) -> dict:
    """Fallback FTS search on project remarks and GROOVY narrative.

    Searches the project narrative FTS index using match_bm25.
    """
    target_table = table_name or "project_resources"
    db_file = Config.get_chat_db_path()

    if not db_file.exists():
        return {
            "status": "error",
            "message": "Database file not found. Run 'esdc fetch --save' first.",
            "results": [],
            "count": 0,
        }

    try:
        if target_table not in ("project_resources", "project_timeseries"):
            raise ValueError("Unknown remarks table")
        # fts_main_* is a schema containing match_bm25, not a table to join.
        # Preserve the same scoping conditions as the semantic branch.
        conditions = ["relevance_score IS NOT NULL"]
        params: list[Any] = [query]
        for column, value in (filters or {}).items():
            if not _validate_table_name(column):
                raise ValueError("Invalid filter column")
            if column == "report_year":
                conditions.append("pr.report_year = ?")
                params.append(value)
            else:
                conditions.append(f'pr."{column}" ILIKE ?')
                params.append(f"%{value}%")
        from esdc.dbmanager import get_duckdb_connection

        conn = get_duckdb_connection(db_file, read_only=True)
        try:
            # Timeseries and older resource tables only carry project remarks.
            groovy = (
                "SUBSTRING(pr.groovy_report, 1, 201)"
                if "groovy_report" in conn.table(target_table).columns
                else "NULL"
            )
            sql = f"""
                SELECT
                    pr.uuid,
                    pr.field_name,
                    pr.project_name,
                    SUBSTRING(pr.project_remarks, 1, 201),
                    {groovy},
                    fts_main_{target_table}.match_bm25(pr.uuid, ?) as relevance_score
                FROM {target_table} pr
                WHERE {" AND ".join(conditions)}
                ORDER BY relevance_score DESC
                LIMIT ?
            """
            rows = conn.execute(sql, [*params, limit]).fetchall()
        finally:
            conn.close()

        if not rows:
            return {
                "status": "no_results",
                "message": "No matching documents found via FTS fallback.",
                "results": [],
                "count": 0,
            }

        # Convert to results format matching semantic search
        results = []
        for uuid, field_name, project_name, remarks, groovy, score in rows:
            results.append(
                {
                    "uuid": uuid,
                    "field_name": field_name,
                    "project_name": project_name,
                    "source_text": _compose_project_narrative(remarks, groovy),
                    "similarity": round(float(score), 4),
                }
            )

        return {
            "status": "fallback_to_fts",
            "message": (
                "Semantic search not available (embeddings not generated). "
                "Using keyword-based FTS search as fallback. "
                "Run 'esdc reload --embeddings-only' to enable semantic search."
            ),
            "count": len(results),
            "results": results,
        }

    except Exception as e:
        logger.error("[Semantic] FTS fallback failed | error=%s", type(e).__name__)
        return {
            "status": "not_available",
            "message": (
                "Semantic search not available and FTS fallback failed. "
                f"Error: {e}. "
                "Run 'esdc reload --embeddings-only' to enable semantic search."
            ),
            "results": [],
            "count": 0,
        }


def _compose_project_narrative(
    project_remarks: str | None,
    groovy_report: str | None,
) -> str:
    """Return a compact, labelled FTS result excerpt with source provenance."""
    sections: list[str] = []
    if project_remarks:
        sections.append(f"Project remarks:\n{project_remarks}")
    if groovy_report:
        sections.append(f"GROOVY report:\n{groovy_report}")
    source_text = "\n\n".join(sections)
    return f"{source_text[:200]}..." if len(source_text) > 200 else source_text


def _map_remarks_filters_to_corpus(filters: dict[str, Any]) -> dict[str, Any]:
    """Map semantic_search's remarks filters to CorpusStore's filter schema.

    Only wk_name, field_name, project_name, and report_year (-> year) have
    equivalents in the document corpus; the rest (pod_name, province,
    basin128, project_class/stage/level, operator_*, wk_subgroup,
    wk_regionisasi_ngi, wk_area_perwakilan_skkmigas) are remarks-only and
    are dropped.
    """
    corpus_filters: dict[str, Any] = {}
    if "wk_name" in filters:
        corpus_filters["wk_name"] = filters["wk_name"]
    if "field_name" in filters:
        corpus_filters["field_name"] = filters["field_name"]
    if "project_name" in filters:
        corpus_filters["project_name"] = filters["project_name"]
    if "report_year" in filters:
        corpus_filters["year"] = filters["report_year"]
    return corpus_filters


_DOC_TYPE_VALUES = enum_values("doc_type")
_DOC_TOPIC_VALUES = enum_values("doc_topic")
_DOC_LEVEL_VALUES = enum_values("doc_level")
_DOC_SCHEMA_CONTEXT = render_tool_context()


def _doc_filters_from_args(**kwargs: Any) -> dict[str, Any]:
    """Collect the non-None corpus filter arguments into a filters dict."""
    return {k: v for k, v in kwargs.items() if v is not None}


@database_tool("Document Search", timeout=120)
def search_documents(
    query: Annotated[
        str,
        "Bilingual Indonesian/English query about official documents "
        "(surat, minutes of meeting, berita acara). "
        "Example: 'persetujuan POD lapangan Duri 2025'.",
    ],
    limit: Annotated[_SearchLimit, "Maximum results (default 5)."] = 5,
    doc_type: Annotated[str | None, f"Filter: {', '.join(_DOC_TYPE_VALUES)}."] = None,
    doc_topic: Annotated[
        str | None, f"Filter by business topic: {', '.join(_DOC_TOPIC_VALUES)}."
    ] = None,
    year: Annotated[int | None, "Filter by document year."] = None,
    wk_name: Annotated[str | None, "Filter by working area (ILIKE pattern)."] = None,
    field_name: Annotated[str | None, "Filter by field name (ILIKE pattern)."] = None,
    project_name: Annotated[
        str | None, "Filter by project name (ILIKE pattern)."
    ] = None,
) -> str:
    """Find passages in ingested letters, approvals, MoM and berita acara.

    Supply names directly with type, topic, year or entity filters. For example,
    search "rencana kerja" with doc_topic="wpnb". Results include doc_id,
    metadata, section, chunk_text and a ranking score. Use document_reader
    for quotations and document_aggregator for exhaustive counts or lists.
    Use structured data for current reserves and production figures.
    """
    filters = _doc_filters_from_args(
        doc_type=doc_type,
        doc_topic=doc_topic,
        year=year,
        wk_name=wk_name,
        field_name=field_name,
        project_name=project_name,
    )

    from esdc.corpus.store import CorpusNotReadyError

    try:
        result = _search_documents_result(query, limit, filters)

        if result.get("status") == "not_available":
            # Keep the store's diagnostic and append the actionable steps.
            store_msg = result.get("message")
            result["message"] = (
                f"{store_msg} {_CORPUS_INGEST_HINT}"
                if store_msg
                else _CORPUS_INGEST_HINT
            )

        return json.dumps(result, indent=2, ensure_ascii=False, default=str)

    except CorpusNotReadyError as e:
        logger.warning("[DocSearch] corpus not ready | error=%s", e)
        return json.dumps(
            {
                "status": "not_available",
                "message": f"{e} {_CORPUS_INGEST_HINT}",
                "query": query,
            }
        )
    except Exception as e:
        logger.error("[DocSearch] tool failed | error=%s", type(e).__name__)
        return json.dumps(
            {
                "status": "error",
                "message": str(e),
                "query": query,
            }
        )


# search_documents is a langchain StructuredTool; the LLM-facing text used
# for tool-calling is `.description` (captured from the function docstring
# at decoration time), not `.__doc__` (which on the StructuredTool instance
# resolves to the wrapper class's own docstring). Append the schema-derived
# field guide the same way esdc/chat/openterminal.py's
# `run_command.description = ...` does.
search_documents.description = (
    search_documents.description
    + "\n\nDocument metadata schema:\n"
    + _DOC_SCHEMA_CONTEXT
)


@database_tool("Document Aggregator", timeout=120)
def aggregate_documents(
    query: Annotated[
        str | None,
        "Term or phrase to match in document BODY text. Leave empty for a "
        "pure metadata count/list by doc_type/doc_topic/year/entity.",
    ] = None,
    mode: Annotated[
        str, "'count' (exhaustive total) or 'list' (deduped documents + count)."
    ] = "count",
    match: Annotated[
        str,
        "'hybrid' (default) = exact count plus semantically-similar "
        "candidates. 'keyword' = exact only. 'semantic' = ranking only.",
    ] = "hybrid",
    group_by: Annotated[
        str | None,
        "Facet dimension: year, doc_type, doc_level, doc_topic, wk_name, "
        "field_name, project_name.",
    ] = None,
    semantic_candidates: Annotated[
        int,
        Field(ge=0, le=_MAX_SEARCH_RESULTS),
        "How many semantically-similar documents to return alongside the "
        "exact count. Does not affect count.",
    ] = 20,
    limit: Annotated[
        _SearchLimit,
        "Max documents returned in list mode. Counts are always exhaustive.",
    ] = 50,
    doc_type: Annotated[str | None, f"Filter: {', '.join(_DOC_TYPE_VALUES)}."] = None,
    doc_topic: Annotated[
        str | None, f"Filter by business topic: {', '.join(_DOC_TOPIC_VALUES)}."
    ] = None,
    doc_level: Annotated[
        str | None, f"Filter by level: {', '.join(_DOC_LEVEL_VALUES)}."
    ] = None,
    year: Annotated[int | None, "Filter by document year."] = None,
    wk_name: Annotated[str | None, "Filter by working area (ILIKE pattern)."] = None,
    field_name: Annotated[str | None, "Filter by field name (ILIKE pattern)."] = None,
    project_name: Annotated[
        str | None, "Filter by project name (ILIKE pattern)."
    ] = None,
    pod_name: Annotated[str | None, "Filter by POD name (ILIKE pattern)."] = None,
    sender: Annotated[
        str | None,
        "Filter by sending party ('dari X'), substring match. On an approval "
        "letter the SENDER is the approving authority, so 'disetujui oleh "
        "Menteri ESDM' means sender='Menteri ESDM' (also SKK Migas, BPMA).",
    ] = None,
    recipient: Annotated[
        str | None,
        "Filter by receiving party ('untuk X' / 'kepada X'), substring match. "
        "On an approval letter this is the KKKS being approved.",
    ] = None,
    subject: Annotated[
        str | None, "Filter by letter subject line, substring match."
    ] = None,
    doc_number: Annotated[
        str | None, "Filter by document/letter number, substring match."
    ] = None,
) -> str:
    """Count or list matching documents, optionally grouped by metadata.

    For "berapa dokumen" or "dokumen apa saja", report `count` for keyword
    or hybrid matches. This counts every document satisfying the filters and
    containing all query terms. Omit query for metadata-only counts. When
    truncated, state how many of that total are shown in doc_ids or documents.
    Multi-valued facets can overlap. Offshore/onshore requires is_offshore in SQL.

    In hybrid mode, never add ranked semantic_candidates to the exact total.
    provenance.semantic_extra counts only candidates returned. Semantic-only
    mode is approximate: count describes the ranking size. Similarity scores
    vary by query and cannot support a universal threshold.
    """
    filters = _doc_filters_from_args(
        doc_type=doc_type,
        doc_topic=doc_topic,
        doc_level=doc_level,
        year=year,
        wk_name=wk_name,
        field_name=field_name,
        project_name=project_name,
        pod_name=pod_name,
        sender=sender,
        recipient=recipient,
        subject=subject,
        doc_number=doc_number,
    )

    from esdc.corpus.store import CorpusNotReadyError

    try:
        options: dict[str, Any] = {
            "query": query,
            "mode": mode,
            "match": match,
            "group_by": group_by,
            "semantic_candidates": semantic_candidates,
            "limit": limit,
        }
        cache_key = _document_cache_key("aggregate_documents", **options, **filters)

        # Operation-specific readiness: metadata-only and keyword-only queries
        # must not require the embedding column that semantic/hybrid consume.
        if query is None:
            readiness_op = "aggregate_metadata"
        elif match == "semantic":
            readiness_op = "aggregate_semantic"
        elif match == "hybrid":
            readiness_op = "aggregate"
        else:
            readiness_op = "aggregate_keyword"

        def search() -> dict[str, Any]:
            store = _chat_corpus()
            try:
                store.validate_readiness(readiness_op)
                return store.aggregate(**options, filters=filters or None)
            finally:
                store.close()

        result = _cached_search(cache_key, search)

        if result.get("status") == "not_available":
            store_msg = result.get("message")
            result["message"] = (
                f"{store_msg} {_CORPUS_INGEST_HINT}"
                if store_msg
                else _CORPUS_INGEST_HINT
            )

        text = json.dumps(result, indent=2, ensure_ascii=False, default=str)
        if result.get("status") == "success" and not result.get("approximate"):
            from esdc.chat.evidence import EvidenceText

            return EvidenceText(
                text,
                sources=[
                    {
                        "resource_type": "sql_query",
                        "resource_id": "documents",
                        "table": "documents",
                        "aggregation": "count(distinct doc_id)",
                        "filters": {
                            **filters,
                            "match": result.get("match"),
                            "group_by": group_by,
                        },
                        "query_sha256": hashlib.sha256(
                            (query or "").encode()
                        ).hexdigest(),
                        "unit": "documents",
                    }
                ],
            )
        return text

    except CorpusNotReadyError as e:
        logger.warning("[DocAggregate] corpus not ready | error=%s", e)
        return json.dumps(
            {
                "status": "not_available",
                "message": f"{e} {_CORPUS_INGEST_HINT}",
                "query": query,
            }
        )
    except Exception as e:
        logger.error("[DocAggregate] tool failed | error=%s", type(e).__name__)
        return json.dumps({"status": "error", "message": str(e), "query": query})


# `similarity_threshold` was removed rather than deprecated (see the
# docstring above): a caller that still passes it must get a loud error,
# not a silent no-op. Pydantic v2's default is to ignore unrecognized
# fields, so without this the removed kwarg would be dropped quietly and
# the caller would never learn it did nothing. Forbidding extras on this
# tool's schema turns that into a ValidationError.
args_schema = aggregate_documents.args_schema
if not isinstance(args_schema, type):
    raise TypeError("aggregate_documents has no args_schema model")
args_schema.model_config["extra"] = "forbid"
args_schema.model_rebuild(force=True)


_DOC_PAGE_CHARS = 8_000
_DOC_JSON_CHARS = 10_000


def _document_page(doc: dict[str, Any], offset: int) -> str:
    """Fit escaped Markdown and metadata inside a complete JSON envelope."""
    markdown = doc.pop("markdown", None) or ""
    total = doc["total_chars"]
    for field in ("embedding_model", "raw_entities", "metadata"):
        doc.pop(field, None)

    def encode(length: int) -> str:
        end = offset + length
        doc.update(
            offset=offset,
            markdown=markdown[:length],
            truncated=offset > 0 or end < total,
            next_offset=end if end < total else None,
        )
        return json.dumps(
            {"status": "success", "document": doc},
            ensure_ascii=False,
            separators=(",", ":"),
            default=str,
        )

    output = encode(len(markdown))
    if len(output) <= _DOC_JSON_CHARS:
        return output
    if len(encode(0)) > _DOC_JSON_CHARS - 512:
        # Pathological metadata must still leave room for the citation and text.
        doc = {
            "doc_id": doc["doc_id"],
            "file_name": str(doc.get("file_name") or "")[:512],
            "total_chars": total,
            "metadata_truncated": True,
        }
    lo, hi = 0, len(markdown)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if len(encode(mid)) <= _DOC_JSON_CHARS:
            lo = mid
        else:
            hi = mid - 1
    return encode(lo)


@database_tool("Document Reader")
def read_document(
    doc_id: Annotated[str, "doc_id returned by search_documents."],
    max_chars: Annotated[
        int, "Maximum Markdown characters per page (1–8000)."
    ] = _DOC_PAGE_CHARS,
    offset: Annotated[int, "Zero-based character position; use next_offset."] = 0,
) -> str:
    """Fetch Markdown and metadata of an ingested document as paginated JSON.

    Use this tool when:
    - search_documents returned a hit and the user needs the full document
      text (quotes, summaries, detailed answers)
    - User asks to read a specific ingested document by its doc_id

    Returns:
    JSON string with:
    - status: "success", "not_found", or "error"
    - document: Full metadata row (file_name, doc_type, doc_date, subject,
      sender, recipient, wk_name, field_name, project_name, ...) with
      markdown truncated to max_chars
    - document.truncated, total_chars, offset and next_offset. Continue with
      offset=next_offset until next_offset is null.

    Examples:
    - read_document("a1b2c3") -> first page of document a1b2c3
    - read_document("a1b2c3", max_chars=5000) -> first 5000 chars only
    """
    store = None
    from esdc.corpus.store import CorpusNotReadyError

    try:
        if offset < 0 or max_chars <= 0:
            raise ValueError("offset must be non-negative and max_chars positive")
        store = _chat_corpus()
        store.validate_readiness("document")
        doc = store.get_document(
            doc_id, offset=offset, max_chars=min(max_chars, _DOC_PAGE_CHARS)
        )
        if doc is None:
            logger.debug("[DocRead] not_found | doc_id=%s", doc_id)
            return json.dumps({"status": "not_found", "doc_id": doc_id})

        return _document_page(doc, offset)

    except CorpusNotReadyError as e:
        logger.warning("[DocRead] corpus not ready | error=%s", type(e).__name__)
        return json.dumps(
            {
                "status": "not_available",
                "message": f"{e} {_CORPUS_INGEST_HINT}",
                "doc_id": doc_id,
            }
        )
    except Exception as e:
        logger.error("[DocRead] tool failed | error=%s", type(e).__name__)
        return json.dumps(
            {
                "status": "error",
                "message": str(e),
                "doc_id": doc_id,
            }
        )
    finally:
        if store is not None:
            store.close()


@database_tool("Get Document Structure")
def get_document_structure(
    doc_id: str,
    parent_id: str | None = None,
    depth: Annotated[int, Field(ge=1, le=6)] = 1,
    cursor: str | None = None,
    max_chars: Annotated[int, Field(ge=1, le=40000)] = 8000,
) -> str:
    """List ordered sections under a document or parent. Read sections to quote."""
    from esdc.chat.document_navigation import navigate

    return navigate(
        "get_document_structure",
        doc_id,
        cursor,
        max_chars,
        parent_id=parent_id,
        depth=depth,
    )


@database_tool("Search Within Document")
def search_within_document(
    doc_id: str,
    query: Annotated[str, Field(min_length=1, max_length=512)],
    section_id: str | None = None,
    limit: _SearchLimit = 10,
    cursor: str | None = None,
    max_chars: Annotated[int, Field(ge=1, le=40000)] = 8000,
) -> str:
    """Find passages in one document. Read the relevant section before quoting."""
    from esdc.chat.document_navigation import navigate

    return navigate(
        "search_within_document",
        doc_id,
        cursor,
        max_chars,
        query=query,
        section_id=section_id,
        limit=limit,
    )


@database_tool("Read Document Section")
def read_document_section(
    doc_id: str,
    section_id: str,
    cursor: str | None = None,
    max_chars: Annotated[int, Field(ge=1, le=40000)] = 8000,
) -> str:
    """Read by section ID. Cite only returned passages. Resume with cursor."""
    from esdc.chat.document_navigation import navigate

    return navigate(
        "read_document_section", doc_id, cursor, max_chars, section_id=section_id
    )


@database_tool("Read Document Pages")
def read_document_pages(
    doc_id: str,
    start_page: Annotated[int, Field(ge=1)],
    end_page: Annotated[int | None, Field(ge=1)] = None,
    cursor: str | None = None,
    max_chars: Annotated[int, Field(ge=1, le=40000)] = 8000,
) -> str:
    """Read physical PDF pages (1-based, inclusive). For unpaged text use sections."""
    from esdc.chat.document_navigation import navigate

    return navigate(
        "read_document_pages",
        doc_id,
        cursor,
        max_chars,
        start_page=start_page,
        end_page=start_page if end_page is None else end_page,
    )


def _format_find_results(
    results: list[dict[str, Any]],
) -> str:
    """Format FTS find results into readable text."""
    if not results:
        return "No matching entities found."
    lines = []
    for i, r in enumerate(results, 1):
        lines.append(f"### {i}. {r.get('code', 'N/A')} — {r.get('name', 'N/A')}")
        lines.append(f"   Type: {r.get('source_table', r.get('entity_type', 'N/A'))}")
        if r.get("definition"):
            defn = r["definition"]
            if len(defn) > 300:
                defn = defn[:300] + "..."
            lines.append(f"   Definition: {defn}")
        if r.get("aliases"):
            aliases = r["aliases"]
            if isinstance(aliases, str):
                aliases = aliases.split("||")
            lines.append(f"   Aliases: {', '.join(str(a) for a in aliases[:5])}")
        lines.append(f"   Relevance: {r.get('score', 0):.4f}")
        lines.append("")
    return "\n".join(lines)


def _format_traverse_results(
    entity_code: str,
    relationship: str,
    results: list[dict[str, Any]],
) -> str:
    """Format graph traversal results into readable text."""
    rel_labels = {
        "CLASSIFIED_AS": "classified as",
        "REPORTED_AS": "reported as",
        "CAN_TRANSITION_TO": "can transition to",
        "HAS_LEVEL": "has level",
        "BELONGS_TO_FRAMEWORK": "belongs to framework",
        "HAS_SUBSTANCE": "has substance",
    }
    rel_label = rel_labels.get(relationship, relationship)
    if not results:
        return f"Entity '{entity_code}' has no {rel_label} relationships."
    lines = [f"Entity '{entity_code}' {rel_label}:"]
    for r in results:
        code = r.get("code", "N/A")
        name = r.get("name", "N/A")
        rtype = r.get("type", "")
        lines.append(f"  - {code}: {name} ({rtype})")
    return "\n".join(lines)


@database_tool("Knowledge Traversal")
def knowledge_traversal(
    topic: Annotated[
        str,
        "Knowledge topic to retrieve. "
        "One of: 'definition' (concept definitions), "
        "'level' (project maturity levels E0-X6, A1-A2), "
        "'transition' (level transition rules, reachability matrix, WAP constraints), "
        "'formula' (volume formulas, GRR, EUR, Gross/Net/Sales), "
        "'hierarchy' (classification hierarchy tree), "
        "'entity' (entities: WAP, PSE, GROOVY, etc.), "
        "'document' (PSE, GROOVY, izin berproduksi), "
        "'commercial' (commercial factors), "
        "'all' (entire knowledge base).",
    ],
    entity: Annotated[
        str | None,
        "Optional entity name to narrow results. "
        "Examples: 'E0', 'GRR', 'PSE', 'GROOVY', "
        "'DokumenPenentuanStatusEksplorasi', 'SalesPotentialResources', 'TBS'. "
        "If provided, returns only that entity regardless of topic.",
    ] = None,
    relationship: Annotated[
        str | None,
        "Optional relationship type for graph traversal. "
        "Use to find related entities. Examples: "
        "'CLASSIFIED_AS' (what classification a level belongs to), "
        "'REPORTED_AS' (what volume types a classification reports as), "
        "'CAN_TRANSITION_TO' (what levels a level can transition to), "
        "'HAS_LEVEL' (what levels belong to the KSMI framework), "
        "'BELONGS_TO_FRAMEWORK' (what entities belong to KSMI). "
        "Only effective when entity is also provided.",
    ] = None,
    include_reachability: Annotated[
        bool,
        "If True and topic is 'transition' or 'level', auto-append the full "
        "reachability matrix (Level → Candidate Targets) to the output. The "
        "queried entity, if any, is highlighted with a marker. Prevents "
        "common reasoning errors like claiming E3 can transition to E4 "
        "(only E0, E2, E5 are valid targets for E3). Default: True.",
    ] = True,
) -> str:
    """Retrieve domain knowledge — definitions, rules, transitions, formulas.

    Traverses the KSMI knowledge schema to provide detailed information about:
    - Project maturity levels (E0-On Production, E1-Production on Hold, etc.)
    - Level transition rules (which levels can transition to which)
    - WAP constraints (max WAP duration, GROOVY dispensation)
    - Volume formulas (EUR, GRR, Gross/Net/Sales relationships)
    - Document semantics (PSE vs Izin Berproduksi, GROOVY)
    - is_pod_approved / is_pse_approved logic per level
    - Classification hierarchy (Reserves > GRR, Contingent, Prospective)

    The short table in the system prompt covers level codes and basic rules.
    Use this tool for ANY detailed question about KSMI concepts.

    When 'relationship' is provided with 'entity', performs a graph traversal
    to find related entities. For example:
    - entity='Reserves', relationship='REPORTED_AS' → returns gross, net, sales
    - entity='E0', relationship='CAN_TRANSITION_TO' → returns E1, E4, E7

    When 'include_reachability' is True (default) and topic is 'transition'
    or 'level', the output is automatically extended with a compact
    reachability matrix covering all 18 levels (E0-E8, X0-X6, A1, A2).
    The queried entity, if provided, is visually highlighted.

    Entity lookup also consults a general oil & gas glossary of non-KSMI
    commercial/financing terms (e.g. TBS = Trustee Borrowing Scheme) that
    may appear in document text but are not part of the KSMI framework.

    Returns formatted text with definitions, key concepts, and rules.
    """
    if Config.get_iris_config()["compiled_domain"]:
        try:
            compiled = _compiled_knowledge(
                topic, entity, relationship, include_reachability
            )
            if compiled:
                return compiled
        except (ImportError, ValueError, OSError) as exc:
            logger.warning("Domain catalog unavailable: %s", type(exc).__name__)

    if entity:
        try:
            from esdc.loaders import lookup_loaded_schema

            loaded_schema_result = lookup_loaded_schema(entity)
            if loaded_schema_result:
                return loaded_schema_result
        except Exception as e:
            logger.warning("[LoadedSchema-KG] lookup_failed | error=%s", e)

        try:
            from esdc.chat.domain_knowledge.glossary import glossary_lookup

            glossary_result = glossary_lookup(entity)
            if glossary_result:
                return glossary_result
        except Exception as e:
            logger.warning("[Glossary] lookup_failed | error=%s", e)

    base_output, matrix_text = _query_graph(
        entity, relationship, topic, include_reachability
    )

    if base_output is not None:
        if matrix_text and matrix_text not in base_output:
            return f"{base_output}\n\n---\n\n{matrix_text}"
        return base_output

    if matrix_text is not None:
        return matrix_text

    from esdc.chat.domain_knowledge.ksmi_loader import ksmi_retrieve

    return ksmi_retrieve(topic=topic, entity=entity)


_REACHABILITY_TOPICS = frozenset({"transition", "level"})


def _compiled_knowledge(
    topic: str, entity: str | None, relationship: str | None, include_matrix: bool
) -> str:
    from esdc.chat.domain_knowledge.catalog import lookup_domain, reachable_targets
    from esdc.chat.domain_knowledge.ksmi_rules import rule_version, transitions
    from esdc.chat.evidence import EvidenceText

    if relationship and relationship.upper() != "CAN_TRANSITION_TO":
        return ""  # Preserve typed relationship lookups in the graph adapter.
    code = (entity or "").strip().upper().removeprefix("KSMI:")
    levels = transitions().matrix
    matrix = include_matrix and topic.lower() in _REACHABILITY_TOPICS
    if code not in levels and entity:
        if ":" not in entity and topic.lower() == "definition":
            from esdc.loaders import lookup_loaded_schema

            if loaded := lookup_loaded_schema(entity):
                return loaded
        return lookup_domain(entity)
    if not entity and not matrix:
        return ""
    definition = lookup_domain(code) if code else ""
    sources = definition.sources if isinstance(definition, EvidenceText) else None
    lines = [definition] if code else []
    if matrix:
        lines.append(
            f"Reachability Matrix ({rule_version()})\n"
            "Explicit candidates only. Check direct prerequisites and RE5 separately."
        )
        for level in levels:
            marker = ">>> " if code == level else ""
            lines.append(f"{marker}{level} → {', '.join(reachable_targets(level))}")
    elif relationship:
        lines.append(f"{code} → {', '.join(reachable_targets(code))}")
    return EvidenceText(
        "\n".join(lines),
        sources=sources
        or [
            {
                "resource_type": "domain_lookup",
                "resource_id": "ksmi_schema.yaml",
                "version": rule_version(),
                "rule_id": code or "LevelTransitionRules",
                "yaml_path": "LevelTransitionRules.reachability_matrix"
                + (f".{code}" if code else ""),
            }
        ],
    )


def _query_graph(
    entity: str | None,
    relationship: str | None,
    topic: str,
    include_reachability: bool,
) -> tuple[str | None, str | None]:
    """Query the KSMI graph for entity info and reachability matrix.

    Returns:
        Tuple of (base_output, matrix_text). Either or both may be None
        if the graph is unavailable or the queries return no results.
    """
    from esdc.chat.domain_knowledge.ksmi_graph_manager import KSMIGraphManager

    base_output: str | None = None
    matrix_text: str | None = None
    try:
        mgr = KSMIGraphManager()
        if entity and relationship:
            results = mgr.traverse(entity, relationship)
            if results:
                base_output = _format_traverse_results(entity, relationship, results)
        if base_output is None and entity:
            results = mgr.find_all(entity)
            if results:
                base_output = _format_find_results(results)
        if include_reachability and topic.lower() in _REACHABILITY_TOPICS:
            try:
                matrix_text = mgr.format_reachability(highlight=entity)
            except Exception as e:
                logger.warning("[KSMI-KG] reachability_format_error | %s", e)
    except Exception as e:
        logger.warning("[KSMI-KG] graph_fallback | error=%s", e)
    return base_output, matrix_text


def _knowledge_revision() -> str:
    from esdc.knowledge.publication import source_revision
    from esdc.pod_registry.store import get_esdc_sqlite_path

    path = get_esdc_sqlite_path()
    return f"{data_revision(path)}:{source_revision(path, verify_basis=False)}"


def _get_instance_graph():
    """The singleton checks the committed SQLite knowledge markers itself."""
    from esdc.chat.domain_knowledge.instance_graph import get_instance_graph

    return get_instance_graph()


def _get_knowledge_context(
    entity_type: str, entity_id: str
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """Fetch dossier (duckdb) and claims (sqlite) for one resolved entity."""
    from esdc.knowledge.dossier import get_dossier
    from esdc.knowledge.store import KnowledgeStore
    from esdc.pod_registry.store import (
        get_sqlite_readonly_connection,
        is_missing_table_error,
    )

    dossier = None
    claims: list[dict[str, Any]] = []
    sconn = get_sqlite_readonly_connection()
    if sconn is None:
        return None, []
    try:
        sconn.execute("BEGIN")
        conn = None
        try:
            conn = get_db_connection()
            dossier = get_dossier(conn, entity_type, entity_id, sqlite_conn=sconn)
        except Exception as e:  # table may not exist before first learn
            logger.debug("[ExploreEntity] no dossier | %s", e)
        finally:
            if conn:
                conn.close()

        store = KnowledgeStore(sconn)
        try:
            claim_rows = store.claims_for(entity_type, entity_id)
        except sqlite3.OperationalError as exc:
            if not is_missing_table_error(exc):
                raise
            claim_rows = []
        from esdc.chat.evidence import access_scope
        from esdc.corpus.document_index import current, digest, load

        documents = {}

        def verified_locations(claim: Any) -> list[dict[str, Any]]:
            if not claim.locations:
                return []
            if claim.doc_id not in documents:
                doc = load(sconn, claim.doc_id)
                documents[claim.doc_id] = (
                    doc if doc and current(sconn, doc) is not False else None
                )
            doc = documents[claim.doc_id]
            if doc is None:
                return []
            refs = []
            for _, start, end, quote in claim.locations:
                if (
                    0 <= start < end <= len(doc.markdown)
                    and doc.markdown[start:end] == quote
                    and quote == claim.evidence
                ):
                    refs.extend(doc.segments(start, end))
            if scope := access_scope.get():
                for ref in refs:
                    ref["scope_sha256"] = digest(scope)
            return refs

        claims = [
            {
                "doc_id": c.doc_id,
                "type": c.claim_type,
                "predicate": c.predicate,
                "value": c.value,
                "evidence": c.evidence,
                "confidence": c.confidence,
                "qualifiers": c.qualifiers,
                "locations": verified_locations(c),
            }
            for c in claim_rows
        ]
    finally:
        sconn.close()
    return dossier, claims


def _knowledge_is_current() -> bool:
    """Fail closed for stale v2 knowledge so cached graph output is hidden."""
    from esdc.knowledge.publication import current_revision
    from esdc.pod_registry.store import get_sqlite_readonly_connection

    sconn = get_sqlite_readonly_connection()
    if sconn is None:
        return True
    try:
        is_v2 = (
            sconn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='pod_registry_state'"
            ).fetchone()
            is not None
        )
        return not is_v2 or current_revision() is not None
    except Exception as exc:  # noqa: BLE001 - a freshness read failure must hide stale KG
        logger.warning("[ExploreEntity] freshness check failed | %s", exc)
        return False
    finally:
        sconn.close()


# A cold lookup validates the whole corpus and builds the graph snapshot.
# Use the same deadline as the other corpus searches, including queue time.
@database_tool("Entity Knowledge Explorer", timeout=120)
def explore_entity(
    entity: Annotated[
        str,
        "Entity name to explore: POD name, field name, working area, "
        "project name, or document subject. Free text, bilingual. "
        "Example: 'POD I Duri Revisi 1'.",
    ],
    entity_type: Annotated[
        str | None,
        "Optional filter: 'pod', 'project', 'field', 'working_area', "
        "'document'. Leave empty to search all types.",
    ] = None,
    direction: Annotated[
        str, "both, inbound or outbound; revisions point new to old."
    ] = "both",
    as_of: Annotated[
        str | None, "Effective date YYYY-MM-DD, separate from report year."
    ] = None,
    relation_types: list[str] | None = None,
    depth: Annotated[int, Field(ge=1, le=3)] = 1,
    limit: _SearchLimit = 100,
) -> str:
    """Explore everything known about one entity via the knowledge graph.

    Built by `esdc corpus learn`. For a POD this returns its full dossier
    (approval, economics, commitments, meeting history, current issues —
    with [doc_id] citations), all related entities (documents about it,
    projects under it, revision chain, field/WK), and extracted claims.

    Use this tool when:
    - The user asks a broad question about one POD/field/project/WK:
      "bagaimana keekonomian POD X", "status proyek Y", "ceritakan POD Z"
    - You need the connections: which MoMs discussed a POD, what a POD
      revised, which projects implement it
    - A search_documents hit mentions a POD and you want its full context

    Follow-ups: use read_document(doc_id) on any cited doc_id; use
    execute_sql for current numbers.
    DO NOT use for aggregate portfolio queries (use execute_sql).

    Returns JSON with entity, dossier (markdown), related (edges grouped
    by relation), claims, status.
    """
    from esdc.chat.domain_knowledge.instance_graph import _TYPE_TO_LABEL

    if entity_type:
        # Normalize LLM-provided variants ('POD', 'working area', ...) to the
        # canonical keys graph.find() understands, same convention as the
        # entity_key normalization in get_recommended_table (tools.py:737).
        entity_type = entity_type.strip().lower().replace(" ", "_")
        if entity_type not in _TYPE_TO_LABEL:
            return json.dumps(
                {
                    "status": "error",
                    "message": (
                        f"Unknown entity_type '{entity_type}'. Valid: pod, "
                        "project, field, working_area, document."
                    ),
                }
            )

    if not _knowledge_is_current():
        return json.dumps(
            {
                "status": "stale",
                "message": (
                    "Knowledge is out of date for the current POD and corpus "
                    "sources. Run `esdc corpus learn` to rebuild it."
                ),
            }
        )

    from esdc.chat.evidence import access_scope, unique_sources

    try:
        options = {
            "direction": direction,
            "as_of": as_of,
            "relation_types": relation_types,
            "depth": depth,
            "limit": limit,
        }
        filtered = (
            direction != "both"
            or as_of is not None
            or relation_types is not None
            or depth != 1
            or limit != 100
        )
        settings = Config.get_iris_config()
        cache_args = dict(
            entity=entity,
            entity_type=entity_type,
            **options,
            backend=settings.get("graph_backend"),
            scope=access_scope.get(),
            contract=2,
        )
        cache = _get_tool_cache()
        cache_key = _tool_cache_key("explore_entity", **cache_args)
        cached = _lookup(cache, cache_key)
        if cached is not None:
            if cache_key != _tool_cache_key("explore_entity", **cache_args):
                return json.dumps({"status": "stale", "message": "Knowledge changed."})
            return cached
        graph = _get_instance_graph()
        if not graph.is_available():
            return json.dumps(
                {
                    "status": "not_available",
                    "message": (
                        "Knowledge graph not built yet. Run: esdc corpus learn"
                    ),
                }
            )
        hits = graph.find(entity, top_k=5, entity_type=entity_type)
        if entity_type:
            # Harmless safety net: find() already restricts to entity_type
            # when given, so this should be a no-op in practice.
            hits = [h for h in hits if h["entity_type"] == entity_type]
        if not hits:
            return json.dumps(
                {
                    "status": "not_found",
                    "message": f"No entity matching '{entity}'.",
                }
            )
        query = entity.strip().casefold()
        exact = [h for h in hits if str(h["entity_id"]).casefold() == query]
        if not exact:
            exact = [h for h in hits if str(h.get("name", "")).casefold() == query]
        if len(exact or hits) > 1:
            # Old untyped discovery callers consume the first candidate's
            # type. Never attach that candidate's dossier or traverse it.
            legacy = not filtered and entity_type is None
            return json.dumps(
                {
                    "status": "success" if legacy else "ambiguous",
                    "evidence_status": "ambiguous",
                    "candidates": exact or hits,
                    **(
                        {"entity": hits[0], "other_matches": hits[1:]} if legacy else {}
                    ),
                    "message": "Choose one entity_id and entity_type before traversal.",
                },
                ensure_ascii=False,
                default=str,
            )
        top = (exact or hits)[0]
        identity = top["entity_type"], top["entity_id"]
        traversal = graph.traverse(*identity, **options)
        if not isinstance(traversal, dict):
            if filtered:
                return json.dumps({"status": "not_available"})
            traversal = {}
        status = traversal.get("status", "success")
        if status == "unavailable":
            status = "not_available"
        # A resolved entity can have claims even when it has no neighbors.
        if status == "no_results" and not filtered:
            status = "success"
        if status not in {"success", "ok"}:
            return json.dumps(
                {**traversal, "status": status, "entity": top}, default=str
            )
        related: dict[str, list[dict[str, Any]]] = {}
        if filtered:
            for path in traversal.get("paths", []):
                if isinstance(path, dict) and path.get("edges"):
                    edge = path["edges"][-1]
                    related.setdefault(edge["rel"], []).append(edge)
        else:
            related = graph.neighbors(*identity)
        dossier, claims = (
            (None, []) if as_of is not None else _get_knowledge_context(*identity)
        )
        if cache_key != _tool_cache_key("explore_entity", **cache_args):
            return json.dumps(
                {"status": "stale", "message": "Knowledge changed. Retry."}
            )
        result = json.dumps(
            {
                **traversal,
                "sources": unique_sources(
                    [
                        *traversal.get("sources", []),
                        *(ref for c in claims for ref in c.get("locations", [])),
                    ]
                ),
                "status": "success",
                "entity": top,
                "other_matches": [],
                "dossier": dossier["dossier_text"] if dossier else None,
                "related": related,
                "claims": claims,
                "message": (
                    None
                    if dossier or as_of is not None
                    else "No dossier for this entity yet (dossiers exist for "
                    "PODs after `esdc corpus learn`)."
                ),
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        if not traversal.get("truncated") and not traversal.get("time_unknown"):
            _save_tool_result(cache, cache_key, result)
        return result
    except Exception as e:
        logger.error("[ExploreEntity] failed | error=%s", type(e).__name__)
        return json.dumps({"status": "error", "message": str(e)})
