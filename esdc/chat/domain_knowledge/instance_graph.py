"""LadybugDB and SQLite instance graphs over learned corpus knowledge.

Disposable in-memory index rebuilt from one read-only snapshot of esdc.sqlite
(kg_edge + current registry masters + documents) on first access, then reused
only while the committed markers still match the state that snapshot captured.
Source of truth stays relational; this exists for Cypher traversal and BM25
entity lookup in chat tools.
"""

from __future__ import annotations

import contextlib
import logging
import re
import sqlite3
import threading
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import yaml

from esdc.chat.domain_knowledge.graph_search import (
    GraphSearch,
    SearchIndex,
    SQLiteSearch,
    normalize_alias,
    query_alias,
)
from esdc.chat.domain_knowledge.instance_graph_walk import (
    compare,
    validate_request,
    walk,
)
from esdc.configs import Config
from esdc.knowledge.freshness import (
    committed_marker_metadata,
    knowledge_freshness,
    knowledge_freshness_markers,
)
from esdc.knowledge.publication import knowledge_revision
from esdc.pod_registry.migrations import _validate_existing_v2_registry
from esdc.pod_registry.store import get_esdc_sqlite_path, get_sqlite_readonly_connection
from esdc.sql_worker import check_cancelled

if TYPE_CHECKING:
    import ladybug as lb

logger = logging.getLogger(__name__)

_INSTANCE_GRAPH_SCHEMA_PATH = Path(__file__).parent / "instance_graph_schema.yaml"
_IDENTIFIER_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_SCALAR_TYPES = frozenset({"STRING", "INT64", "DOUBLE"})
_REQUIRED_TEMPORAL_PROPS = ("valid_from", "valid_to", "properties_json")
_ABOUT_EVIDENCE_PROPS = ("confidence", "method")


class _SchemaDriftError(ValueError):
    """Raised when kg_edge no longer matches the declared graph contract."""


@dataclass(frozen=True)
class _NodeDef:
    label: str
    corpus_type: str
    key: str
    name: str
    properties: Mapping[str, str]
    fts_index: str | None
    fts_properties: tuple[str, ...]


@dataclass(frozen=True)
class _RelDef:
    rel: str
    from_label: str
    to_label: str
    properties: Mapping[str, str]


@dataclass(frozen=True)
class _InstanceGraphSchema:
    nodes: Mapping[str, _NodeDef]
    relationships: Mapping[str, _RelDef]


@dataclass(frozen=True, slots=True)
class _SourceSnapshot:
    """Rows captured by one read transaction over the current SQLite source."""

    edge_count: int
    edges: tuple[sqlite3.Row, ...]
    pod_nodes: tuple[sqlite3.Row, ...]
    document_nodes: tuple[sqlite3.Row, ...]
    entity_nodes: tuple[sqlite3.Row, ...]
    project_masters: tuple[sqlite3.Row, ...]
    project_resources: tuple[sqlite3.Row, ...]
    evidence: tuple[sqlite3.Row, ...] = ()


def _table_exists(conn: sqlite3.Connection, table: str) -> bool:
    """Check optional tables without touching the source."""
    return (
        conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", [table]
        ).fetchone()
        is not None
    )


def _load_instance_graph_schema(
    path: Path = _INSTANCE_GRAPH_SCHEMA_PATH,
) -> _InstanceGraphSchema:
    """Load and strictly validate the executable LadybugDB topology contract."""
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a YAML mapping")
    version = data.get("schema_version")
    if version != 1:
        raise ValueError(f"{path}: schema_version must be 1, got {version!r}")
    nodes_raw = data.get("nodes")
    rels_raw = data.get("relationships")
    if not isinstance(nodes_raw, dict):
        raise ValueError(f"{path}: nodes must be a mapping")
    if not isinstance(rels_raw, dict):
        raise ValueError(f"{path}: relationships must be a mapping")

    def validate_identifier(context: str, value: Any) -> str:
        if not isinstance(value, str) or not _IDENTIFIER_RE.match(value):
            raise ValueError(f"{context}: invalid identifier {value!r}")
        return value

    def validate_properties(context: str, props_raw: Any) -> dict[str, str]:
        if not isinstance(props_raw, dict):
            raise ValueError(f"{context}: must be a mapping")
        properties: dict[str, str] = {}
        for prop_name, prop_type in props_raw.items():
            prop_path = f"{context}.{prop_name}"
            prop_name = validate_identifier(prop_path, prop_name)
            if prop_type not in _SCALAR_TYPES:
                raise ValueError(f"{prop_path}: unsupported type {prop_type!r}")
            properties[prop_name] = prop_type
        return properties

    node_defs: dict[str, _NodeDef] = {}
    seen_corpus_types: dict[str, str] = {}
    for label, raw in nodes_raw.items():
        node_path = f"{path}: nodes.{label}"
        label = validate_identifier(node_path, label)
        if not isinstance(raw, dict):
            raise ValueError(f"{node_path} must be a mapping")
        corpus_type = validate_identifier(
            f"{node_path}.corpus_type", raw.get("corpus_type")
        )
        prior_label = seen_corpus_types.get(corpus_type)
        if prior_label is not None:
            raise ValueError(
                f"{node_path}.corpus_type duplicates {corpus_type!r} "
                f"from nodes.{prior_label}"
            )
        seen_corpus_types[corpus_type] = label
        properties = validate_properties(
            f"{node_path}.properties", raw.get("properties")
        )
        key = validate_identifier(f"{node_path}.key", raw.get("key"))
        if key not in properties:
            raise ValueError(f"{node_path}.key {key!r} must name a declared property")
        name = validate_identifier(f"{node_path}.name", raw.get("name"))
        if name not in properties:
            raise ValueError(f"{node_path}.name {name!r} must name a declared property")

        fts_index: str | None = None
        fts_properties: tuple[str, ...] = ()
        fts_raw = raw.get("fts")
        if fts_raw is not None:
            if not isinstance(fts_raw, dict):
                raise ValueError(f"{node_path}.fts must be a mapping")
            fts_index = validate_identifier(
                f"{node_path}.fts.index", fts_raw.get("index")
            )
            fts_props_raw = fts_raw.get("properties")
            if not isinstance(fts_props_raw, list) or not fts_props_raw:
                raise ValueError(f"{node_path}.fts.properties must be a non-empty list")
            for fts_prop in fts_props_raw:
                fts_prop_path = f"{node_path}.fts.properties.{fts_prop}"
                fts_prop = validate_identifier(fts_prop_path, fts_prop)
                if fts_prop not in properties:
                    raise ValueError(f"{fts_prop_path} must name a declared property")
                fts_properties += (fts_prop,)
        node_defs[label] = _NodeDef(
            label=label,
            corpus_type=corpus_type,
            key=key,
            name=name,
            properties=MappingProxyType(properties),
            fts_index=fts_index,
            fts_properties=fts_properties,
        )

    rel_defs: dict[str, _RelDef] = {}
    for rel, raw in rels_raw.items():
        rel_path = f"{path}: relationships.{rel}"
        rel = validate_identifier(rel_path, rel)
        if not isinstance(raw, dict):
            raise ValueError(f"{rel_path} must be a mapping")
        from_label = validate_identifier(f"{rel_path}.from", raw.get("from"))
        to_label = validate_identifier(f"{rel_path}.to", raw.get("to"))
        if from_label not in node_defs:
            raise ValueError(f"{rel_path}.from references unknown node {from_label!r}")
        if to_label not in node_defs:
            raise ValueError(f"{rel_path}.to references unknown node {to_label!r}")
        properties = validate_properties(
            f"{rel_path}.properties", raw.get("properties")
        )
        for temporal in _REQUIRED_TEMPORAL_PROPS:
            if temporal not in properties:
                raise ValueError(f"{rel_path}.properties.{temporal} is required")
        if rel.startswith("ABOUT_"):
            for evidence in _ABOUT_EVIDENCE_PROPS:
                if evidence not in properties:
                    raise ValueError(
                        f"{rel_path}.properties.{evidence} is required "
                        "for ABOUT_ relationships"
                    )
        rel_defs[rel] = _RelDef(
            rel=rel,
            from_label=from_label,
            to_label=to_label,
            properties=MappingProxyType(properties),
        )

    return _InstanceGraphSchema(
        nodes=MappingProxyType(node_defs),
        relationships=MappingProxyType(rel_defs),
    )


def _node_ddl(node: _NodeDef) -> str:
    """Generate one LadybugDB node table from a schema node definition."""
    ordered_props = [node.key]
    ordered_props += [p for p in node.properties if p != node.key]
    columns = ", ".join(
        f"{p} {node.properties[p]}" + (" PRIMARY KEY" if p == node.key else "")
        for p in ordered_props
    )
    return f"CREATE NODE TABLE {node.label} ({columns})"


def _rel_ddl(rel: _RelDef) -> str:
    """Generate one LadybugDB rel table from a schema relationship."""
    columns = ", ".join(f"{p} {t}" for p, t in rel.properties.items())
    return (
        f"CREATE REL TABLE {rel.rel} (FROM {rel.from_label} "
        f"TO {rel.to_label}, {columns})"
    )


_SCHEMA = _load_instance_graph_schema()
_NODE_DDL = [_node_ddl(node) for node in _SCHEMA.nodes.values()]
_REL_DDL = [_rel_ddl(rel) for rel in _SCHEMA.relationships.values()]

# rel -> (src label, src key, dst label, dst key, has confidence/method)
_REL_MAP: dict[str, tuple[str, str, str, str, bool]] = {
    rel_name: (
        rel_def.from_label,
        _SCHEMA.nodes[rel_def.from_label].key,
        rel_def.to_label,
        _SCHEMA.nodes[rel_def.to_label].key,
        set(_ABOUT_EVIDENCE_PROPS) <= set(rel_def.properties),
    )
    for rel_name, rel_def in _SCHEMA.relationships.items()
}

_LABEL_TO_TYPE = {label: node.corpus_type for label, node in _SCHEMA.nodes.items()}
_TYPE_TO_LABEL = {v: k for k, v in _LABEL_TO_TYPE.items()}

_NODE_KEY_COL = {label: node.key for label, node in _SCHEMA.nodes.items()}
_NODE_NAME_COL = {label: node.name for label, node in _SCHEMA.nodes.items()}

# (label, fts index name, indexed properties)
_FTS_INDEXES = [
    (label, node.fts_index, list(node.fts_properties))
    for label, node in _SCHEMA.nodes.items()
    if node.fts_index is not None
]
_SEARCH_INDEXES = {
    label: SearchIndex(
        name, tuple(props), key=_NODE_KEY_COL[label], extra=(_NODE_NAME_COL[label],)
    )
    for label, name, props in _FTS_INDEXES
}

# Entity-resolution ranking policy for find(): LadybugDB computes BM25 stats
# (idf, avg field length) independently per FTS index, so raw scores from
# separate single-column indexes are NOT comparable across tables -- only
# within the same table/index. `find()` is used to resolve a search string to
# an entity node for graph traversal, so real entity nodes (pod/project/
# field/working_area) should always be preferred over Document nodes. Lower
# number = higher priority; this is the PRIMARY sort key. Raw (uncollapsed)
# score is only used as a tie-breaker within the same type/table, where it
# is directly comparable.
_TYPE_PRIORITY: dict[str, int] = {
    "pod": 0,
    "project": 1,
    "field": 2,
    "working_area": 3,
    "document": 4,
}

# One build attempt can only end one of these ways; a moved marker is retried
# once and then refused, never retried in an unbounded loop.
_BUILD_PUBLISHED = "published"
_BUILD_REFUSED = "refused"
_BUILD_MARKER_MOVED = "marker_moved"
_BUILD_ATTEMPTS = 2


# -- public query read-only guard -------------------------------------
#
# The instance graph is a disposable read-only index rebuilt from sqlite;
# public query() must never mutate it. Native read-only connections are
# unavailable for :memory: databases, so queries are validated lexically
# before execution. find()/neighbors() build their own read-only queries
# (e.g. CALL QUERY_FTS_INDEX) and are NOT routed through this guard.

# Known Cypher clauses; multi-word clauses must precede their single-word
# parts so the alternation matches them whole (OPTIONAL MATCH vs MATCH).
_KNOWN_CLAUSES = (
    "OPTIONAL MATCH",
    "DETACH DELETE",
    "ORDER BY",
    "UNION ALL",
    "LOAD CSV",
    "MATCH",
    "WHERE",
    "WITH",
    "UNWIND",
    "RETURN",
    "SKIP",
    "LIMIT",
    "CREATE",
    "MERGE",
    "SET",
    "DELETE",
    "REMOVE",
    "DROP",
    "CALL",
    "YIELD",
    "COPY",
    "ALTER",
    "INSTALL",
    "UPDATE",
    "USE",
    "EXPLAIN",
    "PROFILE",
    "FOREACH",
    "UNION",
    "ATTACH",
    "BEGIN",
    "COMMIT",
    "ROLLBACK",
)
# The only clauses a public read query may use.
_ALLOWED_CLAUSES = frozenset(
    {
        "MATCH",
        "OPTIONAL MATCH",
        "WHERE",
        "WITH",
        "UNWIND",
        "RETURN",
        "ORDER BY",
        "SKIP",
        "LIMIT",
    }
)
_READ_START_RE = re.compile(r"(?:OPTIONAL\s+MATCH|MATCH|UNWIND)\b")
# mask string/backtick literals and // and /* */ comments so keywords and
# semicolons inside them never count toward clause/statement validation
_READ_ONLY_MASK_RE = re.compile(
    r"'(?:[^']|'')*'|\"(?:[^\"]|\"\")*\"|`[^`]*`|//[^\n]*|/\*.*?\*/",
    re.DOTALL,
)
_CLAUSE_RE = re.compile(
    "|".join(
        r"\b" + r"\s+".join(re.escape(w) for w in c.split()) + r"\b"
        for c in _KNOWN_CLAUSES
    )
)


def _validate_read_only(cypher: str) -> None:
    """Reject anything but a single read-only Cypher statement.

    A public query must begin with MATCH / OPTIONAL MATCH / UNWIND, contain
    RETURN, use only allowlisted clauses, and hold at most one trailing
    semicolon. Literals/comments are masked before scanning, so clause
    keywords and semicolons inside them never count.
    """
    query = cypher.strip()
    if not query:
        raise ValueError("read-only: empty query")
    masked = _READ_ONLY_MASK_RE.sub(" ", query).upper().strip()
    if masked.endswith(";"):
        masked = masked[:-1].rstrip()
    if ";" in masked:
        raise ValueError("read-only: multiple statements are not allowed")
    if not _READ_START_RE.match(masked):
        raise ValueError(
            "read-only: query must begin with MATCH, OPTIONAL MATCH, or UNWIND"
        )
    if not re.search(r"\bRETURN\b", masked):
        raise ValueError("read-only: query must contain RETURN")
    for clause in _CLAUSE_RE.findall(masked):
        normalized = " ".join(clause.split())
        if normalized not in _ALLOWED_CLAUSES:
            raise ValueError(f"read-only: {normalized} is not allowed")


class InstanceGraphManager:
    """Rebuild and query a disposable LadybugDB instance graph.

    Built lazily from one read-only snapshot of the current SQLite source
    (``kg_edge`` plus the current masters and document rows). When constructed
    with an explicit ``sqlite_path`` (tests), each instance is independent. With
    no argument (production), callers share a module-level singleton via
    ``get_instance_graph()``.

    The cache follows the committed source markers, not its own build flag: every
    public access compares the compact committed marker fingerprint with the basis
    the current projection was captured from, so a source replacement or a
    completed rebuild is never answered from an old in-memory graph. A moved,
    absent, unreadable, incompatible or stale marker is refused without writing,
    initializing, or creating the source and without falling back to the previous
    graph, and a later current marker lets the same manager rebuild.

    Singleton initialization happens exactly once: the `_ctor_done` check, the cache
    state, and the source path resolution are one serialized section, so a second
    no-arg construction cannot replace the lifecycle lock or discard a cache the
    first construction already published. Explicit-path instances stay independent.

    ``duckdb_path`` is accepted only for caller compatibility: DuckDB is not read
    here and no default Duck path is resolved, so project names come from the
    SQLite source itself and construction cannot trigger Config's legacy default
    database migration.
    """

    _instance: InstanceGraphManager | None = None
    _class_lock: threading.Lock = threading.Lock()

    def __new__(
        cls,
        sqlite_path: Path | None = None,
        duckdb_path: Path | None = None,
    ) -> InstanceGraphManager:
        if sqlite_path is not None:
            return super().__new__(cls)
        with cls._class_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
            return cls._instance

    def __init__(
        self,
        sqlite_path: Path | None = None,
        duckdb_path: Path | None = None,
    ) -> None:
        # Singleton initialization is one serialized critical section. The
        # `_ctor_done` check, the cache-state install, and the source path
        # resolution all happen inside `_class_lock`, so a second no-arg
        # construction cannot re-initialize an instance whose first construction
        # already exposed a live cache: it either returns having observed the
        # completed initialization, or it waits for that section. Before this,
        # `__new__` protected only allocation and the check ran outside it, so a
        # constructor paused at path resolution could resume after a later one had
        # published a graph and replace that cache's lock and connection.
        #
        # `_class_lock` is only ever taken before `_lifecycle_lock`, and no path
        # takes it while holding the lifecycle lock (`reset_for_tests()` closes
        # outside the class lock), so the two can never invert.
        if sqlite_path is None:
            with InstanceGraphManager._class_lock:
                if getattr(self, "_ctor_done", False):
                    return
                self._install_cache_state(get_esdc_sqlite_path())
            return
        # An explicit path keeps this instance independent of the singleton.
        #
        # `duckdb_path` is accepted for caller compatibility only: this reader has
        # no Duck input, so no default is resolved here. Config.get_db_file() is not
        # a pure getter (it can rename a legacy default database and rewrite
        # config.yaml), and a graph that only refuses a source must never touch an
        # unrelated database. The argument is therefore ignored, not stored.
        self._install_cache_state(sqlite_path)

    def _install_cache_state(self, sqlite_path: Path) -> None:
        """Install the cache state once, from the caller's initialization section."""
        self._sqlite_path = sqlite_path
        # One reentrant critical section covers the marker check, build, query
        # execution and close, so an automatic invalidation cannot tear down a
        # Ladybug connection another thread is still using. It is reentrant
        # because the bounded retry re-enters the same section on the same thread.
        self._lifecycle_lock = threading.RLock()
        self._built = False
        self._available = False
        self._db: lb.Database | None = None
        self._conn: lb.Connection | None = None
        # Marker fingerprint the published projection was captured from.
        self._build_markers: tuple[Any, ...] | None = None
        self._search: GraphSearch | None = None
        self._backend = ""
        self._status = "unavailable"
        self._cypher_snapshot: _SourceSnapshot | None = None
        self._identities: dict[tuple[str, str], str] = {}
        self._aliases: dict[tuple[str, str], list[str]] = {}
        self._sql: sqlite3.Connection | None = None
        self._sql_search: SQLiteSearch | None = None
        self._edges: dict[tuple, dict[str, Any]] = {}
        self._supports: dict[tuple, list[dict[str, Any]]] = {}
        self._dates: dict[str, str] = {}
        self._ctor_done = True

    @classmethod
    def reset_for_tests(cls) -> None:
        """Drop the production singleton; close it outside `_class_lock`.

        Closing under the class lock while a public call holds the lifecycle lock
        would invert the two locks, so the instance is released first and then
        closed on its own.
        """
        with cls._class_lock:
            instance, cls._instance = cls._instance, None
        if instance is not None:
            instance.close()

    def close(self) -> None:
        with self._lifecycle_lock:
            self._edges.clear()
            self._identities.clear()
            self._aliases.clear()
            self._cypher_snapshot = None
            self._supports.clear()
            self._dates.clear()
            self._sql_search = None
            if self._sql is not None:
                self._sql.close()
                self._sql = None
            self._close_ladybug()
            self._built = False
            self._available = False
            self._build_markers = None

    def _close_ladybug(self) -> None:
        self._search = None
        if self._conn is not None:
            with contextlib.suppress(Exception):
                self._conn.close()
            self._conn = None
        if self._db is not None:
            with contextlib.suppress(Exception):
                self._db.close()
            self._db = None

    # -- build --------------------------------------------------------

    def _ensure_built(self, *, allow_retry: bool = True) -> None:
        """Reuse the cache only while the committed markers still match.

        The fingerprint is read through an owned short ``mode=ro`` connection in
        one read transaction. A missing, unreadable, incompatible or stale marker
        discards the cache and serves nothing. A changed marker discards it and
        rebuilds from a new snapshot; if the source committed during that build,
        the projection is discarded and retried once, then refused. The retry is
        bounded, so there is no unbounded loop and no case where a current marker
        is answered by an old graph.
        """
        # The caller may have been cancelled while waiting for the lifecycle lock.
        check_cancelled()
        backend = Config.get_iris_config().get("graph_backend", "ladybug")
        if backend != self._backend:
            self.close()
            self._backend = backend
        markers = self._read_committed_markers()
        if markers is None:
            self.close()
            self._status = "stale" if self._sqlite_path.is_file() else "unavailable"
            return
        if self._built and markers == self._build_markers:
            return
        self.close()
        self._status = "unavailable"
        outcome = self._build_and_publish(markers)
        if outcome == _BUILD_MARKER_MOVED:
            self._status = "stale"
        if outcome == _BUILD_MARKER_MOVED and allow_retry:
            self._ensure_built(allow_retry=False)

    def _read_committed_markers(self) -> tuple[Any, ...] | None:
        """Read the compact committed marker fingerprint through one read snapshot.

        Committed state only: the registry contract, schema and reference-seed
        versions with its updated marker, the knowledge generations and stored
        basis, the published output revision, the relevant raw snapshot
        revisions and hashes, and the SQLite schema cookie. The corpus is never
        hashed here, and the connection comes from the shared read-only policy, so
        a marker read can never initialize, write, or create the source. Filesystem
        mtime is not a freshness signal on a WAL source, and a new connection's
        data_version alone is not a cross-call fingerprint. An absent, unreadable
        or stale marker is reported as ``None`` so no cached graph is served.
        """
        from esdc.data_cache import data_revision
        from esdc.knowledge.guideline import default_guideline_path

        conn: sqlite3.Connection | None = None
        try:
            conn = get_sqlite_readonly_connection(self._sqlite_path)
            if conn is None:
                return None
            conn.execute("BEGIN")
            markers = knowledge_freshness_markers(conn)
            if not markers.fresh:
                return None
            metadata = committed_marker_metadata(conn)
            if metadata is None:
                return None
            snapshot_rows: tuple[tuple[str, str, str], ...] = ()
            if _table_exists(conn, "api_snapshot"):
                snapshot_rows = tuple(
                    (str(row[0]), str(row[1]), str(row[2]))
                    for row in conn.execute(
                        "SELECT source_table, revision, source_sha256 "
                        "FROM api_snapshot ORDER BY source_table"
                    ).fetchall()
                )
            schema_cookie = int(conn.execute("PRAGMA schema_version").fetchone()[0])
            return (
                markers.source_generation,
                markers.knowledge_generation,
                markers.stored_basis_sha256,
                metadata,
                snapshot_rows,
                schema_cookie,
                knowledge_revision(conn),
                Config.get_iris_config()["section_learning"],
                data_revision(default_guideline_path()),
            )
        except Exception as e:
            logger.warning("[InstanceGraph] marker_refused | error=%s", e)
            return None
        finally:
            # Read-only by construction: the transaction is ended, never committed
            # to the source, and the connection is released on every path.
            if conn is not None:
                with contextlib.suppress(Exception):
                    conn.commit()
                with contextlib.suppress(Exception):
                    conn.close()

    def _build_and_publish(self, markers: tuple[Any, ...]) -> str:
        """Project one captured read snapshot of the current SQLite source.

        The source is opened through the shared read-only policy and is never
        written, initialized, or created here: a missing, non-regular, or
        wrong-shape source is refused as unavailable while its bytes, journal
        mode, and mtime stay exactly as the caller left them. Validation, the full
        knowledge freshness check, and every projected row are read inside one read
        transaction, which stays open until the projection ends, so all loaded
        fields come from the same captured snapshot even if another connection
        commits a change mid-build. Stale derived knowledge is not loaded. The
        projection is published only after that snapshot is closed and the
        committed markers are re-read: a source that committed during the build
        discards this projection instead of being published as a mixed state.
        """
        conn: sqlite3.Connection | None = None
        try:
            conn = get_sqlite_readonly_connection(self._sqlite_path)
            if conn is None:
                logger.info(
                    "[InstanceGraph] source_unavailable | path=%s", self._sqlite_path
                )
                self._available = False
                return _BUILD_REFUSED
            conn.execute("BEGIN")
            _validate_existing_v2_registry(conn)
            freshness = knowledge_freshness(conn)
            if not freshness.fresh:
                self._status = "stale"
                logger.info(
                    "[InstanceGraph] build_skipped | stale_knowledge | "
                    "source_generation=%s knowledge_generation=%s",
                    freshness.source_generation,
                    freshness.knowledge_generation,
                )
                self._available = False
                return _BUILD_REFUSED
            check_cancelled()
            snapshot = self._read_source_snapshot(conn)
            if snapshot.edge_count == 0:
                self._available = False
                return _BUILD_REFUSED
            check_cancelled()
            self._project_graph(snapshot)
            check_cancelled()
        except Exception as e:
            logger.error("[InstanceGraph] build_failed | error=%s", e)
            self.close()
            self._available = False
            return _BUILD_REFUSED
        except BaseException:
            # Cancellation must still end the read transaction and release the
            # source connection rather than leaving a reader holding the source.
            self.close()
            self._available = False
            raise
        finally:
            if conn is not None:
                # Ends the read transaction; nothing is written by definition.
                with contextlib.suppress(Exception):
                    conn.commit()
                with contextlib.suppress(Exception):
                    conn.close()

        # Snapshot closed: publish only against the current committed markers.
        current = self._read_committed_markers()
        if current != markers:
            self.close()
            logger.info("[InstanceGraph] build_discarded | markers moved during build")
            return _BUILD_MARKER_MOVED
        self._build_markers = markers
        self._built = True
        self._available = True
        logger.info(
            "[InstanceGraph] graph_published | source_generation=%s",
            markers[0],
        )
        return _BUILD_PUBLISHED

    def _read_source_snapshot(self, conn: sqlite3.Connection) -> _SourceSnapshot:
        """Read every projected row inside the caller's single read transaction."""
        if not _table_exists(conn, "kg_edge"):
            raise _SchemaDriftError("source has no kg_edge table")

        project_masters = tuple(
            conn.execute(
                "SELECT project_id, project_name, is_active FROM m_project "
                "ORDER BY project_id"
            ).fetchall()
        )
        # Generic raw resource rows can name projects outside m_project; they are
        # an optional input, not a prerequisite for the build.
        project_resources: tuple[sqlite3.Row, ...] = ()
        if _table_exists(conn, "api_project_resources"):
            project_resources = tuple(
                conn.execute(
                    "SELECT project_id, report_year, project_name "
                    "FROM api_project_resources ORDER BY project_id, "
                    "CAST(report_year AS INTEGER), project_name"
                ).fetchall()
            )
        # Current schema: m_pod owns pod_type_id -> r_pod_type.id. Rows with no
        # issued pod_id are unissued masters (e.g. the canonical carve-out), so
        # they are excluded here instead of being invented as a "None" node.
        pod_nodes = tuple(
            conn.execute(
                "SELECT m.pod_id, m.pod_name, m.pod_letter_num, m.approval_date, "
                "t.pod_type, m.rev_num FROM m_pod m "
                "JOIN r_pod_type t ON t.id = m.pod_type_id "
                "WHERE m.pod_id IS NOT NULL ORDER BY m.pod_id_seq"
            ).fetchall()
        )
        document_nodes: tuple[sqlite3.Row, ...] = ()
        if _table_exists(conn, "documents"):
            document_nodes = tuple(
                conn.execute(
                    "SELECT doc_id, file_name, doc_type, doc_date, subject "
                    "FROM documents ORDER BY doc_id"
                ).fetchall()
            )
        entity_nodes = tuple(
            conn.execute(
                "SELECT DISTINCT dst_type, dst_id FROM kg_edge "
                "WHERE dst_type IN ('project','field','working_area') "
                "UNION SELECT DISTINCT src_type, src_id FROM kg_edge "
                "WHERE src_type IN ('project','field') ORDER BY 1, 2"
            ).fetchall()
        )
        edges = tuple(
            conn.execute(
                "SELECT src_type, src_id, rel, dst_type, dst_id, confidence, "
                "method, valid_from, valid_to, properties_json, evidence, learned_at "
                "FROM kg_edge "
                "ORDER BY src_type, src_id, rel, dst_type, dst_id"
            ).fetchall()
        )
        evidence = ()
        if _table_exists(conn, "kg_edge_evidence"):
            evidence = tuple(
                conn.execute(
                    "SELECT * FROM kg_edge_evidence WHERE retired_at IS NULL "
                    "ORDER BY confidence DESC, method='manual' DESC, "
                    "method='pod_document_explicit' DESC,"
                    "method='letter_num_exact' DESC,evidence_id"
                )
            )
        return _SourceSnapshot(
            edge_count=len(edges),
            edges=edges,
            pod_nodes=pod_nodes,
            document_nodes=document_nodes,
            entity_nodes=entity_nodes,
            project_masters=project_masters,
            project_resources=project_resources,
            evidence=evidence,
        )

    def _project_graph(self, snapshot: _SourceSnapshot) -> None:
        """Both adapters consume exactly the same captured rows."""
        self._dates = {r["pod_id"]: r["approval_date"] for r in snapshot.pod_nodes}
        self._edges = {tuple(row[:5]): dict(row) for row in snapshot.edges}
        for row in snapshot.evidence:
            key = tuple(
                row[col] for col in ("src_type", "src_id", "rel", "dst_type", "dst_id")
            )
            self._supports.setdefault(key, []).append(dict(row))
        if self._backend in ("sqlite", "shadow"):
            try:
                self._project_sqlite(snapshot)
            except Exception as exc:
                if self._backend == "sqlite":
                    raise
                self._sql_search = None
                logger.warning(
                    "graph_shadow build_failed reason=%s", type(exc).__name__
                )
            if self._backend == "sqlite":
                self._cypher_snapshot = snapshot
                return
        self._project_ladybug(snapshot)

    def _project_ladybug(self, snapshot: _SourceSnapshot) -> None:
        import ladybug as lb

        self._db = lb.Database(":memory:")
        self._conn = lb.Connection(self._db)
        self._create_schema()
        projected = self._load_nodes(snapshot)
        self._load_edges(snapshot, projected)
        if self._backend != "sqlite":
            self._search = GraphSearch(self._conn, _SEARCH_INDEXES)

    def _project_sqlite(self, snapshot: _SourceSnapshot) -> None:
        # The lifecycle lock serializes cross-thread access. No persistent WAL
        # reader and no writes (including FTS setup) on the canonical source.
        db = self._sql = sqlite3.connect(":memory:", check_same_thread=False)
        db.executescript("""
            CREATE TABLE nodes(label TEXT, id TEXT, name TEXT, alias TEXT,
                               PRIMARY KEY(label,id));
            CREATE INDEX aliases ON nodes(label,alias,id);
            CREATE TABLE edges(src_type TEXT,src_id TEXT,rel TEXT,
                               dst_type TEXT,dst_id TEXT,
                               valid_from TEXT,valid_to TEXT,properties_json TEXT,
                               PRIMARY KEY(src_type,src_id,rel,dst_type,dst_id));
            CREATE INDEX incoming ON edges(dst_type,dst_id,rel,src_type,src_id);
        """)
        names = self._load_project_names(snapshot)
        nodes = {("pod", r["pod_id"]): r["pod_name"] or "" for r in snapshot.pod_nodes}
        nodes.update(
            {
                ("document", r["doc_id"]): r["subject"] or ""
                for r in snapshot.document_nodes
            }
        )
        for kind, key in snapshot.entity_nodes:
            nodes[kind, key] = names.get(key, key) if kind == "project" else key
        for src, a, rel, dst, b in self._edges:
            spec = _REL_MAP.get(rel)
            if not spec or (_LABEL_TO_TYPE[spec[0]], _LABEL_TO_TYPE[spec[2]]) != (
                src,
                dst,
            ):
                raise _SchemaDriftError(f"invalid relationship {rel}")
            if (
                not a.strip()
                or not b.strip()
                or (src, a) not in nodes
                or (dst, b) not in nodes
            ):
                raise _SchemaDriftError(f"missing endpoint for {rel}")
        db.executemany(
            "INSERT INTO edges VALUES (?,?,?,?,?,?,?,?)",
            (
                key + (r["valid_from"], r["valid_to"], r["properties_json"])
                for key, r in self._edges.items()
            ),
        )
        search = SQLiteSearch(db, _SEARCH_INDEXES)
        for label, kind in _LABEL_TO_TYPE.items():
            check_cancelled()
            rows = [
                (key, name, normalize_alias(name))
                for (typ, key), name in nodes.items()
                if kind == typ
            ]
            db.executemany(
                "INSERT INTO nodes VALUES (?,?,?,?)", ((label, *row) for row in rows)
            )
            search.add(label, rows)
        db.commit()
        db.execute("PRAGMA query_only=ON")
        self._sql_search = search

    def _load_project_names(self, snapshot: _SourceSnapshot) -> dict[str, str]:
        """Resolve project_id -> project_name from the same SQLite snapshot.

        ``m_project`` owns project names, including inactive masters and masters
        with no raw resource row. Generic raw resource rows only fill projects
        outside the master. No DuckDB input is read here, so a stale mirror can
        never override the master, and a missing mirror cannot degrade names.
        """
        names: dict[str, str] = {}
        # Rows are ordered oldest report_year first, so the latest generic name
        # wins for projects the master does not own.
        for row in snapshot.project_resources:
            project_id, project_name = row["project_id"], row["project_name"]
            if project_id and project_name:
                names[project_id] = project_name
        for row in snapshot.project_masters:
            if row["project_name"]:
                names[row["project_id"]] = row["project_name"]
        return names

    def _create_schema(self) -> None:
        assert self._conn is not None
        for stmt in (*_NODE_DDL, *_REL_DDL):
            try:
                self._conn.execute(stmt)
            except Exception as e:
                if "already exists" not in str(e).lower():
                    logger.warning("[InstanceGraph] schema_error | %s", e)

    def _create_batches(self, clause: str, rows: list[dict[str, Any]]) -> None:
        """Bind records in batches and reject any MATCH that lost an endpoint."""
        query = f"UNWIND $rows AS r {clause} RETURN count(*)"
        for start in range(0, len(rows), 512):
            check_cancelled()
            batch = rows[start : start + 512]
            if self._execute_cypher(query, {"rows": batch}) != [[len(batch)]]:
                raise _SchemaDriftError("incomplete graph projection")

    def _load_nodes(self, snapshot: _SourceSnapshot) -> set[tuple[str, str]]:
        names = self._load_project_names(snapshot)
        groups: dict[str, list[dict[str, Any]]] = {label: [] for label in _SCHEMA.nodes}
        for row in snapshot.pod_nodes:
            groups[_TYPE_TO_LABEL["pod"]].append(
                {
                    "pod_id": row["pod_id"],
                    "pod_name": row["pod_name"] or "",
                    "letter_num": row["pod_letter_num"] or "",
                    "approval_date": row["approval_date"] or "",
                    "pod_type": row["pod_type"] or "",
                    "rev_num": int(row["rev_num"] or 0),
                }
            )
        document = _TYPE_TO_LABEL["document"]
        for row in snapshot.document_nodes:
            groups[document].append(
                {k: row[k] or "" for k in _SCHEMA.nodes[document].properties}
            )
        for kind, key in snapshot.entity_nodes:
            label = _TYPE_TO_LABEL[kind]
            values = {_NODE_KEY_COL[label]: key}
            if kind == "project":
                values[_NODE_NAME_COL[label]] = names.get(key, key)
            groups[label].append(values)

        projected = set()
        for label, rows in groups.items():
            spec = _SCHEMA.nodes[label]
            props = ", ".join(f"{k}: r.{k}" for k in spec.properties)
            self._create_batches(f"CREATE (:{label} {{{props}}})", rows)
            for row in rows:
                key = row[spec.key]
                projected.add((label, key))
                if self._backend != "sqlite":
                    name = row[spec.name]
                    self._identities[label, key] = name
                    if alias := normalize_alias(name):
                        self._aliases.setdefault((label, alias), []).append(key)
        for keys in self._aliases.values():
            keys.sort()
        return projected

    def _load_edges(
        self, snapshot: _SourceSnapshot, projected: set[tuple[str, str]]
    ) -> None:
        groups: dict[str, list[dict[str, Any]]] = {}
        for row in snapshot.edges:
            rel = row["rel"]
            rel_def = _SCHEMA.relationships.get(rel)
            if rel_def is None:
                raise _SchemaDriftError(
                    f"kg_edge schema_drift | rel={rel!r} "
                    f"src={row['src_type']}:{row['src_id']} "
                    f"dst={row['dst_type']}:{row['dst_id']} "
                    "unknown relationship"
                )
            expected_src = _SCHEMA.nodes[rel_def.from_label].corpus_type
            expected_dst = _SCHEMA.nodes[rel_def.to_label].corpus_type
            if row["src_type"] != expected_src or row["dst_type"] != expected_dst:
                raise _SchemaDriftError(
                    f"kg_edge schema_drift | rel={rel} "
                    f"src={row['src_type']}:{row['src_id']} "
                    f"dst={row['dst_type']}:{row['dst_id']} "
                    f"expected {expected_src}->{expected_dst}"
                )
            src_label, src_key = rel_def.from_label, _NODE_KEY_COL[rel_def.from_label]
            dst_label, dst_key = rel_def.to_label, _NODE_KEY_COL[rel_def.to_label]
            for label, key, node_id, side in (
                (src_label, src_key, row["src_id"], "src"),
                (dst_label, dst_key, row["dst_id"], "dst"),
            ):
                if (label, node_id) not in projected:
                    raise _SchemaDriftError(
                        f"kg_edge schema_drift | rel={rel} "
                        f"{side}={row[f'{side}_type']}:{node_id} "
                        f"missing projected node {label} ({key})"
                    )
            groups.setdefault(rel, []).append(
                {k: row[k] for k in ("src_id", "dst_id", *rel_def.properties)}
            )

        for rel, batch in groups.items():
            spec = _SCHEMA.relationships[rel]
            src, dst = spec.from_label, spec.to_label
            props = ", ".join(f"{k}: r.{k}" for k in spec.properties)
            self._create_batches(
                f"MATCH (a:{src} {{{_NODE_KEY_COL[src]}: r.src_id}}), "
                f"(b:{dst} {{{_NODE_KEY_COL[dst]}: r.dst_id}}) "
                f"CREATE (a)-[:{rel} {{{props}}}]->(b)",
                batch,
            )

    def _execute_cypher(
        self, cypher: str, parameters: dict[str, Any] | None = None
    ) -> list[list[Any]]:
        """Execute a Cypher query and return result rows.

        Wraps LadybugDB's result iteration API which differs from
        the type stubs (uses has_next/get_next at runtime).
        """
        assert self._conn is not None
        result = self._conn.execute(cypher, parameters)
        rows: list[list[Any]] = []
        while result.has_next():  # type: ignore[union-attr]
            rows.append(result.get_next())  # type: ignore[union-attr]
        return rows

    # -- public API -----------------------------------------------------
    #
    # Each public access is one lifecycle section: the committed marker check,
    # any rebuild, and the execution happen under the same reentrant lock, so an
    # automatic invalidation cannot close a Ladybug connection while another
    # thread is executing on it.

    def is_available(self) -> bool:
        with self._lifecycle_lock:
            self._ensure_built()
            return self._available

    def find(
        self,
        text: str,
        top_k: int = 5,
        entity_type: str | None = None,
    ) -> list[dict[str, Any]]:
        if type(top_k) is not int or not 0 < top_k < 2**63:
            return []
        with self._lifecycle_lock:
            self._ensure_built()
            if not self._available:
                return []
            return self._dispatch("find", self._find, text, top_k, entity_type)

    def _dispatch(self, operation, fn, *args):
        result = fn(self._backend == "sqlite", *args)
        if self._backend == "shadow" and self._sql_search is not None:
            try:
                reason = compare(operation, result, fn(True, *args))
                if reason:
                    logger.warning(
                        "graph_shadow mismatch operation=%s reason=%s",
                        operation,
                        reason,
                    )
                else:
                    logger.debug("graph_shadow match operation=%s", operation)
            except Exception as exc:
                logger.warning(
                    "graph_shadow failure operation=%s reason=%s",
                    operation,
                    type(exc).__name__,
                )
        return result

    def _prefer_identities(
        self, table: str, text: str, top_k: int, rows: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Keep exact names even when BM25 put them outside the candidate window."""
        spec = _SCHEMA.nodes[table]
        key = text.strip()
        alias = query_alias(text)
        matches = dict.fromkeys(self._aliases.get((table, alias), [])[:top_k], 1)
        if (table, key) in self._identities:
            matches[key] = 0
        return [
            {
                spec.key: key,
                spec.name: self._identities[table, key],
                "score": 2.0 - tier,
                "_tier": tier,
            }
            for key, tier in matches.items()
        ] + [row for row in rows if row[spec.key] not in matches]

    def _find(self, sql: bool, text: str, top_k: int, entity_type: str | None):
        search = self._sql_search if sql else self._search
        assert search is not None
        all_results: list[dict[str, Any]] = []
        for table in _SEARCH_INDEXES:
            # Filter before top_k so higher-priority types cannot hide a match.
            if entity_type is not None and entity_type != _LABEL_TO_TYPE[table]:
                continue
            try:
                rows = search.find(table, text, top_k)
            except Exception as e:
                logger.warning(
                    "[InstanceGraph] find_error | table=%s error=%s",
                    table,
                    type(e).__name__,
                )
                rows = []
            if not sql:
                rows = self._prefer_identities(table, text, top_k, rows)
            for row in rows:
                tier = row.get("_tier", 2)
                score = row["score"]
                # Fields and working areas use names as keys, not opaque IDs.
                if tier == 0 and _NODE_KEY_COL[table] == _NODE_NAME_COL[table]:
                    tier = 1
                    score = 1.0
                all_results.append(
                    {
                        "entity_type": _LABEL_TO_TYPE[table],
                        "entity_id": row[_NODE_KEY_COL[table]],
                        "name": row[_NODE_NAME_COL[table]],
                        "score": score,
                        "_tier": tier,
                    }
                )
        # Opaque IDs allow selection after disambiguation. For discovery,
        # preserve cross-type priority and rank full names before BM25 hits
        # within each type. Raw scores are only comparable within an index.
        all_results.sort(
            key=lambda r: (
                r["_tier"] != 0,
                _TYPE_PRIORITY.get(r["entity_type"], 99),
                r["_tier"],
                -r["score"],
                r["entity_id"],
            )
        )
        for hit in all_results:
            del hit["_tier"]
        return all_results[:top_k]

    def neighbors(
        self, entity_type: str, entity_id: str
    ) -> dict[str, list[dict[str, Any]]]:
        with self._lifecycle_lock:
            self._ensure_built()
            if not self._available:
                return {}
            return self._dispatch("neighbors", self._neighbors, entity_type, entity_id)

    def _neighbors(self, sql: bool, entity_type: str, entity_id: str):
        if sql:
            groups = {}
            for edge in self._adjacent(
                True, entity_type, entity_id, "both", None, None
            ):
                rel = edge["rel"]
                item = {
                    k: edge[k]
                    for k in (
                        "entity_type",
                        "entity_id",
                        "name",
                        "confidence",
                        "method",
                        "direction",
                    )
                }
                if not _REL_MAP[rel][4]:
                    item.update(confidence=None, method=None)
                groups.setdefault(rel, []).append(item)
            return groups
        result: dict[str, list[dict[str, Any]]] = {}
        if not self._available:
            return result
        label = _TYPE_TO_LABEL.get(entity_type)
        if label is None:
            return result
        key_col = _NODE_KEY_COL[label]

        for rel, (
            src_label,
            src_key,
            dst_label,
            dst_key,
            has_props,
        ) in _REL_MAP.items():
            items: list[dict[str, Any]] = []
            directions: list[tuple[str, str, str, str]] = []
            # Check both directions independently: self-referential rel
            # types (e.g. REVISES, POD->POD) have src_label == dst_label,
            # so an if/elif would miss one direction.
            if src_label == label:
                directions.append((dst_label, dst_key, "outbound", ""))
            if dst_label == label:
                directions.append((src_label, src_key, "inbound", ""))

            for other_label, other_key, direction, _ in directions:
                if direction == "outbound":
                    cols = [f"b.{other_key}", f"b.{_NODE_NAME_COL[other_label]}"]
                    if has_props:
                        cols += ["r.confidence", "r.method"]
                    cypher = (
                        f"MATCH (a:{label} {{{key_col}: $entity_id}})"
                        f"-[r:{rel}]->(b:{other_label}) "
                        f"RETURN {', '.join(cols)}"
                    )
                else:
                    cols = [f"a.{other_key}", f"a.{_NODE_NAME_COL[other_label]}"]
                    if has_props:
                        cols += ["r.confidence", "r.method"]
                    cypher = (
                        f"MATCH (a:{other_label})-[r:{rel}]->"
                        f"(b:{label} {{{key_col}: $entity_id}}) "
                        f"RETURN {', '.join(cols)}"
                    )

                try:
                    rows = self._execute_cypher(cypher, {"entity_id": entity_id})
                except Exception as e:
                    logger.warning(
                        "[InstanceGraph] neighbors_error | rel=%s error=%s",
                        rel,
                        type(e).__name__,
                    )
                    continue
                # Match the SQLite ORDER BY for each orientation. The engine's
                # edge insertion order is not a stable part of the public API.
                for row in sorted(rows, key=lambda r: r[0]):
                    item: dict[str, Any] = {
                        "entity_type": _LABEL_TO_TYPE[other_label],
                        "entity_id": row[0],
                        "name": row[1],
                        "confidence": row[2] if has_props else None,
                        "method": row[3] if has_props else None,
                        "direction": direction,
                    }
                    items.append(item)
            if items:
                result[rel] = items
        return result

    def _adjacent(
        self,
        sql: bool,
        kind: str,
        node_id: str,
        direction: str,
        relations,
        cap: int | None,
    ) -> Iterator[dict[str, Any]]:
        """Yield deterministic one-hop pages, keeping the stored orientation."""
        check_cancelled()
        for rel, (src, sk, dst, dk, _) in _REL_MAP.items():
            if relations is not None and rel not in relations:
                continue
            for side, label, other, other_key in (
                ("outbound", src, dst, dk),
                ("inbound", dst, src, sk),
            ):
                if direction not in ("both", side) or _LABEL_TO_TYPE[label] != kind:
                    continue
                out = side == "outbound"
                if sql:
                    assert self._sql is not None
                    here, there = ("src", "dst") if out else ("dst", "src")
                    rows = self._sql.execute(
                        f"SELECT e.{there}_id,n.name,e.valid_from,e.valid_to,"
                        "e.properties_json "
                        f"FROM edges e JOIN nodes n ON n.id=e.{there}_id AND n.label=? "
                        f"WHERE e.{here}_type=? AND e.{here}_id=? AND e.rel=? "
                        f"AND e.{there}_type=? ORDER BY e.{there}_id LIMIT ?",
                        (other, kind, node_id, rel, _LABEL_TO_TYPE[other], cap or -1),
                    )
                else:
                    a, b = ("a", "b") if out else ("b", "a")
                    statement = (
                        f"MATCH (a:{src})-[r:{rel}]->(b:{dst}) "
                        f"WHERE {a}.{sk if out else dk}=$id "
                        f"RETURN {b}.{other_key} AS target_id,"
                        f"{b}.{_NODE_NAME_COL[other]},"
                        "r.valid_from,r.valid_to,r.properties_json ORDER BY target_id"
                    )
                    rows = self._execute_cypher(
                        statement + (f" LIMIT {cap}" if cap else ""), {"id": node_id}
                    )
                for target, name, start, end, props in rows:
                    key = (
                        _LABEL_TO_TYPE[src],
                        node_id if out else target,
                        rel,
                        _LABEL_TO_TYPE[dst],
                        target if out else node_id,
                    )
                    projected = self._edges[key]
                    # A supporting interval may override the compatibility
                    # row below. Compare the engine projection as well, so
                    # evidence selection cannot conceal lost edge properties.
                    if self._backend == "shadow":
                        for field, value in zip(
                            _REQUIRED_TEMPORAL_PROPS, (start, end, props), strict=True
                        ):
                            if projected[field] != value:
                                logger.warning(
                                    "graph_shadow projection mismatch "
                                    "engine=%s field=%s",
                                    "sqlite" if sql else "ladybug",
                                    field,
                                )
                    yield {
                        **projected,
                        "direction": side,
                        "name": name,
                        "entity_type": _LABEL_TO_TYPE[other],
                        "entity_id": target,
                        "valid_from": start,
                        "valid_to": end,
                        "properties_json": props,
                        "supports": self._supports.get(key, ()),
                    }

    def traverse(
        self,
        entity_type: str,
        entity_id: str,
        *,
        direction: str = "both",
        as_of: str | None = None,
        relation_types: Sequence[str] | None = None,
        depth: int = 1,
        limit: int = 100,
    ) -> dict[str, Any]:
        """Breadth-first simple paths. Historical intervals are half-open."""
        request = validate_request(
            direction, as_of, relation_types, depth, limit, _REL_MAP
        )
        with self._lifecycle_lock:
            self._ensure_built()
            if not self._available:
                return {
                    "paths": [],
                    "sources": [],
                    "status": self._status,
                    "truncated": False,
                }
            return self._dispatch(
                "traverse", self._walk, entity_type, entity_id, request
            )

    def _walk(self, sql, entity_type, entity_id, request):
        return walk(self._adjacent, sql, self._dates, entity_type, entity_id, request)

    def query(self, cypher: str) -> list[dict[str, Any]]:
        _validate_read_only(cypher)
        with self._lifecycle_lock:
            self._ensure_built()
            if not self._available:
                return []
            # Raw Cypher is a legacy escape hatch. Only an explicit query
            # incurs this optional projection when SQLite serves traversal.
            if self._conn is None and self._cypher_snapshot is not None:
                try:
                    self._project_ladybug(self._cypher_snapshot)
                except Exception as exc:
                    self._close_ladybug()
                    logger.warning("Cypher unavailable | reason=%s", type(exc).__name__)
                    return []
                except BaseException:
                    self._close_ladybug()
                    raise
                if self._read_committed_markers() != self._build_markers:
                    self.close()
                    return []
                self._cypher_snapshot = None
            assert self._conn is not None
            try:
                raw = self._conn.execute(cypher)
                columns: list[str] = raw.get_column_names()  # type: ignore[union-attr]
                rows: list[list[Any]] = []
                while raw.has_next():  # type: ignore[union-attr]
                    rows.append(raw.get_next())  # type: ignore[union-attr]
            except Exception as e:
                logger.warning(
                    "[InstanceGraph] query_error | error=%s", type(e).__name__
                )
                return []
            return [dict(zip(columns, row, strict=True)) for row in rows]


def get_instance_graph() -> InstanceGraphManager:
    """Module-level singleton for production (no-arg) use."""
    return InstanceGraphManager()
