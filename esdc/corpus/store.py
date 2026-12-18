"""Corpus store: SQLite source of truth + DuckDB derived mirror.

``documents`` (one row per source file, full markdown + metadata) lives
in the operational SQLite db (``esdc.sqlite``) — the source of truth for
everything a human writes or corrects. DuckDB holds derived data only:
``document_chunks`` (chunk + embedding, HNSW/FTS indexed), the 1-row
``corpus_meta``, and mirrors of ``documents`` plus the POD registry,
rebuilt wholesale by ``refresh_mirror()``.

Read-path routing rule — split by purpose, not by read/write:

* **Serving reads** (answering a user or agent: search, get_document,
  list_documents, find_doc_ids) run against DuckDB. They tolerate the
  refresh window. Optional search locations are separately checked against
  SQLite before being supplied as evidence.
* **Deciding reads** (whose result determines a mutation: document_exists
  for ingest dedupe, fingerprint_rows, get_document_by_hash) run against
  SQLite. A stale answer here would re-ingest or double-delete.
* **Truth-backed reads** (not deciding a mutation, but writing to disk
  what a user diffs: get_document_by_id, used by export's content
  fetch) also run against SQLite -- a stale mirror read here would
  overwrite a sidecar with wrong content.

Mutations write the SQLite truth; the DuckDB side is rebuilt by
``refresh_mirror()`` at the end of each batch (commit, learn, portal
save, ``esdc corpus sync``). There is no row-by-row mirroring and so no
drift to reconcile.

Incremental by design: dedupe on ``file_hash``, DELETE never DROP on
user data — the one exception is ``set_meta`` recreating
``document_chunks`` when the embedding dimension changes, since chunks
are derived data reproducible from ``documents.markdown``.

Uses DuckDB VSS/FTS for HNSW, cosine distance and BM25, with an RRF merge.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import math
import sqlite3
import threading
from collections import OrderedDict
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

import duckdb

from esdc import data_cache, embedders
from esdc.configs import Config
from esdc.corpus import chunk_spans, citations, document_index
from esdc.corpus.chunker import Chunk
from esdc.dbmanager import get_duckdb_connection, load_duckdb_extension
from esdc.embedders import MODEL_ID

if TYPE_CHECKING:
    from esdc.corpus.mirror import MirrorReport

logger = logging.getLogger(__name__)


class CorpusNotReadyError(ValueError):
    """Raised by ``CorpusStore.validate_readiness`` when a read cannot run.

    A ``ValueError`` subclass so callers that already translate readiness
    into a ``not_available`` envelope keep working, while serving call sites
    can tell an expected readiness failure from an unrelated query defect
    (which must keep its ``error`` envelope).
    """


# Qwen3-Embedding's documented task instruction for query-side embedding
# (corpus.query_instruct). Chunks/documents are never prefixed — only
# CorpusStore._embed_query uses this, and only for the query side.
_QUERY_INSTRUCT = (
    "Given a search query, retrieve relevant passages from a corpus of "
    "Indonesian oil and gas regulatory documents and correspondence"
)

# Pre-refactor Ollama wire tag that some corpora still pin in corpus_meta.
# Same weights / same cosine space as MODEL_ID (qwen3-embedding-0.6b-q8_0);
# keep this literal frozen — it names a historical pin, not the live tag.
LEGACY_OLLAMA_MODEL = "qwen3-embedding:0.6b"

_SQLITE_DOC_DDL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    file_name TEXT NOT NULL,
    file_path TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    doc_type TEXT,
    doc_topic TEXT,
    doc_number TEXT,
    doc_date TEXT,
    subject TEXT,
    sender TEXT,
    recipient TEXT,
    doc_level TEXT,
    wk_name TEXT,
    field_name TEXT,
    project_name TEXT,
    pod_name TEXT,
    suggested_pod_ids TEXT,
    raw_entities TEXT,
    metadata TEXT,
    markdown TEXT NOT NULL,
    extraction_method TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    page_count INTEGER,
    ingested_at TEXT DEFAULT (datetime('now'))
)
"""


def _to_json(val: Any) -> str | None:
    """Serialize a value to JSON string, or None if val is None."""
    return json.dumps(val) if val is not None else None


def _parse_json_fields(doc: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    """Parse JSON-string fields in place; leave unparseable values as-is."""
    for key in keys:
        if isinstance(doc.get(key), str):
            with contextlib.suppress(json.JSONDecodeError, TypeError):
                doc[key] = json.loads(doc[key])
    return doc


def _header_matches(embed_text: str, prefix: str) -> bool:
    """True when embed_text's header segment was built from this prefix.

    build_embed_text joins prefix and section with ' | ' and separates the
    header from the body with a blank line, so the header is either the
    prefix exactly or the prefix followed by ' | <section>'.

    Comparing the whole segment rather than embed_text.startswith(prefix)
    is what catches a name SHORTENED to a prefix of itself: renaming a
    field 'Duri' -> 'Dur' leaves the old text still starting with the new
    prefix, and a startswith check would report that document as current
    forever.
    """
    header = embed_text.split("\n\n", 1)[0]
    return header == prefix or header.startswith(prefix + " | ")


def _trim_snippet(text: str | None, query: str | None, width: int = 300) -> str | None:
    """Match-centred excerpt of a chunk, trimmed to ``width`` chars.

    _aggregate_keyword/_aggregate_semantic pick the snippet via
    ``arg_max(chunk_text, ...)``, which hands back the ENTIRE matching
    chunk (up to the chunker's ~3000-char cap) — measured at 89% of a
    50-document `list` payload on the live corpus. Trimming here, at the
    single point aggregate() assembles `documents`, is one place to get
    it right rather than duplicating the logic in both aggregate
    functions, and it only runs over the page actually returned (<=
    `limit` documents) rather than every match in the corpus.

    Centers the excerpt on the first occurrence of the query's first
    term so the returned text actually shows why the document matched,
    instead of an arbitrary chunk-start slice. `query=None` (the
    metadata-only path) has no term to center on, so a leading excerpt is
    used instead. Ellipses mark whichever side was cut, so the excerpt is
    never mistaken for the full chunk.
    """
    if text is None:
        return None
    if len(text) <= width:
        return text

    idx = 0
    if query:
        terms = [t for t in query.split() if t]
        if terms:
            pos = text.lower().find(terms[0].lower())
            if pos != -1:
                idx = pos

    half = width // 2
    start = max(0, idx - half)
    end = min(len(text), start + width)
    start = max(0, end - width)

    excerpt = text[start:end]
    if start > 0:
        excerpt = "..." + excerpt
    if end < len(text):
        excerpt = excerpt + "..."
    return excerpt


# Columns on `documents` that may be filtered by exact match in search().
_EXACT_FILTER_COLUMNS = ("doc_type", "doc_level")
# Columns on `documents` that store JSON arrays; filtered via case-insensitive
# substring match over each array element (json_each + ILIKE).
_JSON_ARRAY_FILTER_COLUMNS = (
    "wk_name",
    "field_name",
    "project_name",
    "doc_topic",
    "pod_name",
)
# Free-text columns filtered by case-insensitive substring. These hold long
# institutional strings -- a sender reads
# "PERTAMINA BADAN PEMBINAAN PENGUSAHAAN KONTRAKTOR ASING..." -- so exact
# match would never hit and only a substring is usable. Interpolated into
# SQL by name, so this tuple is the allowlist: never add a caller-supplied
# column here.
_TEXT_FILTER_COLUMNS = ("sender", "recipient", "subject", "doc_number")

# Full row shape for `documents`, shared by get_document (DuckDB mirror),
# get_document_by_id, and get_document_by_hash (both SQLite truth) so the
# three never drift apart. Order matters only for the DuckDB reader's
# zip-based dict construction; the SQLite readers key off column name via
# sqlite3.Row and would tolerate reordering, but keep them in lockstep.
_DOC_COLUMNS = (
    "doc_id",
    "file_name",
    "file_path",
    "file_hash",
    "doc_type",
    "doc_topic",
    "doc_number",
    "doc_date",
    "subject",
    "sender",
    "recipient",
    "doc_level",
    "wk_name",
    "field_name",
    "project_name",
    "pod_name",
    "suggested_pod_ids",
    "raw_entities",
    "metadata",
    "markdown",
    "extraction_method",
    "embedding_model",
    "page_count",
    "ingested_at",
)
# Columns within _DOC_COLUMNS that hold JSON-encoded values and must be
# parsed back to Python lists/dicts before a row is returned to a caller.
_DOC_JSON_FIELDS = (
    "doc_topic",
    "wk_name",
    "field_name",
    "project_name",
    "pod_name",
    "suggested_pod_ids",
    "raw_entities",
    "metadata",
)

# Required schema per serving operation. Kept operation-specific so a pure
# document lookup or metadata/keyword aggregate never acquires the chunk or
# embedding dependency that only vector search actually consumes.
#
# document read (get_document) selects the full documents row, including the
# metadata/embedding bookkeeping columns; it does not touch chunks at all.
_DOC_READ_REQUIRED = frozenset(_DOC_COLUMNS)
# search/aggregate join and filter on these documents columns and hydrate the
# document metadata block for the result payload.
_DOC_FILTER_REQUIRED = frozenset(
    (
        "doc_id",
        "file_name",
        "doc_type",
        "doc_level",
        "doc_topic",
        "doc_date",
        "subject",
        "wk_name",
        "field_name",
        "project_name",
        "pod_name",
        "sender",
        "recipient",
        "doc_number",
    )
)
# Exact keyword counts only need body text and the IDs used for a list page.
_CHUNK_KEYWORD_REQUIRED = frozenset(("chunk_id", "doc_id", "chunk_text"))
_CHUNK_VECTOR_REQUIRED = _CHUNK_KEYWORD_REQUIRED | {
    "section",
    "embed_text",
    "embedding",
}
# `corpus list` projects these documents columns and LEFT JOINs chunks only to
# count them, so it needs the join key and the counted column -- no
# embed_text/embedding/section dependency. Deliberately not
# _DOC_FILTER_REQUIRED: that set also carries sender/recipient/doc_number,
# which list never reads, so reusing it would reject a schema that is
# sufficient for listing.
_DOC_LIST_REQUIRED = frozenset(
    (
        "doc_id",
        "file_name",
        "doc_type",
        "doc_topic",
        "doc_date",
        "subject",
        "doc_level",
        "wk_name",
        "field_name",
        "project_name",
        "pod_name",
        "suggested_pod_ids",
        "extraction_method",
        "page_count",
        "ingested_at",
    )
)
_CHUNK_LIST_REQUIRED = frozenset(("chunk_id", "doc_id"))
# Vector search and semantic/hybrid aggregates read corpus_meta.dim to size the
# query vector; validate the table/column exists before SELECTing it so a
# missing meta table is an actionable readiness failure, not a CatalogException.
_META_REQUIRED = frozenset(("dim",))

# Successful checks only, scoped to a read-only database revision and the
# operation's requirements. Stores close after each tool call; the memo must
# never keep a connection (or its file lock) alive.
_ready: OrderedDict[tuple[str, str], None] = OrderedDict()
_ready_lock = threading.Lock()


class CorpusStore:
    """DuckDB store for ingested corpus documents and chunk embeddings."""

    DOC_TABLE = "documents"
    CHUNK_TABLE = "document_chunks"
    META_TABLE = "corpus_meta"
    # meta table -> the vector table its probe certifies. The gate needs to know which
    # index a probe is protecting, because a probe can only be seeded for a space that
    # is still empty.
    _VECTOR_TABLES = {META_TABLE: CHUNK_TABLE}
    # Full re-embeds write here first; nothing is published unless every document
    # succeeds, so a failed run cannot leave two vector spaces in one index.
    STAGING_TABLE = "document_chunks_reembed"

    def __init__(
        self,
        db_path: Path | None = None,
        embedder: Any | None = None,
        sqlite_path: Path | None = None,
        *,
        read_only: bool = True,
    ) -> None:
        """Initialize with lazy DuckDB/SQLite connections and an embedder.

        Args:
            db_path: DuckDB file path. Defaults to Config.get_db_file().
            embedder: Object with generate_embedding/generate_embeddings_batch
                and a `.model` attribute. Defaults to the client for the
                configured HTTP embedding service (esdc.embedders.get_embedder),
                resolved on the first operation that asks for a vector, so
                corpus commit/search needs a reachable service.
            sqlite_path: Operational SQLite db holding the documents
                source of truth. Defaults to the shared esdc.sqlite.
            read_only: Open the database in read-only mode. Defaults to
                True; genuine writers must opt in with ``read_only=False``.
        """
        if db_path is None:
            db_path = Config.get_db_file()
        self._db_path = Path(db_path)
        self._read_only = read_only
        self._conn: duckdb.DuckDBPyConnection | None = None
        self._reader_revision: str | None = None
        self._sqlite_path = Path(sqlite_path) if sqlite_path is not None else None
        self._sconn: sqlite3.Connection | None = None

        # Resolved on the first operation that actually asks for a vector, not here:
        # a store opened for a document lookup owns no client until it needs one.
        self._embedder = embedder
        self._injected = embedder is not None
        self._resolved_signature: tuple | None = None

    @staticmethod
    def _navigation_enabled():
        return Config.get_iris_config().get("document_navigation", True)

    @property
    def embedder(self) -> Any:
        """The client this store embeds with, resolved through the factory.

        An injected client is kept as it is (tests inject one). A store that resolved
        its own client re-resolves when the effective config changes, because the
        client it holds was built for a config that no longer applies.
        """
        if self._injected:
            return self._embedder

        signature = embedders.config_signature()
        if self._embedder is None or signature != self._resolved_signature:
            self._embedder = embedders.get_embedder()
            self._resolved_signature = signature
        return self._embedder

    def _space_key(self, conn: Any, table: str) -> tuple[Any, ...]:
        """What a validation is memoized under: config, file, table, pin, dim, probe."""
        return embedders.probe_memo_key(conn, table, self._db_path)

    def _probe_gate(self, table: str, *, allow_seed: bool) -> dict[str, Any] | None:
        """Cached probe validation for one vector space. None when it can be honoured.

        The memo is process-level and keyed by the effective config plus the facts
        the check was computed from — the DB file's inode, the metadata table, the
        pin, dimension and probe read from that row — and the client identity. A chat
        turn builds a fresh store per tool call, so a per-instance cache would pay one
        probe request per query. A write may seed the pin when the index is still
        empty. A query never writes the pin, and an index that already holds
        vectors cannot be certified by a probe from a service the pin does not
        name.

        The entry is recorded as the state stands after a successful check, so a seed
        records its own post-seed key and the next operation hits the memo instead of
        asking the service again.
        """
        conn = self._get_connection()
        client = self.embedder
        key = self._space_key(conn, table)
        if embedders.probe_is_verified(key, client):
            return None

        status = embedders.probe_status(
            conn, table, client, vector_table=self._VECTOR_TABLES.get(table)
        )
        if status["status"] == "match":
            embedders.remember_probe_verified(key, client)
            return None

        if status["status"] == "unverified":
            if allow_seed and not self._read_only and status["stored_model"]:
                probe = json.dumps(client.generate_embedding(embedders.PROBE_TEXT))
                conn.execute(f"UPDATE {table} SET probe_vec = ?", [probe])
                embedders.remember_probe_verified(self._space_key(conn, table), client)
            return None

        return status

    def _require_probe(self, table: str) -> None:
        """Refuse a write against a space this client cannot prove it shares."""
        status = self._probe_gate(table, allow_seed=True)
        if status is not None:
            raise ValueError(status["message"])

    def _require_complete_batch(
        self, texts: list[str], vectors: list[list[float]]
    ) -> None:
        """Reject a partial answer before anything is written from it.

        A truncated response cannot be paired with its texts, so writing whatever
        fraction arrived would mix texts and vectors in the index. The whole batch is
        refused instead.
        """
        if len(vectors) != len(texts):
            raise ValueError(
                f"[Corpus] the service returned a partial batch: {len(vectors)} "
                f"vectors for {len(texts)} texts. Nothing is written from a batch "
                "whose texts and vectors cannot be paired."
            )

    def _get_connection(self) -> duckdb.DuckDBPyConnection:
        """Open with VSS; load FTS only for token search or index construction."""
        if self._conn is not None:
            try:
                # Check the native handle without issuing a query in each
                # vector, keyword and hydration helper.
                self._conn.query_progress()
            except duckdb.ConnectionException:
                logger.info("[Corpus] stale connection detected, reconnecting")
                with contextlib.suppress(Exception):
                    self._conn.close()
                self._conn = None

        if self._conn is None:
            if self._read_only:
                self._reader_revision = data_cache.data_revision(self._db_path)
            else:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = get_duckdb_connection(self._db_path, read_only=self._read_only)
            try:
                if not self._read_only:
                    # HNSW persistence is a writer-side index setting; a
                    # reader only needs the VSS extension loaded (above) to
                    # open a database containing HNSW indexes.
                    conn.execute("SET hnsw_enable_experimental_persistence = true")
            except BaseException:
                with contextlib.suppress(Exception):
                    conn.close()
                raise
            self._conn = conn
            logger.debug("[Corpus] DuckDB connection established with VSS")
        return self._conn

    def _open_readonly_sqlite(self) -> sqlite3.Connection:
        """Open the SQLite truth read-only, without schema creation/migration.

        A reader must not create the file, its parent directory, or run the
        `CREATE`/`ALTER`/`commit` sequence `get_sqlite_connection` performs.
        """
        path = self._resolved_sqlite_path()
        # Percent-encode the path: sqlite URI parsing would otherwise treat a
        # '?' or '#' inside the filename as the start of the query/fragment,
        # silently reading the wrong file.
        conn = sqlite3.connect(f"file:{quote(path.as_posix())}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def _get_sqlite(self) -> sqlite3.Connection:
        """Get or create the SQLite connection holding the documents table."""
        if self._sconn is not None:
            try:
                # sqlite3 checks that the handle is open on attribute access.
                _ = self._sconn.in_transaction
            except sqlite3.ProgrammingError:
                with contextlib.suppress(Exception):
                    self._sconn.close()
                self._sconn = None
        if self._sconn is None:
            # Keep invalidation and mirror refresh bound to the opened file.
            self._sqlite_path = self._resolved_sqlite_path()
            if self._read_only:
                self._sconn = self._open_readonly_sqlite()
                return self._sconn

            from esdc.pod_registry.store import get_sqlite_writer_connection

            self._sconn = get_sqlite_writer_connection(self._sqlite_path)
            self._sconn.execute(_SQLITE_DOC_DDL)
            for col in (
                "pod_name",
                "suggested_pod_ids",
                "raw_entities",
                "metadata",
            ):
                with contextlib.suppress(sqlite3.OperationalError):
                    self._sconn.execute(f"ALTER TABLE documents ADD COLUMN {col} TEXT")
            # ingested_at's DDL default (`DEFAULT (datetime('now'))`) is a
            # non-constant expression -- SQLite's ADD COLUMN only accepts a
            # constant default, so self-heal without one rather than
            # raising. Rows added before this migration simply have a NULL
            # ingested_at, which TRY_CAST in the mirror already tolerates.
            with contextlib.suppress(sqlite3.OperationalError):
                self._sconn.execute("ALTER TABLE documents ADD COLUMN ingested_at TEXT")
            self._sconn.commit()
            data_cache.bump_data_revision(self._sqlite_path)
        return self._sconn

    def ensure_tables(self, validate_model: bool = False) -> None:
        """Create documents/document_chunks/corpus_meta tables if missing.

        Detects the embedding dimension from the configured embedder and
        pins it (with the model name) in corpus_meta. If corpus_meta
        already holds a different model/dim, raises ValueError instructing
        the user to run `esdc corpus reembed`.

        When ``validate_model=False`` (default), skips the embedder probe
        if tables already exist so read-only commands like ``corpus list``
        work without loading the embedding model. Pass ``validate_model=True`` from
        write paths (commit, reembed) to detect model mismatches.
        """
        self._require_writable()
        conn = self._get_connection()
        try:
            self._ensure_tables(conn, validate_model)
        finally:
            # Schema migrations, entity repairs and probe seeding autocommit.
            # Even a later pin mismatch can leave a committed schema change.
            data_cache.bump_data_revision(self._db_path)

    def _ensure_tables(
        self, conn: duckdb.DuckDBPyConnection, validate_model: bool
    ) -> None:
        # Check if all tables already exist
        row = conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables "
            "WHERE table_name IN (?, ?, ?)",
            [self.DOC_TABLE, self.CHUNK_TABLE, self.META_TABLE],
        ).fetchone()
        tables_exist = row is not None and row[0] == 3

        existing = None
        if tables_exist:
            existing = conn.execute(
                f"SELECT embedding_model, dim FROM {self.META_TABLE} LIMIT 1"
            ).fetchone()

        if existing is not None and not validate_model:
            model, dim = existing
            logger.debug("[Corpus] tables exist, dim=%d from corpus_meta", dim)
        else:
            logger.info("[Corpus] detecting embedding dimension from model")
            test_embedding = self.embedder.generate_embedding("test")
            dim = len(test_embedding)
            model = self.embedder.model

        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.DOC_TABLE} (
                doc_id VARCHAR PRIMARY KEY,
                file_name VARCHAR NOT NULL,
                file_path VARCHAR NOT NULL,
                file_hash VARCHAR NOT NULL UNIQUE,
                doc_type VARCHAR,
                doc_topic JSON,
                doc_number VARCHAR,
                doc_date DATE,
                subject TEXT,
                sender VARCHAR,
                recipient VARCHAR,
                doc_level VARCHAR,
                wk_name JSON,
                field_name JSON,
                project_name JSON,
                pod_name JSON,
                suggested_pod_ids JSON,
                raw_entities JSON,
                metadata JSON,
                markdown TEXT NOT NULL,
                extraction_method VARCHAR NOT NULL,
                embedding_model VARCHAR NOT NULL,
                page_count INTEGER,
                ingested_at TIMESTAMP DEFAULT current_timestamp
            )
        """)
        # documents predating the doc_topic split (Task 4) won't have this
        # column — CREATE TABLE IF NOT EXISTS above is a no-op for them, so
        # add it explicitly. Idempotent: a no-op once the column exists.
        conn.execute(
            f"ALTER TABLE {self.DOC_TABLE} ADD COLUMN IF NOT EXISTS doc_topic JSON"
        )
        for col in ("pod_name", "suggested_pod_ids"):
            conn.execute(
                f"ALTER TABLE {self.DOC_TABLE} ADD COLUMN IF NOT EXISTS {col} JSON"
            )
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.CHUNK_TABLE} (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                chunk_index INTEGER NOT NULL,
                section VARCHAR,
                chunk_text TEXT NOT NULL,
                embed_text TEXT,
                embedding FLOAT[{dim}]
            )
        """)
        conn.execute(
            f"ALTER TABLE {self.CHUNK_TABLE} ADD COLUMN IF NOT EXISTS embed_text TEXT"
        )
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {self.META_TABLE} (
                embedding_model VARCHAR NOT NULL,
                dim INTEGER NOT NULL
            )
        """)
        # probe_vec added after corpus_meta shipped; ALTER keeps existing
        # corpora intact (same approach as embed_text / doc_topic).
        conn.execute(
            f"ALTER TABLE {self.META_TABLE} ADD COLUMN IF NOT EXISTS probe_vec JSON"
        )

        if not tables_exist:
            # A partially initialized corpus may already have a pin.
            existing = conn.execute(
                f"SELECT embedding_model, dim FROM {self.META_TABLE} LIMIT 1"
            ).fetchone()
        if existing is None:
            conn.execute(
                f"INSERT INTO {self.META_TABLE} (embedding_model, dim) VALUES (?, ?)",
                [model, dim],
            )
        elif existing[1] == dim and self._is_legacy_pin(existing[0], model):
            self._repin_legacy_model(conn, existing[0], model)
        elif existing[0] != model or existing[1] != dim:
            raise ValueError(
                f"[Corpus] embedding model changed "
                f"(was {existing[0]} dim={existing[1]}, now {model} dim={dim}). "
                f"Existing chunk embeddings are no longer comparable. "
                f"Run `esdc corpus reembed` to rebuild them."
            )

        if validate_model:
            # Write paths only: proves this embedder shares a cosine space
            # with whatever produced the stored vectors. Seeds on first run.
            self._require_probe(self.META_TABLE)

        self._migrate_legacy_entity_columns()
        self._create_document_indexes()
        self._get_sqlite()  # documents source-of-truth table

    def _require_writable(self) -> None:
        if self._read_only:
            raise PermissionError("This operation requires read_only=False")

    @contextlib.contextmanager
    def _write_transaction(self, conn: duckdb.DuckDBPyConnection) -> Iterator[None]:
        """Invalidate serving reads after the DuckDB transaction commits."""
        conn.execute("BEGIN TRANSACTION")
        try:
            yield
            conn.execute("COMMIT")
        except BaseException:
            conn.execute("ROLLBACK")
            raise
        data_cache.bump_data_revision(self._db_path)

    @contextlib.contextmanager
    def _write_truth(self, sconn: sqlite3.Connection) -> Iterator[None]:
        """Publish a separate revision for readers of the SQLite truth."""
        with sconn:
            yield
        data_cache.bump_data_revision(self._resolved_sqlite_path())

    def validate_readiness(self, operation: str = "search") -> None:
        """Validate the DuckDB schema one serving operation will read.

        Schema-only: reads ``information_schema`` and ``corpus_meta`` with
        SELECTs. Never initializes SQLite, creates a file/directory or runs
        DDL. Checks are operation-specific, so a pure document lookup or a
        metadata/keyword aggregate never requires chunks, embeddings or
        corpus_meta. A missing file/table/column/metadata raises
        ``CorpusNotReadyError`` with a maintenance requirement; an
        initialized-but-empty corpus is NOT a readiness failure — the
        operation itself reports "No documents in corpus yet.".

        Args:
            operation: one of ``document``, ``list``, ``search``,
                ``aggregate_metadata``, ``aggregate_keyword``,
                ``aggregate_semantic``, ``aggregate``.
        """
        doc_read = _DOC_READ_REQUIRED
        doc_filter = _DOC_FILTER_REQUIRED
        schemas: dict[str, tuple[dict[str, frozenset[str]], bool]] = {
            "document": ({self.DOC_TABLE: doc_read}, False),
            "list": (
                {
                    self.DOC_TABLE: _DOC_LIST_REQUIRED,
                    self.CHUNK_TABLE: _CHUNK_LIST_REQUIRED,
                },
                False,
            ),
            "search": (
                {self.DOC_TABLE: doc_filter, self.CHUNK_TABLE: _CHUNK_VECTOR_REQUIRED},
                True,
            ),
            "aggregate_metadata": ({self.DOC_TABLE: doc_filter}, False),
            "aggregate_keyword": (
                {self.DOC_TABLE: doc_filter, self.CHUNK_TABLE: _CHUNK_KEYWORD_REQUIRED},
                False,
            ),
            "aggregate_semantic": (
                {self.DOC_TABLE: doc_filter, self.CHUNK_TABLE: _CHUNK_VECTOR_REQUIRED},
                True,
            ),
            "aggregate": (
                {self.DOC_TABLE: doc_filter, self.CHUNK_TABLE: _CHUNK_VECTOR_REQUIRED},
                True,
            ),
        }
        spec = schemas.get(operation)
        if spec is None:
            raise ValueError(f"Unknown readiness operation {operation!r}")

        required, needs_meta = spec
        if needs_meta:
            required = {**required, self.META_TABLE: _META_REQUIRED}
        if not self._db_path.exists():
            raise CorpusNotReadyError(
                "Corpus database is not initialized. Run `esdc corpus commit` "
                "to build it."
            )

        conn = self._get_connection()
        # A reader opened before an atomic replacement can only validate its
        # own catalog. Never share that validation with the replacement.
        key = None
        if self._read_only:
            revision = data_cache.data_revision(self._db_path)
            if revision == self._reader_revision:
                key = (revision, operation)
        if key is not None:
            with _ready_lock:
                if key in _ready:
                    _ready.move_to_end(key)
                    return

        # One catalog scan for just the tables used by this operation.
        placeholders = ", ".join("?" for _ in required)
        rows = conn.execute(
            "SELECT table_name, column_name FROM information_schema.columns "
            "WHERE table_catalog = current_database() "
            "AND table_schema = current_schema() "
            f"AND table_name IN ({placeholders})",
            list(required),
        ).fetchall()
        present: dict[str, set[str]] = {table: set() for table in required}
        for table, column in rows:
            present[table].add(column)
        for table, columns in required.items():
            missing = columns - present[table]
            if missing:
                raise CorpusNotReadyError(
                    f"Corpus schema is out of date ({table} is missing "
                    f"{', '.join(sorted(missing))}). Run `esdc corpus commit` "
                    "to rebuild it."
                )
        if needs_meta:
            meta = conn.execute(f"SELECT dim FROM {self.META_TABLE} LIMIT 1").fetchone()
            if meta is None or not isinstance(meta[0], int) or meta[0] <= 0:
                raise CorpusNotReadyError(
                    "Corpus embedding metadata is missing. Run "
                    "`esdc corpus reembed` to rebuild it."
                )
        if key is not None:
            with _ready_lock:
                _ready[key] = None
                if len(_ready) > 128:
                    _ready.popitem(last=False)

    def _migrate_legacy_entity_columns(self) -> None:
        """Wrap pre-JSON plain-text entity values into JSON arrays.

        Older schemas stored wk_name/field_name/project_name as bare
        VARCHAR ('Rokan'). json_each()/json_contains() raise on non-JSON
        input, so one legacy row would break every filtered search.
        Idempotent: rows already holding valid JSON are untouched.
        """
        self._require_writable()
        conn = self._get_connection()
        for col in _JSON_ARRAY_FILTER_COLUMNS:
            conn.execute(
                f"""
                UPDATE {self.DOC_TABLE}
                SET {col} = to_json([{col}])
                WHERE {col} IS NOT NULL AND NOT json_valid({col})
                """
            )

    def _create_document_indexes(self) -> None:
        """Create B-tree indexes on documents columns used for filtering."""
        self._require_writable()
        conn = self._get_connection()
        doc_indexes = [
            ("idx_doc_doc_type", "doc_type"),
            ("idx_doc_doc_topic", "doc_topic"),
            ("idx_doc_doc_level", "doc_level"),
            ("idx_doc_wk_name", "wk_name"),
            ("idx_doc_field_name", "field_name"),
            ("idx_doc_project_name", "project_name"),
            ("idx_doc_doc_date", "doc_date"),
        ]
        for idx_name, column in doc_indexes:
            try:
                conn.execute(
                    f"CREATE INDEX IF NOT EXISTS {idx_name} "
                    f"ON {self.DOC_TABLE}({column})"
                )
                logger.debug("[Corpus] B-tree index created: %s", idx_name)
            except Exception as e:
                logger.warning("[Corpus] failed to create index %s: %s", idx_name, e)

    def _count(self, table: str) -> int:
        """Return COUNT(*) for a table (0 if the table/row set is empty)."""
        conn = self._get_connection()
        result = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        return result[0] if result else 0

    def document_exists(self, file_hash: str) -> bool:
        """Return True if a document with this file_hash is already stored."""
        sconn = self._get_sqlite()
        result = sconn.execute(
            f"SELECT 1 FROM {self.DOC_TABLE} WHERE file_hash = ? LIMIT 1",
            [file_hash],
        ).fetchone()
        return result is not None

    def fill_blank_entities(
        self, doc_id: str, entities: dict[str, list[str] | None]
    ) -> list[str]:
        """Fill NULL/empty entity columns on an already-committed doc.

        For each column in ``entities`` (``wk_name``/``field_name``/
        ``project_name``): if the stored SQLite value is NULL or an empty
        array AND the given sidecar value is non-empty, write the sidecar
        value (JSON array) to SQLite (truth). The DuckDB mirror picks up
        the change at the next ``refresh_mirror()``, same as any other
        truth write. A stored value that already holds names — including
        one edited through the portal — is left untouched. Returns the
        field names actually filled; doc_id not found -> [].
        """
        self._require_writable()
        if not entities:
            return []
        sconn = self._get_sqlite()
        cols = list(entities.keys())
        row = sconn.execute(
            f"SELECT {', '.join(cols)} FROM {self.DOC_TABLE} WHERE doc_id = ?",
            [doc_id],
        ).fetchone()
        if row is None:
            return []

        updates: dict[str, list[str]] = {}
        for col, current_raw in zip(cols, row, strict=True):
            sidecar_value = entities.get(col)
            if not sidecar_value:
                continue
            current = json.loads(current_raw) if current_raw else None
            if current:
                continue
            updates[col] = sidecar_value

        if not updates:
            return []

        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = [_to_json(v) for v in updates.values()]
        with self._write_truth(sconn):
            sconn.execute(
                f"UPDATE {self.DOC_TABLE} SET {set_clause} WHERE doc_id = ?",
                (*values, doc_id),
            )

        return list(updates.keys())

    def _doc_row_values(self, doc: dict[str, Any]) -> list[Any]:
        return [
            doc["doc_id"],
            doc["file_name"],
            doc["file_path"],
            doc["file_hash"],
            doc.get("doc_type"),
            _to_json(doc.get("doc_topic")),
            doc.get("doc_number"),
            doc.get("doc_date"),
            doc.get("subject"),
            doc.get("sender"),
            doc.get("recipient"),
            doc.get("doc_level"),
            _to_json(doc.get("wk_name")),
            _to_json(doc.get("field_name")),
            _to_json(doc.get("project_name")),
            _to_json(doc.get("pod_name")),
            _to_json(doc.get("suggested_pod_ids")),
            doc.get("raw_entities"),
            doc.get("metadata"),
            doc["markdown"],
            doc["extraction_method"],
            self.embedder.model,
            doc.get("page_count"),
        ]

    _DOC_INSERT_SQL_TEMPLATE = """
        INSERT INTO {table} (
            doc_id, file_name, file_path, file_hash, doc_type, doc_topic,
            doc_number, doc_date, subject, sender, recipient,
            doc_level, wk_name, field_name, project_name,
            pod_name, suggested_pod_ids,
            raw_entities, metadata, markdown, extraction_method,
            embedding_model, page_count
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    def insert_document(
        self, doc: dict[str, Any], chunks: list[Chunk], *, replace_existing=False
    ) -> None:
        """Insert a document (SQLite truth + DuckDB chunks).

        DuckDB holds derived data only: the chunks here, and the
        ``documents`` mirror via ``refresh_mirror()`` at the end of the
        batch — this call never writes it. No cross-db transaction
        exists, so the SQLite row is written LAST as the commit marker.
        """
        self._require_writable()
        conn = self._get_connection()
        sconn = self._get_sqlite()
        # Reject a truncated-hash collision before touching existing embeddings.
        prior = sconn.execute(
            "SELECT file_hash FROM documents WHERE doc_id=?", (doc["doc_id"],)
        ).fetchone()
        if prior:
            if prior[0] != doc["file_hash"]:
                raise ValueError("Document ID collision: file hashes differ")
            if not replace_existing:
                raise sqlite3.IntegrityError("Document already exists")
        elif replace_existing:
            raise ValueError("Document disappeared before replacement")
        index = (
            document_index.Document(
                doc["doc_id"],
                doc["file_hash"],
                doc["markdown"],
                doc["file_name"],
                doc.get("page_count"),
                doc["extraction_method"],
            )
            if self._navigation_enabled()
            else None
        )
        # The probe protects a vector write. With no chunks there is nothing to embed,
        # so the source row is written without a request.
        if chunks:
            self._require_probe(self.META_TABLE)
        from esdc.corpus.context import build_context_prefix, build_embed_text

        prefix = build_context_prefix(doc)
        embed_texts = [build_embed_text(prefix, c.section, c.text) for c in chunks]
        embeddings = (
            self.embedder.generate_embeddings_batch(embed_texts) if embed_texts else []
        )
        self._require_complete_batch(embed_texts, embeddings)
        values = self._doc_row_values(doc)
        backup = {}

        # DuckDB holds derived data only: chunks here, the `documents`
        # mirror via refresh_mirror() at the end of the batch. The SQLite
        # row stays the commit marker, so it is written last.
        with self._write_transaction(conn):
            if replace_existing:
                # Keep the old source and all canonical links intact until the
                # new index succeeds. Save only this document's derived rows.
                for table in (self.CHUNK_TABLE, chunk_spans.ensure(conn)):
                    backup[table] = conn.execute(
                        f"SELECT * FROM {table} WHERE doc_id=?", [doc["doc_id"]]
                    ).fetchall()
                if not index:
                    conn.execute(
                        "DELETE FROM document_chunk_spans WHERE doc_id=?",
                        [doc["doc_id"]],
                    )
            conn.execute(
                f"DELETE FROM {self.CHUNK_TABLE} WHERE doc_id = ?", [doc["doc_id"]]
            )
            if index:
                chunk_spans.replace(conn, index, chunks)
            if chunks:
                conn.executemany(
                    f"""
                    INSERT INTO {self.CHUNK_TABLE} (
                        chunk_id, doc_id, chunk_index, section, chunk_text,
                        embed_text, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        [
                            f"{doc['doc_id']}:{chunk.index:04d}",
                            doc["doc_id"],
                            chunk.index,
                            chunk.section,
                            chunk.text,
                            embed_text,
                            embedding,
                        ]
                        for chunk, embed_text, embedding in zip(
                            chunks, embed_texts, embeddings, strict=True
                        )
                    ],
                )

        try:
            with self._write_truth(sconn):
                if replace_existing:
                    assignments = ",".join(f"{k}=?" for k in _DOC_COLUMNS[1:-1])
                    updated = sconn.execute(
                        f"UPDATE documents SET {assignments},"
                        "ingested_at=datetime('now') "
                        "WHERE doc_id=? AND file_hash=?",
                        (*values[1:], doc["doc_id"], doc["file_hash"]),
                    )
                    if updated.rowcount != 1:
                        raise ValueError("Document changed during replacement")
                else:
                    sconn.execute(
                        self._DOC_INSERT_SQL_TEMPLATE.format(table=self.DOC_TABLE),
                        values,
                    )
                if index:
                    document_index.publish(sconn, index)
                from esdc.knowledge.freshness import (
                    invalidate_knowledge_after_dependency_change,
                )

                invalidate_knowledge_after_dependency_change(
                    sconn, actor=f"corpus:insert_document:{doc['doc_id']}"
                )
        except Exception:
            # Truth write failed: drop the chunks we just wrote so no
            # orphaned embeddings survive. (A later refresh would sweep
            # them anyway; this keeps the failure local.)
            with contextlib.suppress(Exception), self._write_transaction(conn):
                conn.execute(
                    f"DELETE FROM {self.CHUNK_TABLE} WHERE doc_id = ?",
                    [doc["doc_id"]],
                )
                if index:
                    conn.execute(
                        "DELETE FROM document_chunk_spans WHERE doc_id=?",
                        [doc["doc_id"]],
                    )
                for table, rows in backup.items():
                    if rows:
                        placeholders = ",".join("?" for _ in rows[0])
                        conn.executemany(
                            f"INSERT INTO {table} VALUES ({placeholders})", rows
                        )
            raise

    def delete_document(self, doc_id: str) -> None:
        """Delete a document: SQLite truth row + DuckDB chunks and mirror row.

        get_document/list_documents/find_doc_ids are serving reads that
        answer from the DuckDB mirror (see the module docstring's
        read-path routing rule), so a delete must remove the mirror's
        `documents` row too, or those calls keep surfacing a deleted
        document until the next refresh_mirror(). The chunk delete and
        mirror-row delete run in one DuckDB transaction; this is not a
        return to the dual-write compensation Task 7 removed — there is
        no write to compensate, only a delete that the next refresh
        would perform anyway, so it is idempotent and needs no rollback
        logic of its own beyond the transaction already here.
        """
        self._require_writable()
        conn = self._get_connection()
        with self._write_transaction(conn):
            conn.execute(f"DELETE FROM {self.CHUNK_TABLE} WHERE doc_id = ?", [doc_id])
            chunk_spans.ensure(conn)
            conn.execute("DELETE FROM document_chunk_spans WHERE doc_id=?", [doc_id])
            conn.execute(f"DELETE FROM {self.DOC_TABLE} WHERE doc_id = ?", [doc_id])
        sconn = self._get_sqlite()
        with self._write_truth(sconn):
            sconn.execute(f"DELETE FROM {self.DOC_TABLE} WHERE doc_id = ?", [doc_id])
            from esdc.knowledge.freshness import (
                invalidate_knowledge_after_dependency_change,
            )

            invalidate_knowledge_after_dependency_change(
                sconn, actor=f"corpus:delete_document:{doc_id}"
            )

    def list_documents(self) -> list[dict[str, Any]]:
        """List all documents from the DuckDB mirror with chunk counts, newest first.

        Serving read: answers a user/agent, so it uses the mirror. See
        the module docstring's read-path routing rule. Both `documents`
        and `document_chunks` live in DuckDB, so the chunk count is a
        single joined query rather than a second cross-store lookup.
        """
        conn = self._get_connection()
        cols = [
            "doc_id",
            "file_name",
            "doc_type",
            "doc_topic",
            "doc_date",
            "subject",
            "doc_level",
            "wk_name",
            "field_name",
            "project_name",
            "pod_name",
            "suggested_pod_ids",
            "extraction_method",
            "page_count",
            "ingested_at",
            "n_chunks",
        ]
        rows = conn.execute(f"""
            SELECT d.doc_id, d.file_name, d.doc_type, d.doc_topic, d.doc_date,
                   d.subject, d.doc_level, d.wk_name, d.field_name,
                   d.project_name, d.pod_name, d.suggested_pod_ids,
                   d.extraction_method, d.page_count, d.ingested_at,
                   COUNT(c.chunk_id) AS n_chunks
            FROM {self.DOC_TABLE} d
            LEFT JOIN {self.CHUNK_TABLE} c ON c.doc_id = d.doc_id
            GROUP BY ALL
            ORDER BY d.ingested_at DESC, d.doc_id
        """).fetchall()

        docs = []
        for row in rows:
            doc = dict(zip(cols, row, strict=True))
            _parse_json_fields(
                doc,
                (
                    "doc_topic",
                    "wk_name",
                    "field_name",
                    "project_name",
                    "pod_name",
                    "suggested_pod_ids",
                ),
            )
            docs.append(doc)
        return docs

    def fingerprint_rows(self) -> list[tuple[str, str]]:
        """(doc_id, file_hash) for every document — input to corpus_fingerprint."""
        sconn = self._get_sqlite()
        rows = sconn.execute(
            f"SELECT doc_id, file_hash FROM {self.DOC_TABLE}"
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def document_bodies(self) -> list[tuple[str, str, str]]:
        """(doc_id, doc_number, markdown) for every document.

        Build-time read for citation scanning: markdown is only in the
        SQLite truth table, and the scan needs whole bodies rather than
        chunks.
        """
        sconn = self._get_sqlite()
        rows = sconn.execute(
            f"SELECT doc_id, COALESCE(doc_number, ''), COALESCE(markdown, '') "
            f"FROM {self.DOC_TABLE}"
        ).fetchall()
        return [(r[0], r[1], r[2]) for r in rows]

    def sample_content(
        self, doc_id: str, chunk_seed: str | None = None
    ) -> dict[str, Any] | None:
        """doc_type + subject + one chunk's text for one doc, for query synthesis.

        chunk_seed=None returns the first chunk. Given a seed, one chunk
        is picked deterministically from the whole document: the first
        chunk of a letter is the letterhead, which yields a benchmark
        query about the header block rather than about the substance.
        """
        sconn = self._get_sqlite()
        row = sconn.execute(
            f"SELECT doc_id, doc_type, subject, file_hash FROM {self.DOC_TABLE} "
            f"WHERE doc_id = ?",
            (doc_id,),
        ).fetchone()
        if row is None:
            return None
        doc = dict(row)
        rows = (
            self._get_connection()
            .execute(
                f"SELECT chunk_text FROM {self.CHUNK_TABLE} "
                f"WHERE doc_id = ? ORDER BY chunk_index",
                [doc_id],
            )
            .fetchall()
        )
        if not rows:
            doc["chunk_text"] = ""
        elif chunk_seed is None:
            doc["chunk_text"] = rows[0][0]
        else:
            digest = hashlib.sha1(chunk_seed.encode("utf-8")).hexdigest()
            doc["chunk_text"] = rows[int(digest, 16) % len(rows)][0]
        doc["subject"] = doc.get("subject") or ""
        return doc

    def stale_embed_docs(self) -> list[str]:
        """doc_ids whose chunks carry an out-of-date context prefix.

        embed_text is derived: build_context_prefix(doc) + section +
        chunk_text. Editing a document's entities changes the correct
        prefix but leaves the chunks untouched, so search keeps matching
        the old names. Rather than tracking a dirty flag, staleness is
        recomputed here by comparing what each chunk stores against what
        the current document row implies.

        Reads the DuckDB `documents` mirror, so it only sees entity edits
        that have already been through refresh_mirror(). That is the
        intended contract: an unrefreshed mirror is the mirror's problem,
        not a staleness signal.
        """
        from esdc.corpus.context import build_context_prefix

        conn = self._get_connection()
        rows = conn.execute(f"""
            SELECT d.doc_id, d.doc_type, d.doc_topic, d.subject, d.wk_name,
                   d.field_name, d.project_name, d.pod_name,
                   ANY_VALUE(c.embed_text) AS sample_embed_text
            FROM {self.DOC_TABLE} d
            JOIN {self.CHUNK_TABLE} c ON c.doc_id = d.doc_id
            GROUP BY ALL
        """).fetchall()

        cols = (
            "doc_id",
            "doc_type",
            "doc_topic",
            "subject",
            "wk_name",
            "field_name",
            "project_name",
            "pod_name",
            "sample_embed_text",
        )
        stale: list[str] = []
        for row in rows:
            doc: dict[str, Any] = dict(zip(cols, row, strict=True))
            embed_text = doc.pop("sample_embed_text") or ""
            _parse_json_fields(
                doc, ("doc_topic", "wk_name", "field_name", "project_name", "pod_name")
            )
            expected = build_context_prefix(doc)
            if expected and not _header_matches(embed_text, expected):
                stale.append(doc["doc_id"])
        return sorted(stale)

    def find_doc_ids(self, filters: dict[str, Any]) -> list[tuple[str, str]]:
        """(doc_id, file_name) pairs matching documents-column filters.

        Serving read: answers a user/agent, so it uses the mirror. See
        the module docstring's read-path routing rule. Same allowlisted
        filter semantics as search(); empty filters match everything
        (callers gate destructive use).
        """
        conn = self._get_connection()
        clause, params = self._build_filter_clause(filters, "d")
        rows = conn.execute(
            f"SELECT d.doc_id, d.file_name FROM {self.DOC_TABLE} d "
            f"WHERE 1=1{clause} ORDER BY d.file_name",
            params,
        ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def clear(self) -> dict[str, int]:
        """Delete all documents (both stores) and chunks; corpus_meta is preserved."""
        self._require_writable()
        conn = self._get_connection()
        sconn = self._get_sqlite()
        counts = self.counts()

        with self._write_truth(sconn):
            sconn.execute(f"DELETE FROM {self.DOC_TABLE}")
            from esdc.knowledge.freshness import (
                invalidate_knowledge_after_dependency_change,
            )

            invalidate_knowledge_after_dependency_change(sconn, actor="corpus:clear")
        with self._write_transaction(conn):
            conn.execute(f"DELETE FROM {self.CHUNK_TABLE}")
            conn.execute("DROP TABLE IF EXISTS document_chunk_spans")
            conn.execute(f"DELETE FROM {self.DOC_TABLE}")

        return counts

    def replace_chunks(
        self,
        doc: dict[str, Any],
        chunks: list[Chunk],
        *,
        table: str | None = None,
        validate_probe: bool = True,
        update_labels: bool = True,
    ) -> None:
        """Replace all chunks for a document (used by `corpus reembed`).

        ``table`` targets the staging table used by a full re-embed. There the
        old-space probe is irrelevant and the labels are deferred until the
        whole run publishes, so ``validate_probe`` and ``update_labels`` are
        false.
        """
        self._require_writable()
        from esdc.corpus.context import build_context_prefix, build_embed_text

        target = table or self.CHUNK_TABLE
        doc_id = doc["doc_id"]
        conn = self._get_connection()
        # Nothing to embed means nothing to validate (see insert_document).
        if chunks and validate_probe:
            self._require_probe(self.META_TABLE)
        prefix = build_context_prefix(doc)
        embed_texts = [build_embed_text(prefix, c.section, c.text) for c in chunks]
        embeddings = (
            self.embedder.generate_embeddings_batch(embed_texts) if embed_texts else []
        )
        self._require_complete_batch(embed_texts, embeddings)

        with self._write_transaction(conn):
            conn.execute(f"DELETE FROM {target} WHERE doc_id = ?", [doc_id])
            staged = target == self.STAGING_TABLE
            if self._navigation_enabled():
                source = document_index.load(self._get_sqlite(), doc_id)
                if source and source.markdown != doc["markdown"]:
                    raise ValueError("Document changed during re-embed")
                if source:
                    chunk_spans.replace(conn, source, chunks, staged=staged)
            else:
                spans = chunk_spans.ensure(conn, staged=staged)
                conn.execute(f"DELETE FROM {spans} WHERE doc_id=?", [doc_id])
            for chunk, embed_text, embedding in zip(
                chunks, embed_texts, embeddings, strict=True
            ):
                chunk_id = f"{doc_id}:{chunk.index:04d}"
                conn.execute(
                    f"""
                    INSERT INTO {target} (
                        chunk_id, doc_id, chunk_index, section, chunk_text,
                        embed_text, embedding
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        chunk_id,
                        doc_id,
                        chunk.index,
                        chunk.section,
                        chunk.text,
                        embed_text,
                        embedding,
                    ],
                )
            if update_labels:
                conn.execute(
                    f"UPDATE {self.DOC_TABLE} SET embedding_model = ? WHERE doc_id = ?",
                    [self.embedder.model, doc_id],
                )
        if update_labels:
            sconn = self._get_sqlite()
            with self._write_truth(sconn):
                sconn.execute(
                    f"UPDATE {self.DOC_TABLE} SET embedding_model = ? WHERE doc_id = ?",
                    [self.embedder.model, doc_id],
                )

    def _is_legacy_pin(self, stored_model: str, model: str) -> bool:
        """True when stored_model is the pre-refactor Ollama tag for this model.

        qwen3-embedding:0.6b and MODEL_ID name the same weights in the same
        cosine space (measured >= 0.9986). The guard compares strings, so
        treat the legacy tag as an alias and repin rather than demand a
        reembed. Never extend this to unproven models: the probe only seeds on
        legacy corpora, so the string check is their only backstop.
        """
        return stored_model == LEGACY_OLLAMA_MODEL and model == MODEL_ID

    def _repin_legacy_model(self, conn: Any, old: str, new: str) -> None:
        """Rewrite a legacy model pin to the canonical one without re-embedding.

        Vectors are unchanged; only the label that names them moves. corpus_meta
        holds a single row; per-row embedding_model is updated in both the
        DuckDB documents mirror and the SQLite source-of-truth table (matching
        the dual write in replace_chunks).
        """
        self._require_writable()
        conn.execute(f"UPDATE {self.META_TABLE} SET embedding_model = ?", [new])
        conn.execute(
            f"UPDATE {self.DOC_TABLE} SET embedding_model = ? "
            "WHERE embedding_model = ?",
            [new, old],
        )
        sconn = self._get_sqlite()
        with self._write_truth(sconn):
            sconn.execute(
                "UPDATE documents SET embedding_model = ? WHERE embedding_model = ?",
                [new, old],
            )
        logger.info("[Corpus] repinned legacy model %s -> %s (same space)", old, new)

    @staticmethod
    def _chunks_table_sql(table: str, dim: int) -> str:
        """Schema for a chunk table at one embedding dimension."""
        return f"""
            CREATE TABLE {table} (
                chunk_id VARCHAR PRIMARY KEY,
                doc_id VARCHAR NOT NULL,
                chunk_index INTEGER NOT NULL,
                section VARCHAR,
                chunk_text TEXT NOT NULL,
                embed_text TEXT,
                embedding FLOAT[{dim}]
            )
        """

    def create_staging_chunks(self, dim: int) -> None:
        """Create an empty staging chunk table for a full re-embed."""
        self._require_writable()
        conn = self._get_connection()
        conn.execute(f"DROP TABLE IF EXISTS {self.STAGING_TABLE}")
        conn.execute("DROP TABLE IF EXISTS document_chunk_spans_reembed")
        conn.execute(self._chunks_table_sql(self.STAGING_TABLE, dim))

    def drop_staging_chunks(self) -> None:
        """Discard any staged re-embed; safe when nothing was staged."""
        conn = self._get_connection()
        conn.execute(f"DROP TABLE IF EXISTS {self.STAGING_TABLE}")
        conn.execute("DROP TABLE IF EXISTS document_chunk_spans_reembed")

    def publish_staged_chunks(self, embedding_model: str, dim: int) -> None:
        """Publish a fully staged re-embed in one transaction.

        Re-pins the new model, dimension and probe and replaces the chunk table
        from the staging table. A run that staged only part of the corpus calls
        ``drop_staging_chunks`` instead, leaving the old space untouched.
        """
        self._require_writable()
        from esdc.embedders import PROBE_TEXT

        conn = self._get_connection()
        probe = json.dumps(self.embedder.generate_embedding(PROBE_TEXT))
        with self._write_transaction(conn):
            conn.execute(f"DELETE FROM {self.META_TABLE}")
            conn.execute(
                f"INSERT INTO {self.META_TABLE} "
                "(embedding_model, dim, probe_vec) VALUES (?, ?, ?)",
                [embedding_model, dim, probe],
            )
            conn.execute(f"DROP TABLE IF EXISTS {self.CHUNK_TABLE}")
            conn.execute(self._chunks_table_sql(self.CHUNK_TABLE, dim))
            conn.execute(
                f"INSERT INTO {self.CHUNK_TABLE} SELECT * FROM {self.STAGING_TABLE}"
            )
            conn.execute(f"DROP TABLE IF EXISTS {self.STAGING_TABLE}")
            conn.execute("DROP TABLE IF EXISTS document_chunk_spans")
            chunk_spans.ensure(conn, staged=True)
            conn.execute(
                "ALTER TABLE document_chunk_spans_reembed "
                "RENAME TO document_chunk_spans"
            )
            conn.execute(
                f"UPDATE {self.DOC_TABLE} SET embedding_model = ?",
                [embedding_model],
            )
        sconn = self._get_sqlite()
        with self._write_truth(sconn):
            sconn.execute(
                f"UPDATE {self.DOC_TABLE} SET embedding_model = ?",
                [embedding_model],
            )

    def set_meta(self, embedding_model: str, dim: int) -> None:
        """Overwrite corpus_meta; recreate document_chunks if dim changed.

        document_chunks is the ONLY table this store ever drops: chunks
        are derived data reproducible from documents.markdown via
        `corpus reembed`, unlike documents which holds the source of truth.
        """
        self._require_writable()
        conn = self._get_connection()
        existing = conn.execute(
            f"SELECT embedding_model, dim FROM {self.META_TABLE} LIMIT 1"
        ).fetchone()

        dim_changed = existing is not None and existing[1] != dim

        from esdc.embedders import PROBE_TEXT

        probe = json.dumps(self.embedder.generate_embedding(PROBE_TEXT))

        with self._write_transaction(conn):
            conn.execute(f"DELETE FROM {self.META_TABLE}")
            conn.execute(
                f"INSERT INTO {self.META_TABLE} "
                "(embedding_model, dim, probe_vec) VALUES (?, ?, ?)",
                [embedding_model, dim, probe],
            )
            if dim_changed:
                logger.info(
                    "[Corpus] embedding dim changed %s -> %d, recreating %s",
                    existing[1] if existing else None,
                    dim,
                    self.CHUNK_TABLE,
                )
                conn.execute(f"DROP TABLE IF EXISTS {self.CHUNK_TABLE}")
                conn.execute("DROP TABLE IF EXISTS document_chunk_spans")
                conn.execute(self._chunks_table_sql(self.CHUNK_TABLE, dim))

    def rebuild_indexes(self) -> None:
        """Rebuild the HNSW vector index and FTS index on document_chunks.

        Call once after a batch of inserts/updates, not per-document.
        """
        self._require_writable()
        conn = self._get_connection()
        conn.execute("SET hnsw_enable_experimental_persistence = true")

        try:
            conn.execute("DROP INDEX IF EXISTS idx_hnsw_chunks")
            conn.execute(f"""
                CREATE INDEX idx_hnsw_chunks
                ON {self.CHUNK_TABLE} USING HNSW (embedding)
                WITH (metric = 'cosine')
            """)
            logger.info("[Corpus] HNSW index created")
        except Exception as e:
            logger.error("[Corpus] HNSW index failed | error=%s", e)

        try:
            load_duckdb_extension(conn, "fts")
            conn.execute(
                f"PRAGMA create_fts_index("
                f"'{self.CHUNK_TABLE}', 'chunk_id', 'embed_text', overwrite=1)"
            )
            logger.info("[Corpus] FTS index created")
        except Exception as e:
            logger.error("[Corpus] FTS index failed | error=%s", e)
        finally:
            data_cache.bump_data_revision(self._db_path)

    def backfill_chunk_spans(self, *, dry_run=True):
        """Map pre-existing chunks without changing embedding text or vectors."""
        cfg = Config.get_corpus_config()
        if not dry_run:
            self._require_writable()
        conn = self._get_connection()
        with contextlib.nullcontext() if dry_run else self._write_transaction(conn):
            return chunk_spans.backfill_chunk_spans(
                conn,
                self._get_sqlite(),
                chunk_size=cfg["chunk_size"],
                overlap=cfg["chunk_overlap"],
                dry_run=dry_run,
            )

    def refresh_mirror(self) -> MirrorReport:
        """Rebuild the DuckDB derived tables from the SQLite truth.

        The mirror is derived data: this replaces it wholesale rather
        than reconciling it, so drift is not possible. Cheap — a full
        rebuild of ~1k documents measures ~0.03s. Call it at the end of
        any batch that mutated the truth.
        """
        self._require_writable()
        from esdc.corpus.mirror import refresh_all

        conn = self._get_connection()
        try:
            return refresh_all(conn, self._resolved_sqlite_path())
        finally:
            # Tables are replaced individually. Earlier replacements persist
            # if publishing a later table or view fails.
            data_cache.bump_data_revision(self._db_path)

    def _resolved_sqlite_path(self) -> Path:
        """Path of the SQLite truth, defaulting to the shared esdc.sqlite."""
        if self._sqlite_path is not None:
            return self._sqlite_path
        from esdc.pod_registry.store import get_esdc_sqlite_path

        return get_esdc_sqlite_path()

    def counts(self) -> dict[str, int]:
        """Return current row counts for documents (SQLite) and chunks (DuckDB)."""
        sconn = self._get_sqlite()
        n_docs = sconn.execute(f"SELECT COUNT(*) FROM {self.DOC_TABLE}").fetchone()[0]
        return {
            "documents": n_docs,
            "chunks": self._count(self.CHUNK_TABLE),
        }

    def _build_filter_clause(
        self,
        filters: dict[str, Any] | None,
        table_alias: str,
        dialect: str = "duckdb",
    ) -> tuple[str, list[Any]]:
        """Build a parameterized WHERE clause for documents-column filters.

        Column names are validated against a hardcoded allowlist before
        being interpolated; values are always bound via `?`. The clause
        works against either backend's `documents` table: the default
        `duckdb` dialect serves the DuckDB mirror (search, find_doc_ids
        both run on DuckDB now), while the `sqlite` dialect is kept for
        any caller filtering the SQLite truth table directly; only the
        case-insensitive LIKE and the year extraction differ per dialect
        (SQLite LIKE is already case-insensitive for ASCII).
        """
        conditions: list[str] = []
        params: list[Any] = []
        if not filters:
            return "", params

        like = "ILIKE" if dialect == "duckdb" else "LIKE"
        for col in _EXACT_FILTER_COLUMNS:
            if filters.get(col):
                conditions.append(f"{table_alias}.{col} = ?")
                params.append(filters[col])
        for col in _JSON_ARRAY_FILTER_COLUMNS:
            if filters.get(col):
                # Case-insensitive substring over each array element.
                # json_each stringifies elements as '"Name"'; the %...%
                # pattern makes the surrounding quotes irrelevant.
                conditions.append(
                    f"EXISTS (SELECT 1 FROM json_each({table_alias}.{col}) "
                    f"WHERE CAST(value AS VARCHAR) {like} '%' || ? || '%')"
                )
                params.append(str(filters[col]))
        for col in _TEXT_FILTER_COLUMNS:
            if filters.get(col):
                conditions.append(f"{table_alias}.{col} {like} '%' || ? || '%'")
                params.append(str(filters[col]))
        if filters.get("year"):
            if dialect == "duckdb":
                conditions.append(f"EXTRACT(year FROM {table_alias}.doc_date) = ?")
            else:
                conditions.append(
                    f"CAST(strftime('%Y', {table_alias}.doc_date) AS INTEGER) = ?"
                )
            params.append(filters["year"])

        clause = (" AND " + " AND ".join(conditions)) if conditions else ""
        return clause, params

    def _vector_search(
        self, query_embedding: list[float], limit: int, filters: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        conn = self._get_connection()
        filter_clause, filter_params = self._build_filter_clause(filters, "d")
        # dim comes from len() — always an int, safe to interpolate.
        # DuckDB VSS only rewrites `array_cosine_distance(...) AS dist
        # ... ORDER BY dist LIMIT n` over a plain table scan into
        # HNSW_INDEX_SCAN (EXPLAIN-verified); a JOIN defeats the rewrite,
        # so the filtered path below is a deliberate sequential scan.
        dim = len(query_embedding)
        distance = f"array_cosine_distance(c.embedding, ?::FLOAT[{dim}]) AS dist"

        if filter_clause:
            sql = f"""
                SELECT c.chunk_id, c.doc_id, c.section, c.chunk_text, c.embed_text,
                    {distance}
                FROM {self.CHUNK_TABLE} c
                JOIN {self.DOC_TABLE} d ON d.doc_id = c.doc_id
                WHERE 1=1{filter_clause}
                ORDER BY dist ASC
                LIMIT ?
            """
        else:
            sql = f"""
                SELECT c.chunk_id, c.doc_id, c.section, c.chunk_text, c.embed_text,
                    {distance}
                FROM {self.CHUNK_TABLE} c
                ORDER BY dist ASC
                LIMIT ?
            """
        params = [query_embedding, *filter_params, limit]
        rows = conn.execute(sql, params).fetchall()
        return [
            {
                "chunk_id": row[0],
                "doc_id": row[1],
                "section": row[2],
                "chunk_text": row[3],
                "embed_text": row[4],
                "similarity": 1 - row[5],
            }
            for row in rows
        ]

    def _bm25_predicate(
        self,
        query: str,
        filters: dict[str, Any] | None,
        alias: str = "c",
    ) -> tuple[str, str, list[Any]]:
        """Build the FTS match expression plus the documents filter clause.

        This expression is reused in SELECT and WHERE. Escape the query
        as a SQL string literal in both places; bind filters separately.
        """
        escaped_query = query.replace("'", "''")
        match_expr = (
            f"fts_main_{self.CHUNK_TABLE}.match_bm25("
            f"{alias}.chunk_id, '{escaped_query}')"
        )
        filter_clause, filter_params = self._build_filter_clause(filters, "d")
        return match_expr, filter_clause, filter_params

    def _keyword_search(
        self, query: str, limit: int, filters: dict[str, Any] | None
    ) -> list[dict[str, Any]]:
        conn = self._get_connection()
        load_duckdb_extension(conn, "fts")
        match_expr, filter_clause, filter_params = self._bm25_predicate(query, filters)

        sql = f"""
            SELECT
                c.chunk_id, c.doc_id, c.section, c.chunk_text, c.embed_text,
                {match_expr} AS bm25_score
            FROM {self.CHUNK_TABLE} c
            JOIN {self.DOC_TABLE} d ON d.doc_id = c.doc_id
            WHERE {match_expr} IS NOT NULL{filter_clause}
            ORDER BY bm25_score DESC
            LIMIT ?
        """
        params = [*filter_params, limit]
        rows = conn.execute(sql, params).fetchall()
        return [
            {
                "chunk_id": row[0],
                "doc_id": row[1],
                "section": row[2],
                "chunk_text": row[3],
                "embed_text": row[4],
                "bm25_score": round(float(row[5] or 0), 4),
            }
            for row in rows
        ]

    @staticmethod
    def _merge_rrf(
        vector_results: list[dict[str, Any]],
        keyword_results: list[dict[str, Any]],
        k: int = 60,
    ) -> list[dict[str, Any]]:
        """Merge vector and keyword results using Reciprocal Rank Fusion."""
        if not vector_results and not keyword_results:
            return []

        scored: dict[str, dict[str, Any]] = {}
        for rank, result in enumerate(vector_results):
            key = result["chunk_id"]
            if key not in scored:
                scored[key] = dict(result)
                scored[key]["score"] = 0.0
            scored[key]["score"] += 1 / (k + rank + 1)

        for rank, result in enumerate(keyword_results):
            key = result["chunk_id"]
            if key not in scored:
                scored[key] = dict(result)
                scored[key]["score"] = 0.0
            scored[key]["score"] += 1 / (k + rank + 1)

        return sorted(scored.values(), key=lambda x: x["score"], reverse=True)

    def _maybe_rerank(
        self,
        query: str,
        merged: list[dict[str, Any]],
        rerank: bool | None,
        cfg: dict[str, Any],
    ) -> list[dict[str, Any]]:
        """Reorder the top of the RRF list with the active reranker.

        rerank=None resolves the reranking task; an explicit bool
        overrides it (the eval harness compares both modes). Any failure
        keeps RRF order — rerank never breaks search.

        The whole score list is validated inside the exception boundary,
        before any candidate is annotated: a bad list leaves the incoming
        RRF order with no partial rerank_score fields.
        """
        if rerank is None:
            from esdc.model_settings import ModelConfigurationRequired

            try:
                rerank_task = Config.resolve_model_task("rerank")
            except ModelConfigurationRequired as exc:
                logger.warning("[Corpus] %s", exc)
                return merged
            enabled = rerank_task.mode == "model" and rerank_task.enabled
        else:
            enabled = rerank
        if not enabled or len(merged) <= 1:
            return merged

        from esdc.corpus.reranker import get_reranker

        rr = get_reranker(force=bool(rerank))
        if rr is None:
            return merged

        pool = min(int(cfg.get("rerank_pool", 30)), len(merged))
        top = merged[:pool]
        try:
            scores = rr.rerank(
                query, [r.get("embed_text") or r["chunk_text"] for r in top]
            )
            # Checked as a whole before anything is written onto a candidate.
            if not isinstance(scores, list) or len(scores) != len(top):
                raise ValueError("rerank returned an unexpected number of scores")
            validated: list[float] = []
            for score in scores:
                if isinstance(score, bool) or not isinstance(score, (int, float)):
                    raise ValueError("rerank score is not numeric")
                value = float(score)
                if not math.isfinite(value):
                    raise ValueError("rerank score is not finite")
                validated.append(value)
        except Exception as e:
            logger.warning("[Corpus] rerank failed, keeping RRF order | error=%s", e)
            return merged

        for r, s in zip(top, validated, strict=True):
            r["rerank_score"] = s
        top.sort(key=lambda r: r["rerank_score"], reverse=True)
        return top + merged[pool:]

    @staticmethod
    def _cap_per_doc(merged: list[dict[str, Any]], cap: int) -> list[dict[str, Any]]:
        """Keep at most `cap` entries per doc_id, preserving incoming order.

        cap <= 0 disables the cap (identity) — that is what the A/B eval
        run uses to reproduce the uncapped baseline.
        """
        if cap <= 0:
            return merged
        counts: dict[str, int] = {}
        kept = []
        for r in merged:
            doc_id = r["doc_id"]
            n = counts.get(doc_id, 0)
            if n < cap:
                kept.append(r)
                counts[doc_id] = n + 1
        return kept

    _DOC_META_COLUMNS = (
        "doc_id",
        "file_name",
        "doc_type",
        "doc_topic",
        "doc_date",
        "subject",
        "wk_name",
        "field_name",
        "project_name",
    )

    def _hydrate_docs(self, doc_ids: list[str]) -> dict[str, dict[str, Any]]:
        """doc_id -> document metadata, JSON array columns parsed."""
        if not doc_ids:
            return {}
        conn = self._get_connection()
        placeholders = ", ".join("?" for _ in doc_ids)
        rows = conn.execute(
            f"SELECT {', '.join(self._DOC_META_COLUMNS)} FROM {self.DOC_TABLE} "
            f"WHERE doc_id IN ({placeholders})",
            doc_ids,
        ).fetchall()
        docs: dict[str, dict[str, Any]] = {}
        for row in rows:
            doc: dict[str, Any] = dict(zip(self._DOC_META_COLUMNS, row, strict=True))
            _parse_json_fields(
                doc, ("doc_topic", "wk_name", "field_name", "project_name")
            )
            docs[doc["doc_id"]] = doc
        return docs

    def _corpus_unavailable(
        self, *, require_chunks: bool = True
    ) -> dict[str, Any] | None:
        """not_available payload when the operation's source is empty, else None.

        Chunks back search and every query-bearing aggregate; a metadata-only
        aggregate reads documents directly and must not require chunks.
        """
        table = self.CHUNK_TABLE if require_chunks else self.DOC_TABLE
        try:
            conn = self._get_connection()
            row = conn.execute(f"SELECT 1 FROM {table} LIMIT 1").fetchone()
        except Exception:
            return {
                "status": "not_available",
                "message": "Corpus not initialized. Run `esdc corpus commit` first.",
                "results": [],
                "count": 0,
            }
        if row is None:
            return {
                "status": "not_available",
                "message": "No documents in corpus yet.",
                "results": [],
                "count": 0,
            }
        return None

    def _embed_query(
        self, query: str, cfg: dict[str, Any] | None = None
    ) -> list[float]:
        r"""Embed a user QUERY, not a chunk -- callers must not reuse this for chunks.

        Qwen3-Embedding is instruction-tuned and asymmetric: its documented
        usage prefixes only the query with `Instruct: {task}\\nQuery: {q}`,
        leaving the document side raw. Chunks are already embedded raw (see
        the generate_embeddings_batch call sites in insert_document/
        replace_chunks), so flipping corpus.query_instruct on requires no
        re-embed, no corpus_meta repin, and no change to the MODEL_ID
        vector-space identity -- it is a pure query-side transform. Applied
        here in CorpusStore rather than inside an embedder class, so it
        behaves identically across the local llama.cpp, Ollama and
        OpenAI-compatible backends.

        On by default since 2026-08-06 (see CORPUS_DEFAULTS.query_instruct
        for the measured effect). The `False` fallback below is what a
        config predating the key gets — raw queries, today's prior
        behaviour — so an old config never silently changes ranking.
        """
        if cfg is None:
            cfg = Config.get_corpus_config()
        if cfg.get("query_instruct", False):
            query = f"Instruct: {_QUERY_INSTRUCT}\nQuery: {query}"
        return self.embedder.generate_embedding(query)

    def _attach_sources(self, hits, cfg):
        if self._read_only and not self._resolved_sqlite_path().is_file():
            return  # A standalone legacy mirror can still return candidates.
        chunk_spans.attach_sources(
            self._get_connection(), self._get_sqlite(), hits, cfg
        )

    def _letter_search(self, query, filters, limit):
        """Resolve explicit numbers before BM25 (which drops numeric tokens)."""
        numbers = citations.extract_letter_numbers(query, query=True)
        literal = citations.metadata_number(query)
        if literal and literal not in numbers:
            numbers.insert(0, literal)
        else:
            literal = ""
        if not numbers:
            return None
        conn = self._get_connection()
        clause, params = self._build_filter_clause(filters, "d")
        rows = conn.execute(
            "SELECT d.doc_id,d.doc_number FROM documents d "
            f"WHERE d.doc_number IS NOT NULL{clause}",
            params,
        ).fetchall()
        matches = citations.resolve_letter_numbers(numbers, rows)
        if not self._read_only or self._resolved_sqlite_path().is_file():
            # A metadata edit can change which letter is unique while leaving
            # every embedding and Markdown byte unchanged.
            clause, params = self._build_filter_clause(filters, "d", dialect="sqlite")
            live = self._get_sqlite().execute(
                "SELECT d.doc_id,d.doc_number FROM documents d "
                f"WHERE d.doc_number IS NOT NULL{clause}",
                params,
            )
            if citations.resolve_letter_numbers(numbers, live) != matches:
                raise chunk_spans.StaleChunkError
        if literal:
            # Prefer the complete metadata spelling over a shorter substring.
            # If it was prose, retain just the normal in-text references.
            matches = matches[:1] if matches[0]["candidates"] else matches[1:]
        if any(item["status"] == "ambiguous" for item in matches):
            return {
                "status": "ambiguous",
                "results": [],
                "count": 0,
                "matches": matches,
                "message": "Multiple letters share a number; narrow the filters.",
            }
        ids = [item["doc_id"] for item in matches if item["doc_id"]]
        if not matches:
            return None
        docs = self._hydrate_docs(ids[:limit])
        # A metadata-only sync can identify a letter before its first embedding.
        has_chunks = conn.execute(
            "SELECT 1 FROM information_schema.tables "
            "WHERE table_catalog=current_database() AND table_schema=current_schema() "
            "AND table_name='document_chunks'"
        ).fetchone()
        results = []
        for doc_id in ids[:limit]:
            doc = docs[doc_id]
            row = None
            if has_chunks:
                row = conn.execute(
                    "SELECT chunk_id,section,chunk_text FROM document_chunks "
                    "WHERE doc_id=? ORDER BY chunk_index LIMIT 1",
                    [doc_id],
                ).fetchone()
            hit = dict(
                **doc,
                score=1.0,
                section=row[1] if row else None,
                chunk_text=row[2] if row else "",
            )
            if row:
                hit["chunk_id"] = row[0]
            results.append(hit)
        self._attach_sources(results, Config.get_corpus_config())
        return {
            "status": "success" if results else "no_results",
            "count": len(results),
            "results": results,
            "matches": matches,
            "truncated": len(ids) > limit,
            "match": "letter_number",
        }

    def search_letter_number(
        self, query: str, limit: int, filters: dict[str, Any] | None
    ) -> dict[str, Any] | None:
        """Resolve explicit references without requiring an embedding service."""
        if not self._navigation_enabled():
            return None
        try:
            return self._letter_search(query, filters, limit)
        except chunk_spans.StaleChunkError:
            return {
                "status": "stale",
                "results": [],
                "count": 0,
                "message": "Refresh document locations.",
            }
        except (duckdb.Error, sqlite3.Error):
            return {
                "status": "not_available",
                "results": [],
                "count": 0,
                "message": "Letter index unavailable.",
            }

    def search(
        self,
        query: str,
        limit: int = 10,
        filters: dict[str, Any] | None = None,
        rerank: bool | None = None,
    ) -> dict[str, Any]:
        """Hybrid (vector + BM25) search over document_chunks.

        Never raises: missing tables/indexes are reported as
        status="not_available"; other failures as status="error".
        """
        if result := self.search_letter_number(query, limit, filters):
            return result
        navigation = self._navigation_enabled()
        unavailable = self._corpus_unavailable()
        if unavailable is not None:
            return unavailable

        try:
            # Read-only validation: a query may check the pin, it may not repair it.
            refused = self._probe_gate(self.META_TABLE, allow_seed=False)
            if refused is not None:
                logger.warning("[Corpus] search refused | %s", refused["message"])
                return {
                    "status": "error",
                    "message": refused["message"],
                    "results": [],
                    "count": 0,
                }

            # Over-retrieve before RRF: a wider pool costs little here and
            # feeds both the fusion and the optional reranker.
            pool = max(limit * 2, 50)
            cfg = Config.get_corpus_config()
            query_embedding = self._embed_query(query, cfg)
            vector_results = self._vector_search(query_embedding, pool, filters)

            try:
                keyword_results = self._keyword_search(query, pool, filters)
            except Exception as e:
                logger.warning(
                    "[Corpus] keyword search failed, using vector-only | error=%s", e
                )
                keyword_results = []

            merged = self._merge_rrf(vector_results, keyword_results)
            merged = self._maybe_rerank(query, merged, rerank, cfg)
            # Cap AFTER rerank, BEFORE the limit slice: capping first would
            # keep whichever chunk RRF happened to rank first per document;
            # capping after rerank keeps the best-scoring chunk instead.
            cap = cfg.get("max_chunks_per_doc", 0)
            merged = self._cap_per_doc(merged, cap)[:limit]

            if not merged:
                return {"status": "no_results", "results": [], "count": 0}

            doc_ids = list({r["doc_id"] for r in merged})
            docs_by_id = self._hydrate_docs(doc_ids)
            if navigation:
                self._attach_sources(merged, cfg)

            results = []
            for r in merged:
                doc = docs_by_id.get(r["doc_id"], {})
                results.append(
                    {
                        "doc_id": r["doc_id"],
                        "file_name": doc.get("file_name"),
                        "doc_type": doc.get("doc_type"),
                        "doc_topic": doc.get("doc_topic"),
                        "doc_date": doc.get("doc_date"),
                        "subject": doc.get("subject"),
                        "wk_name": doc.get("wk_name"),
                        "field_name": doc.get("field_name"),
                        "project_name": doc.get("project_name"),
                        "section": r["section"],
                        "chunk_text": r["chunk_text"],
                        "score": round(r["score"], 6),
                    }
                )
                # Only present when the cross-encoder actually ran. It is
                # the one calibrated relevance number search produces —
                # P("yes") from RANK pooling — so the eval harness uses it
                # to decide whether a query found anything at all.
                if "rerank_score" in r:
                    results[-1]["rerank_score"] = r["rerank_score"]
                if "sources" in r:
                    results[-1]["sources"] = r["sources"]

            return {"status": "success", "results": results, "count": len(results)}

        except chunk_spans.StaleChunkError:
            return {
                "status": "stale",
                "results": [],
                "count": 0,
                "message": "Refresh document locations.",
            }
        except Exception as e:
            logger.error("[Corpus] search failed | error=%s", e)
            return {"status": "error", "message": str(e), "results": [], "count": 0}

    @staticmethod
    def _truncation_note(field: str, total: int, returned: int) -> str:
        """Note shown whenever a payload list is a partial page of the total.

        Shared wording for list-mode `documents` and count-mode `doc_ids`
        so an agent reading either payload gets the same instruction: the
        `count` field is exhaustive regardless of how many items are in
        the array, and raising `limit` (or narrowing with `filters`) is
        how to see the rest. Never present the array itself as exhaustive.
        """
        return (
            f"count ({total}) is the complete, exhaustive total. The "
            f"'{field}' array below holds only {returned} of them — a "
            f"partial page, not the full set. Raise `limit` or narrow with "
            f"`filters` to see more; do not report {returned} as the answer."
        )

    def aggregate(
        self,
        query: str | None,
        mode: str = "count",
        match: str = "hybrid",
        group_by: str | None = None,
        semantic_candidates: int = 20,
        limit: int = 50,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Exhaustive, document-level counting/listing over the corpus.

        Differs from search() in exactly two ways: no top-K cap, and
        results are deduped to doc_id. Never raises — an empty corpus is
        reported as not_available, other failures as error.

        match="keyword" is literal and conjunctive over document body
        text: every query term must appear in chunk_text of the SAME
        chunk. BM25 on embed_text can miss substring matches and includes
        the document's metadata, so it cannot establish the exact count.

        match="hybrid" (default) keeps that exact count as `count` and
        additionally returns the top semantically-similar documents the
        keyword pass MISSED, as `semantic_candidates` with scores, plus a
        `provenance` breakdown. The headline number stays reproducible;
        the semantic tail is offered for review, never folded in.

        match="semantic" returns only the ranking. There `count` means
        "candidates returned", not a total, and approximate is True.

        The conjunction is evaluated within ONE chunk, so a multi-term
        query counts documents that discuss the terms together, not
        documents that merely contain all of them somewhere. Deliberate —
        "dokumen yang menyebutkan X Y" asks for documents where X and Y
        are discussed together, not ones that happen to contain both
        tokens forty pages apart. Doc-level conjunction (one EXISTS per
        term) is the alternative and was not chosen.
        """
        unavailable = self._corpus_unavailable(require_chunks=query is not None)
        if unavailable is not None:
            return unavailable

        semantic_rows: list[dict[str, Any]] = []
        try:
            if query is None:
                doc_ids, snippets = self._aggregate_metadata(filters)
                match_used, approximate = "metadata", False
            elif match == "semantic":
                semantic_rows = self._aggregate_semantic(
                    query, semantic_candidates, filters
                )
                doc_ids = [r["doc_id"] for r in semantic_rows]
                snippets = {r["doc_id"]: r["snippet"] for r in semantic_rows}
                match_used, approximate = "semantic", True
            else:
                doc_ids, snippets = self._aggregate_keyword(
                    query, filters, snippet_limit=limit if mode == "list" else 0
                )
                match_used, approximate = "keyword", False
                if match == "hybrid":
                    # The tail is what keyword missed. Ask for the overlap
                    # too (candidates + len(doc_ids)) so that after
                    # subtracting the keyword hits there are still up to
                    # `semantic_candidates` genuinely new documents left,
                    # rather than a tail silently shortened by however many
                    # of the top-ranked ones keyword already found.
                    ranked = self._aggregate_semantic(
                        query, semantic_candidates + len(doc_ids), filters
                    )
                    kw_set = set(doc_ids)
                    semantic_rows = [r for r in ranked if r["doc_id"] not in kw_set][
                        :semantic_candidates
                    ]
                    match_used = "hybrid"
        except Exception as e:
            logger.error("[Corpus] aggregate failed | error=%s", e)
            return {"status": "error", "message": str(e), "count": 0}

        result: dict[str, Any] = {
            "status": "success" if doc_ids else "no_results",
            "mode": mode,
            "match": match_used,
            "approximate": approximate,
            "count": len(doc_ids),
        }

        if mode == "list":
            page = doc_ids[:limit]
            hydrated = self._hydrate_docs(page)
            result["documents"] = [
                {
                    **hydrated.get(doc_id, {"doc_id": doc_id}),
                    "matched_snippet": _trim_snippet(snippets.get(doc_id), query),
                }
                for doc_id in page
            ]
            result["returned"] = len(page)
            result["truncated"] = len(doc_ids) > limit
            if result["truncated"]:
                result["note"] = self._truncation_note(
                    "documents", len(doc_ids), len(page)
                )
        else:
            # count/facets stay exhaustive: `count` above is len(doc_ids),
            # the FULL match set, computed before this branch and never
            # touched by `limit`. Only the doc_ids array we hand back is
            # paged — some callers use it, so it isn't dropped outright,
            # just bounded the same way list mode's `documents` is.
            page = doc_ids[:limit]
            result["doc_ids"] = page
            result["returned"] = len(page)
            result["truncated"] = len(doc_ids) > limit
            if result["truncated"]:
                result["note"] = self._truncation_note(
                    "doc_ids", len(doc_ids), len(page)
                )

        if match_used == "hybrid":
            # Only two numbers here are properties of the corpus rather
            # than of the caller's parameters, so only two are reported.
            #
            # `exact_total` is a real count: every document whose body
            # literally contains the terms. `semantic_extra` is the SIZE
            # OF A RANKING the caller asked for -- request 200 candidates
            # and it returns 200, which says nothing about how many
            # documents are "semantically related". It is labelled as a
            # ranking so the model cannot report it as a total.
            #
            # Deliberately NOT reported: a keyword_only/both split. The
            # overlap between the exact hits and the semantic top-N moves
            # with semantic_candidates (measured: 29/5 at N=5 versus 7/27
            # at N=200 for the same query and the same count of 34), so
            # it is an artifact of the knob, not a finding -- the same
            # trap the removed similarity_threshold represented.
            result["provenance"] = {
                "exact_total": len(doc_ids),
                "semantic_extra": len(semantic_rows),
                "semantic_extra_is_a_ranking": True,
            }
        if semantic_rows:
            result["semantic_candidates"] = [
                {
                    "doc_id": r["doc_id"],
                    "similarity": r["similarity"],
                    "matched_snippet": _trim_snippet(r["snippet"], query),
                }
                for r in semantic_rows
            ]

        if group_by:
            try:
                result["facets"] = self._facets(doc_ids, group_by)
            except ValueError as e:
                result["facets_error"] = str(e)

        return result

    def _aggregate_metadata(
        self, filters: dict[str, Any] | None
    ) -> tuple[list[str], dict[str, str]]:
        """Filter-only aggregation over the documents mirror."""
        conn = self._get_connection()
        clause, params = self._build_filter_clause(filters, "d")
        rows = conn.execute(
            f"SELECT d.doc_id FROM {self.DOC_TABLE} d WHERE 1=1{clause} "
            f"ORDER BY d.doc_id",
            params,
        ).fetchall()
        return [r[0] for r in rows], {}

    def _aggregate_keyword(
        self, query: str, filters: dict[str, Any] | None, *, snippet_limit: int
    ) -> tuple[list[str], dict[str, str]]:
        """Exhaustive literal, conjunctive, body-text-only doc matching.

        Keep '%' and '_' literal in the body. Select at most one matching
        passage per document, and only fetch text for the requested list page.
        """
        terms = query.split()
        if not terms:
            return [], {}
        conn = self._get_connection()
        filter_clause, filter_params = self._build_filter_clause(filters, "d")
        literal_clause = " AND contains(lower(c.chunk_text), lower(?))" * len(terms)
        snippet = "NULL"
        params = [*filter_params, *terms]
        if snippet_limit > 0:
            snippet = (
                "CASE WHEN row_number() OVER (ORDER BY c.doc_id) <= ? "
                "THEN arg_min(c.chunk_text, c.chunk_id) END"
            )
            params.insert(0, snippet_limit)
        sql = f"""
            SELECT c.doc_id, {snippet} AS snippet
            FROM {self.CHUNK_TABLE} c
            JOIN {self.DOC_TABLE} d ON d.doc_id = c.doc_id
            WHERE 1=1{filter_clause}{literal_clause}
            GROUP BY c.doc_id
            ORDER BY c.doc_id
        """
        rows = conn.execute(sql, params).fetchall()
        return [r[0] for r in rows], {r[0]: r[1] for r in rows if r[1] is not None}

    def _aggregate_semantic(
        self,
        query: str,
        candidates: int,
        filters: dict[str, Any] | None,
    ) -> list[dict[str, Any]]:
        """Top-`candidates` documents by cosine similarity, best first.

        Returns a RANKING, never a set, and deliberately takes no
        similarity threshold. Measured over ten real queries on the live
        corpus, per-document max similarity tops out between 0.530
        ("separator") and 0.706 ("sumur eksplorasi"), and a single 0.5
        cutoff selects 6 documents for the first and 342 for the second.
        The absolute score tracks the query's own embedding scale, not
        document relevance, so no fixed threshold means the same thing
        twice and any count derived from one is an artifact. Rank within
        a single query IS stable, so rank is what callers get, with the
        score attached so they can say how close each match was.

        Scores every chunk (no top-K pool applied before scoring — see
        the pool-cap regression fixed in commit ad92fb8), dedups to the
        best chunk per document, then truncates the ranking.
        """
        conn = self._get_connection()
        filter_clause, filter_params = self._build_filter_clause(filters, "d")
        refused = self._probe_gate(self.META_TABLE, allow_seed=False)
        if refused is not None:
            raise ValueError(refused["message"])
        query_embedding = self._embed_query(query)
        dim = len(query_embedding)
        similarity = f"(1 - array_cosine_distance(c.embedding, ?::FLOAT[{dim}]))"

        sql = f"""
            WITH scored AS (
                SELECT c.doc_id, c.chunk_text, {similarity} AS similarity
                FROM {self.CHUNK_TABLE} c
                JOIN {self.DOC_TABLE} d ON d.doc_id = c.doc_id
                WHERE 1=1{filter_clause}
            )
            SELECT doc_id,
                   max(similarity) AS similarity,
                   arg_max(chunk_text, similarity) AS snippet
            FROM scored
            GROUP BY doc_id
            ORDER BY similarity DESC, doc_id
            LIMIT ?
        """
        params = [query_embedding, *filter_params, candidates]
        rows = conn.execute(sql, params).fetchall()
        return [
            {"doc_id": r[0], "similarity": round(float(r[1]), 4), "snippet": r[2]}
            for r in rows
        ]

    # group_by dimensions and how they aggregate. JSON-array columns expand
    # via json_each, so a document contributes to several buckets and the
    # buckets do NOT sum to the document count.
    _SCALAR_FACETS = ("doc_type", "doc_level")
    _JSON_FACETS = ("doc_topic", "wk_name", "field_name", "project_name")

    def _facets(self, doc_ids: list[str], group_by: str) -> dict[str, Any]:
        """Group the matched document set by one dimension."""
        if not doc_ids:
            return {"dimension": group_by, "multi_valued": False, "values": {}}
        conn = self._get_connection()
        placeholders = ", ".join("?" for _ in doc_ids)

        if group_by == "year":
            sql = (
                f"SELECT CAST(EXTRACT(year FROM d.doc_date) AS VARCHAR), COUNT(*) "
                f"FROM {self.DOC_TABLE} d WHERE d.doc_id IN ({placeholders}) "
                f"AND d.doc_date IS NOT NULL GROUP BY 1 ORDER BY 1"
            )
            multi = False
        elif group_by in self._SCALAR_FACETS:
            sql = (
                f"SELECT CAST(d.{group_by} AS VARCHAR), COUNT(*) "
                f"FROM {self.DOC_TABLE} d WHERE d.doc_id IN ({placeholders}) "
                f"GROUP BY 1 ORDER BY 1"
            )
            multi = False
        elif group_by in self._JSON_FACETS:
            sql = (
                f"SELECT json_extract_string(j.value, '$'), "
                f"COUNT(DISTINCT d.doc_id) "
                f"FROM {self.DOC_TABLE} d, json_each(d.{group_by}) j "
                f"WHERE d.doc_id IN ({placeholders}) GROUP BY 1 ORDER BY 1"
            )
            multi = True
        else:
            raise ValueError(
                f"unsupported group_by '{group_by}'; use one of: year, "
                f"{', '.join(self._SCALAR_FACETS + self._JSON_FACETS)}"
            )

        rows = conn.execute(sql, doc_ids).fetchall()
        return {
            "dimension": group_by,
            "multi_valued": multi,
            "values": {str(r[0]): r[1] for r in rows if r[0] is not None},
        }

    def get_document(
        self, doc_id: str, *, offset: int = 0, max_chars: int | None = None
    ) -> dict[str, Any] | None:
        """Fetch a document from the DuckDB mirror, optionally paging its markdown.

        ``offset`` is zero-based in Unicode characters. With ``max_chars`` set,
        DuckDB returns only that page plus ``total_chars`` for the original
        markdown. The default call retains the full, unmodified row shape.
        """
        if offset < 0 or (max_chars is not None and max_chars < 0):
            raise ValueError("offset and max_chars must be nonnegative")
        columns: tuple[str, ...] = _DOC_COLUMNS
        projection: list[str] = list(columns)
        params: list[Any] = []
        if max_chars is not None or offset:
            params.append(offset + 1)  # DuckDB substr starts at 1.
            if max_chars is None:
                page = "substr(markdown, ?)"
            else:
                page = "substr(markdown, ?, ?)"
                params.append(max_chars)
                projection.append("coalesce(length(markdown), 0) AS total_chars")
                columns = (*columns, "total_chars")
            projection[columns.index("markdown")] = f"{page} AS markdown"
        conn = self._get_connection()
        row = conn.execute(
            f"SELECT {', '.join(projection)} FROM {self.DOC_TABLE} WHERE doc_id = ?",
            [*params, doc_id],
        ).fetchone()
        if row is None:
            return None
        # DuckDB returns plain tuples (no column names attached), unlike
        # sqlite3.Row below -- zip against the shared column tuple to
        # rebuild the dict.
        doc: dict[str, Any] = dict(zip(columns, row, strict=True))
        return _parse_json_fields(doc, _DOC_JSON_FIELDS)

    def _get_document_by(self, column: str, value: Any) -> dict[str, Any] | None:
        """Fetch a `documents` row from the SQLite truth by one exact-match column.

        Shared by get_document_by_id and get_document_by_hash, which are
        otherwise identical apart from their WHERE column. `column` is
        always one of our own hardcoded literals, never caller input.
        """
        sconn = self._get_sqlite()
        row = sconn.execute(
            f"""
            SELECT {", ".join(_DOC_COLUMNS)}
            FROM {self.DOC_TABLE}
            WHERE {column} = ?
            LIMIT 1
            """,
            [value],
        ).fetchone()
        if row is None:
            return None

        # sqlite3.Row maps by the SQL result's column names (here, the
        # same _DOC_COLUMNS used to build the SELECT), so dict(row) already
        # matches the DuckDB reader's zip-based dict above.
        doc = dict(row)
        return _parse_json_fields(doc, _DOC_JSON_FIELDS)

    def get_document_by_id(self, doc_id: str) -> dict[str, Any] | None:
        """Fetch a stored document's full row by doc_id (SQLite truth), or None.

        Truth-backed read for callers that need guaranteed-fresh
        content rather than the mirror's refresh window -- e.g. export,
        which rewrites files a user diffs. See the module docstring's
        read-path routing rule. Returns the same shape as get_document.
        """
        return self._get_document_by("doc_id", doc_id)

    def get_document_by_hash(self, file_hash: str) -> dict[str, Any] | None:
        """Fetch a stored document's full row by file_hash (SQLite truth), or None."""
        return self._get_document_by("file_hash", file_hash)

    def close(self) -> None:
        """Close the database connections."""
        if self._conn:
            self._conn.close()
            self._conn = None
            self._reader_revision = None
        if self._sconn:
            with contextlib.suppress(Exception):
                self._sconn.close()
            self._sconn = None
