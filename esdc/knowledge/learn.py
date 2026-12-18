"""Stage section extractions, publish complete snapshots, then refresh dossiers."""

from __future__ import annotations

import hashlib
import json
import logging
import sqlite3
from collections.abc import Callable
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import duckdb

from esdc.configs import Config
from esdc.console import console
from esdc.data_cache import bump_data_revision
from esdc.knowledge import generation
from esdc.knowledge.dossier import ensure_dossier_table, generate_pod_dossier
from esdc.knowledge.extractor import extract_knowledge
from esdc.knowledge.freshness import (
    BasisGuard,
    compute_knowledge_basis,
    invalidate_knowledge_after_dependency_change,
    knowledge_freshness,
)
from esdc.knowledge.guideline import load_guideline
from esdc.knowledge.resolver import RegistryResolvers, resolve_mentions
from esdc.knowledge.sections import extract_document
from esdc.knowledge.store import KnowledgeStore
from esdc.pod_registry.migrations import _validate_existing_v2_registry

logger = logging.getLogger(__name__)


@dataclass
class LearnReport:
    docs_total: int = 0
    docs_processed: int = 0
    docs_skipped: int = 0
    docs_failed: int = 0
    edges_written: int = 0
    pod_document_added: int = 0
    claims_written: int = 0
    unresolved_mentions: int = 0
    dossiers_built: int = 0
    dossiers_skipped: int = 0
    proposals_pending: int = 0
    dry_run: bool = False
    projection_error: str | None = None
    unresolved: list[dict[str, str]] = field(default_factory=list)
    claims_rejected: int = 0


def _doc_source_hash(file_hash: str, guideline_hash: str) -> str:
    return hashlib.sha256(f"{file_hash}:{guideline_hash}".encode()).hexdigest()


@contextmanager
def _status(progress: bool, msg: str):
    """Dim spinner around a phase; no-op when progress is disabled."""
    if progress:
        with console.status(msg):
            yield
    else:
        yield


def _open_default_llm(
    *,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
) -> tuple[Callable[[str], str], str, str]:
    from esdc.configs import Config
    from esdc.providers import create_llm_from_config

    provider_config = Config.get_provider_config()
    if not provider_config:
        raise ValueError("No provider configured. Run 'esdc configs' first.")
    llm = create_llm_from_config(
        provider_config,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
    )
    provider = str(
        provider_config.get("name") or provider_config.get("provider_type") or ""
    )
    model = str(provider_config.get("model") or "")
    return (lambda p: str(llm.invoke(p).content)), provider, model


def run_learn(
    *,
    force: bool = False,
    dry_run: bool = False,
    limit: int | None = None,
    sqlite_conn: sqlite3.Connection | None = None,
    duck_conn: duckdb.DuckDBPyConnection | None = None,
    llm_caller: Callable[[str], str] | None = None,
    provider: str = "",
    model: str = "",
    progress: bool = True,
) -> LearnReport:
    report = LearnReport(dry_run=dry_run)
    close_sqlite = close_duck = False
    try:
        # The single truth is acquired first: the SQLite source, or its read-only
        # form for a dry run. The cache is not opened until this connection is idle
        # and validated as the current structure, so an invalid or busy source is
        # refused without touching the cache or a provider.
        if sqlite_conn is None:
            if dry_run:
                from esdc.pod_registry.store import get_sqlite_readonly_connection

                sqlite_conn = get_sqlite_readonly_connection()
                if sqlite_conn is None:
                    return report
            else:
                from esdc.pod_registry.store import get_sqlite_writer_connection

                sqlite_conn = get_sqlite_writer_connection()
            close_sqlite = True
        if sqlite_conn.in_transaction:
            raise RuntimeError("learn requires an idle SQLite connection")
        # The action source is validated before anything is created or written:
        # a wrong or missing current schema is refused, never repaired or
        # reinterpreted, and no LLM work is started for it.
        _validate_existing_v2_registry(sqlite_conn)
        # Only now is the disposable cache acquired, for a run that can write.
        if duck_conn is None and not dry_run:
            from esdc.dbmanager import get_duckdb_connection

            duck_conn = get_duckdb_connection(Config.get_db_file(), read_only=False)
            close_duck = True
        guideline = load_guideline()
        store = KnowledgeStore(sqlite_conn, allow_stale=True, revision_managed=True)
        enabled = Config.get_iris_config()["section_learning"]
        corpus_cfg = Config.get_corpus_config()
        provider_cfg = (
            (Config.get_provider_config() or {})
            if llm_caller is None and not dry_run
            else {}
        )
        context_tokens = int(
            provider_cfg.get("num_ctx") or corpus_cfg.get("num_ctx") or 16384
        )
        output_tokens = int(corpus_cfg.get("extract_max_tokens") or 8192)
        model_key = json.dumps(
            [
                provider
                or provider_cfg.get("name")
                or provider_cfg.get("provider_type"),
                model or provider_cfg.get("model"),
                context_tokens,
                output_tokens,
                enabled,
            ]
        )
        if not dry_run:
            store.ensure_tables()

        def capture_inputs():
            # Basis, document text, and per-document cache markers must share a
            # single SQLite snapshot. A WAL writer can otherwise change text
            # between the basis calculation and the document read.
            guard = BasisGuard(sqlite_conn, guideline.content_hash, enabled)
            sqlite_conn.execute("BEGIN")
            try:
                current_freshness = knowledge_freshness(sqlite_conn)
                run_basis = current_freshness.basis_sha256
                if run_basis is None:
                    raise RuntimeError("knowledge basis unavailable during setup")
                basis_changed = bool(
                    current_freshness.stored_basis_sha256
                    != current_freshness.basis_sha256
                )
                documents_exists = (
                    sqlite_conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='documents'"
                    ).fetchone()
                    is not None
                )
                learn_state_exists = (
                    sqlite_conn.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' "
                        "AND name='learn_state'"
                    ).fetchone()
                    is not None
                )
                docs = (
                    sqlite_conn.execute(
                        "SELECT doc_id, file_hash, doc_type, doc_date, subject, "
                        "markdown "
                        "FROM documents ORDER BY doc_date, doc_id"
                    ).fetchall()
                    if documents_exists
                    else []
                )
                state = None
                if sqlite_conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='learn_generation'"
                ).fetchone():
                    state = sqlite_conn.execute(
                        "SELECT active,candidate,basis,model_key "
                        "FROM learn_generation WHERE singleton_id=1"
                    ).fetchone()
                complete = bool(
                    current_freshness.fresh
                    and state
                    and state[0]
                    and not state[1]
                    and state[2] == run_basis
                    and state[3] == model_key
                    and not force
                    and learn_state_exists
                    and all(
                        not store.needs_learn(
                            d["doc_id"],
                            _doc_source_hash(d["file_hash"], guideline.content_hash),
                            run_basis,
                        )
                        for d in docs
                    )
                )
                staged = set()
                if (
                    state
                    and state[1]
                    and state[2] == run_basis
                    and state[3] == model_key
                    and not force
                ):
                    staged = {
                        r[0]
                        for r in sqlite_conn.execute(
                            "SELECT doc_id FROM learn_candidate_doc WHERE generation=?",
                            (state[1],),
                        )
                    }
                pending = (
                    [] if complete else [d for d in docs if d["doc_id"] not in staged]
                )
                docs_skipped = len(docs) - len(pending)
                sqlite_conn.commit()
                return (
                    current_freshness,
                    run_basis,
                    basis_changed,
                    docs,
                    pending,
                    docs_skipped,
                    complete,
                    guard,
                )
            except BaseException:
                sqlite_conn.rollback()
                raise

        (
            current_freshness,
            run_basis,
            basis_changed,
            docs,
            pending,
            docs_skipped,
            complete,
            guard,
        ) = capture_inputs()
        candidate = None
        if not dry_run and not complete:
            # Confirm the captured inputs are still current before clearing
            # derived state. Retry the short read snapshot if a writer won
            # the gap after it was released; no lock spans provider work.
            for _attempt in range(3):
                sqlite_conn.execute("BEGIN IMMEDIATE")
                try:
                    if compute_knowledge_basis(sqlite_conn) != run_basis:
                        sqlite_conn.rollback()
                        (
                            current_freshness,
                            run_basis,
                            basis_changed,
                            docs,
                            pending,
                            docs_skipped,
                            complete,
                            guard,
                        ) = capture_inputs()
                        if complete:
                            break
                        continue
                    if basis_changed:
                        invalidate_knowledge_after_dependency_change(
                            sqlite_conn, actor="corpus:learn", force=True
                        )
                    if (
                        load_guideline().content_hash != guideline.content_hash
                        or Config.get_iris_config()["section_learning"] != enabled
                    ):
                        raise RuntimeError(
                            "learning configuration changed during setup"
                        )
                    candidate = generation.start(
                        sqlite_conn, run_basis, model_key, force
                    )
                    guard.staged()
                    sqlite_conn.commit()
                    break
                except BaseException:
                    sqlite_conn.rollback()
                    raise
            else:
                raise RuntimeError(
                    "knowledge dependencies changed repeatedly during learn setup"
                )

        report.docs_total = len(docs)
        report.docs_skipped = docs_skipped
        if limit is not None:
            pending = pending[:limit]

        if dry_run:
            report.docs_processed = len(pending)
            return report
        if duck_conn is None:
            raise RuntimeError("DuckDB connection is required for corpus learn")

        def check() -> None:
            nonlocal dependencies_changed
            if candidate is None:
                raise RuntimeError("no active learning candidate")
            if dependencies_changed:
                raise RuntimeError("knowledge inputs changed during this run")
            try:
                generation.check_candidate(sqlite_conn, candidate, run_basis, guard)
            except RuntimeError:
                dependencies_changed = True
                raise

        def guarded_call(prompt: str) -> str:
            check()
            if extraction_caller is None:
                raise RuntimeError("extraction caller was not initialized")
            try:
                result = extraction_caller(prompt)
            finally:
                if sqlite_conn.in_transaction:
                    sqlite_conn.rollback()
                    raise RuntimeError("provider left an open SQLite transaction")
            check()
            return result

        dependencies_changed = False
        extraction_caller: Callable[[str], str] | None = llm_caller
        dossier_caller: Callable[[str], str] | None = llm_caller

        def open_default_callers() -> tuple[Callable[[str], str], Callable[[str], str]]:
            nonlocal extraction_caller, dossier_caller, provider, model
            if extraction_caller is None or dossier_caller is None:
                extraction_caller, provider, model = _open_default_llm(
                    max_output_tokens=(
                        int(corpus_cfg.get("extract_max_tokens") or 0) or None
                    ),
                    timeout_seconds=(
                        float(corpus_cfg.get("extract_timeout_seconds") or 0) or None
                    ),
                )
                dossier_caller, _, _ = _open_default_llm()
            return extraction_caller, dossier_caller

        # Phases 2+3: extraction + resolution
        from esdc.corpus.pipeline import _progress_with_status

        handle = None
        resolvers = None
        with ExitStack() as stack:
            if progress and pending:
                handle = stack.enter_context(
                    _progress_with_status("learn", len(pending), "docs")
                )

            for doc in pending:
                doc_id = doc["doc_id"]
                if handle is not None:
                    handle.file(doc_id)
                src_hash = _doc_source_hash(doc["file_hash"], guideline.content_hash)
                try:
                    check()
                    if extraction_caller is None:
                        extraction_caller, _ = open_default_callers()
                    extraction, rejected = extract_document(
                        sqlite_conn,
                        doc,
                        guideline,
                        guarded_call,
                        extract_knowledge,
                        model_key,
                        enabled,
                        context_tokens,
                        output_tokens,
                        check,
                        guard.staged,
                    )
                    with generation.write(sqlite_conn):
                        check()
                        assert candidate is not None  # Guaranteed by check().
                        if resolvers is None:
                            resolvers = RegistryResolvers(sqlite_conn)
                        resolution = resolve_mentions(doc_id, extraction, resolvers)
                        payload = {
                            "source_hash": src_hash,
                            "edges": [
                                asdict(
                                    replace(
                                        e,
                                        evidence_date=doc["doc_date"],
                                        source="documents",
                                    )
                                )
                                for e in resolution.edges
                            ],
                            "claims": [asdict(c) for c in resolution.claims],
                            "proposals": extraction.unknown_types,
                        }
                        generation.stage(
                            sqlite_conn,
                            store,
                            candidate,
                            run_basis,
                            doc_id,
                            payload,
                            current_freshness.fresh,
                        )
                        guard.staged()
                    report.claims_rejected += rejected
                    report.edges_written += len(resolution.edges)
                    report.claims_written += len(resolution.claims)
                    report.unresolved_mentions += len(resolution.unresolved)
                    report.unresolved.extend(resolution.unresolved)
                    report.docs_processed += 1
                except Exception as e:  # noqa: BLE001 - one bad doc must not stop learn
                    logger.error("[Learn] doc_failed | doc_id=%s error=%s", doc_id, e)
                    report.docs_failed += 1
                if handle is not None:
                    handle.advance()

        if candidate is not None and limit is None and not report.docs_failed:
            with _status(progress, "publishing knowledge"):
                link_report = generation.publish(
                    sqlite_conn,
                    duck_conn,
                    store,
                    candidate,
                    run_basis,
                    {doc["doc_id"] for doc in docs},
                )
                report.edges_written += link_report.edges_written
                report.unresolved.extend(link_report.unresolved)
                report.pod_document_added = link_report.pod_document_added
                complete = True

        # Dossier calls are permitted only for a complete, current snapshot.
        ensure_dossier_table(duck_conn)
        pod_ids = (
            [
                r[0]
                for r in sqlite_conn.execute(
                    "SELECT DISTINCT dst_id FROM kg_edge "
                    "WHERE rel = 'ABOUT_POD' ORDER BY dst_id"
                ).fetchall()
            ]
            if complete and limit is None and knowledge_freshness(sqlite_conn).fresh
            else []
        )
        if pod_ids and dossier_caller is None:
            _, dossier_caller = open_default_callers()
        handle = None
        with ExitStack() as stack:
            if progress and pod_ids:
                handle = stack.enter_context(
                    _progress_with_status("dossiers", len(pod_ids), "pods")
                )
            for pod_id in pod_ids:
                if not guard.matches(run_basis):
                    break
                if dossier_caller is None:
                    raise RuntimeError("dossier caller was not initialized")
                if handle is not None:
                    handle.file(pod_id)
                status = generate_pod_dossier(
                    pod_id,
                    sqlite_conn,
                    duck_conn,
                    store,
                    guideline.content_hash,
                    dossier_caller,
                    provider=provider,
                    model=model,
                    force=force,
                    guard=guard,
                    run_basis=run_basis,
                )
                if status == "built":
                    report.dossiers_built += 1
                else:
                    report.dossiers_skipped += 1
                if handle is not None:
                    handle.advance()

        report.proposals_pending = len(store.pending_proposals())

        # insert_document no longer writes the mirror row (Task 7), so the
        # mirror is only correct once the batch ends with a refresh. There
        # is no CorpusStore in scope here -- run_learn works directly
        # against the sqlite_conn/duck_conn it was given (which may be
        # test-injected, on non-default paths) -- so refresh the mirror
        # against those same connections rather than opening a second,
        # independently-pathed CorpusStore.
        from esdc.corpus.mirror import refresh_all

        sqlite_path_str = sqlite_conn.execute("PRAGMA database_list").fetchone()[2]
        if not sqlite_path_str:
            # In-memory sqlite_conn (tests inject this): PRAGMA
            # database_list's file column is '' for :memory: databases, so
            # Path('') would resolve to '.' and ATTACH the wrong database,
            # failing every time. There is no on-disk truth to refresh the
            # mirror from in that case, so skip rather than attempt-and-warn.
            logger.debug("[Learn] sqlite_conn is in-memory, skipping mirror refresh")
        else:
            sqlite_path = Path(sqlite_path_str)
            # Claims and graph edges are served directly from SQLite, even
            # when the subsequent DuckDB mirror refresh fails.
            bump_data_revision(sqlite_path)
            # Best-effort: DuckDB is single-writer, so this can lose the
            # write lock to a concurrent corpus command. Everything above is
            # already committed to the SQLite truth, so a refresh failure
            # here means the mirror is stale, not that learn failed -- same
            # non-fatal contract as the portal's _refresh_mirror_after_save.
            with _status(progress, "refreshing mirror"):
                try:
                    refresh_all(duck_conn, sqlite_path)
                except Exception as e:
                    report.projection_error = str(e) or type(e).__name__
                    logger.warning(
                        "[Learn] mirror_refresh_failed | error=%s -- run "
                        "`esdc corpus sync` to converge",
                        e,
                    )

        if report.projection_error is None:
            with _status(progress, "checkpointing"):
                duck_conn.execute("CHECKPOINT")

        if close_duck:
            try:
                from esdc.chat.tools import invalidate_tool_cache, reset_sql_cache

                reset_sql_cache()
                invalidate_tool_cache()
            except ImportError:
                bump_data_revision()
        else:
            # An injected DuckDB connection can refer to another file or to
            # an in-memory database with no shared cache.
            try:
                row = duck_conn.execute(
                    "SELECT path FROM duckdb_databases() "
                    "WHERE database_name = current_database()"
                ).fetchone()
            except duckdb.Error as e:
                logger.warning("[Learn] could not identify DB for invalidation: %s", e)
            else:
                if row and row[0]:
                    bump_data_revision(row[0])
        return report
    finally:
        # Every connection this function acquired is closed, and one failing close
        # must not skip the other. A close failure is reported as a warning so the
        # original failure survives; connections the caller supplied stay
        # caller-owned.
        for label, acquired_conn, acquired in (
            ("sqlite", sqlite_conn, close_sqlite),
            ("duck", duck_conn, close_duck),
        ):
            if not acquired or acquired_conn is None:
                continue
            try:
                acquired_conn.close()
            except Exception as close_error:  # noqa: BLE001 - must not skip the other close
                logger.warning(
                    "[Learn] close_failed | connection=%s error=%s", label, close_error
                )
