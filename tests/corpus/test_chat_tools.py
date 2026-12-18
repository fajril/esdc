"""Tests for the iris chat tools `search_documents` and `read_document`.

Monkeypatch choice: the tools construct ``CorpusStore()`` via
``_chat_corpus()``, which resolves ``db_path`` via
``Config.get_chat_db_path()`` and the client via the factory
``embedders.get_embedder``. We patch both so the real constructor
path is exercised against a tmp DuckDB with a FakeEmbedder, and nothing
here reaches the network.
The tool result cache is redirected to a tmp diskcache for isolation.
"""

import json
from pathlib import Path

import diskcache
import duckdb
import pytest

from esdc import embedders
from esdc.corpus.chunker import Chunk
from esdc.corpus.store import CorpusStore


def _fake_vector(text: str) -> list[float]:
    """Deterministic text-dependent 3-dim vector, normalized.

    Same bucketing trick as tests/corpus/test_store.py so cosine
    ranking is text-dependent and testable.
    """
    v = [1.0, 1.0, 1.0]
    for ch in text.lower():
        if "a" <= ch <= "i":
            v[0] += 1.0
        elif "j" <= ch <= "r":
            v[1] += 1.0
        elif "s" <= ch <= "z":
            v[2] += 1.0
    norm = sum(x * x for x in v) ** 0.5
    return [x / norm for x in v]


class FakeEmbedder:
    model = "fake-embed"

    def generate_embedding(self, text: str) -> list[float]:
        return _fake_vector(text)

    def generate_embeddings_batch(self, texts: list[str]) -> list[list[float]]:
        return [_fake_vector(t) for t in texts]


DOC = {
    "doc_id": "abc123",
    "file_name": "s.pdf",
    "file_path": "/x/s.pdf",
    "file_hash": "ab" * 32,
    "doc_type": "surat",
    "doc_number": "SRT-1",
    "doc_date": "2026-01-05",
    "subject": "Persetujuan",
    "sender": "SKK",
    "recipient": "KKKS",
    "doc_level": "field",
    "wk_name": "Rokan",
    "field_name": "Duri",
    "project_name": None,
    "raw_entities": "{}",
    "metadata": "{}",
    "markdown": "# Surat\nisi",
    "extraction_method": "native",
    "page_count": 1,
}

LONG_DOC = {
    **DOC,
    "doc_id": "long01",
    "file_name": "long.pdf",
    "file_path": "/x/long.pdf",
    "file_hash": "cd" * 32,
    "markdown": "# Panjang\n" + ("isi dokumen panjang sekali " * 20),
}


@pytest.fixture
def tool_env(tmp_path: Path, monkeypatch):
    """Redirect CorpusStore defaults + tool cache to tmp resources.

    Uses importlib.import_module for lazy-loading; the old star-import
    shadowing of `esdc.chat` was fixed in __init__.py so direct imports
    now work too, but importlib is fine here and keeps the fixture
    self-contained.
    """
    import importlib

    from esdc.configs import Config

    tools_mod = importlib.import_module("esdc.chat.tools")

    db_path = tmp_path / "corpus.duckdb"
    monkeypatch.setattr(Config, "get_db_file", classmethod(lambda cls: db_path))
    monkeypatch.setattr(
        Config, "get_cache_dir", classmethod(lambda cls: tmp_path / "cache")
    )
    client = FakeEmbedder()
    monkeypatch.setattr(embedders, "get_embedder", lambda backend=None: client)
    monkeypatch.setattr(tools_mod, "_corpus_embedder", None)

    cache = diskcache.Cache(str(tmp_path / "tool_cache"))
    monkeypatch.setattr(tools_mod, "_get_tool_cache", lambda: cache)
    yield db_path
    cache.close()


@pytest.fixture
def populated(tool_env: Path) -> Path:
    """Build a tmp DuckDB with one short and one long document ingested."""
    store = CorpusStore(db_path=tool_env, embedder=FakeEmbedder(), read_only=False)
    store.ensure_tables()
    store.insert_document(DOC, [Chunk(0, "Surat", "persetujuan POD lapangan Duri")])
    store.insert_document(LONG_DOC, [Chunk(0, None, "notulen rapat panjang")])
    store.refresh_mirror()  # search() hydrates/joins off the mirror, not insert
    store.rebuild_indexes()
    store.close()
    return tool_env


def test_search_documents_returns_inserted_doc(populated, monkeypatch):
    from esdc.chat.tools import search_documents
    from esdc.configs import Config

    monkeypatch.setattr(Config, "get_chat_db_path", lambda: populated)
    monkeypatch.setattr(Config, "get_db_file", lambda: populated.with_name("other.db"))
    result = json.loads(search_documents.invoke({"query": "persetujuan POD Duri"}))
    assert result["status"] == "success"
    assert result["count"] >= 1
    top = result["results"][0]
    assert top["doc_id"] == "abc123"
    assert top["file_name"] == "s.pdf"
    assert "score" in top


def test_search_documents_filter_excludes(populated):
    from esdc.chat.tools import search_documents

    result = json.loads(
        search_documents.invoke({"query": "persetujuan POD", "doc_type": "mom"})
    )
    assert result["status"] == "no_results"
    assert result["results"] == []


def test_search_documents_doc_topic_filter(tool_env):
    from esdc.chat.tools import search_documents

    store = CorpusStore(db_path=tool_env, embedder=FakeEmbedder(), read_only=False)
    store.ensure_tables()
    doc = dict(DOC)
    doc["doc_topic"] = ["wpnb"]
    store.insert_document(doc, [Chunk(0, None, "rencana kerja dan anggaran")])
    store.refresh_mirror()  # search() hydrates/joins off the mirror, not insert
    store.rebuild_indexes()
    store.close()

    result = json.loads(
        search_documents.invoke({"query": "rencana kerja", "doc_topic": "wpnb"})
    )
    assert result["status"] == "success"
    assert result["results"][0]["doc_topic"] == ["wpnb"]

    excluded = json.loads(
        search_documents.invoke({"query": "rencana kerja", "doc_topic": "afe"})
    )
    assert excluded["status"] == "no_results"


def test_search_documents_empty_db_not_available(tool_env):
    from esdc.chat.tools import search_documents

    result = json.loads(search_documents.invoke({"query": "persetujuan POD"}))
    assert result["status"] == "not_available"
    assert "esdc corpus extract" in result["message"]
    assert "esdc corpus commit" in result["message"]


def test_aggregate_documents_counts_exhaustively(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(
        aggregate_documents.invoke({"query": "persetujuan", "mode": "count"})
    )
    assert result["status"] in ("success", "no_results")
    assert result["match"] == "hybrid"  # tool default flipped in Task 5
    assert result["approximate"] is False
    assert "count" in result


def test_aggregate_documents_metadata_only_filter(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(
        aggregate_documents.invoke({"mode": "list", "doc_type": "surat"})
    )
    assert result["count"] == 2  # both DOC and LONG_DOC are doc_type=surat
    assert len(result["documents"]) == 2


def test_aggregate_documents_list_mode_truncated_flags(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(
        aggregate_documents.invoke({"mode": "list", "doc_type": "surat", "limit": 1})
    )
    assert result["count"] == 2  # both DOC and LONG_DOC are doc_type=surat
    assert result["returned"] == 1
    assert result["truncated"] is True
    assert "note" in result


def test_aggregate_documents_count_mode_doc_ids_bounded(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(
        aggregate_documents.invoke({"mode": "count", "doc_type": "surat", "limit": 1})
    )
    assert result["count"] == 2
    assert len(result["doc_ids"]) == 1
    assert result["returned"] == 1
    assert result["truncated"] is True
    assert "note" in result


def test_aggregate_documents_not_available_carries_ingest_hint(tool_env):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(aggregate_documents.invoke({"query": "apapun"}))
    assert result["status"] == "not_available"
    assert "esdc corpus extract" in result["message"]


def test_search_documents_missing_embed_text_degrades_then_repairs(populated):
    """An upgraded install missing embed_text degrades actionably, not silently.

    A pre-branch DuckDB has document_chunks populated but lacks the
    embed_text column that this branch's ``_vector_search`` selects. The
    serving path must NOT self-heal mid-query: ``search_documents`` reports
    ``not_available`` with the maintenance hint. A writable maintenance
    pass (``ensure_tables``) then repairs the schema and search works.
    """
    from esdc.chat.tools import search_documents

    conn = duckdb.connect(str(populated))
    conn.execute("INSTALL vss")
    conn.execute("LOAD vss")
    conn.execute("SET hnsw_enable_experimental_persistence = true")
    # The HNSW index blocks dropping any column positioned before it;
    # drop it first (search() rebuilds via a sequential scan just fine).
    conn.execute("DROP INDEX IF EXISTS idx_hnsw_chunks")
    conn.execute("ALTER TABLE document_chunks DROP COLUMN embed_text")
    conn.close()

    result = json.loads(search_documents.invoke({"query": "persetujuan POD Duri"}))
    assert result["status"] == "not_available"
    assert "embed_text" in result["message"]
    assert "esdc corpus extract" in result["message"]
    assert "esdc corpus commit" in result["message"]

    # Writable maintenance (esdc corpus commit / CLI open path) repairs.
    store = CorpusStore(db_path=populated, embedder=FakeEmbedder(), read_only=False)
    store.ensure_tables()
    store.close()

    repaired = json.loads(search_documents.invoke({"query": "persetujuan POD Duri"}))
    assert repaired["status"] in ("success", "no_results")


def test_non_vector_tools_work_with_a_retired_embedding_config(
    populated, monkeypatch
):
    """Keyword/metadata aggregation and document reads need no embedding client."""
    import esdc.chat.tools as tools_mod
    from esdc.embedders import EmbeddingConfigError

    def boom(backend=None):
        raise EmbeddingConfigError(
            "[Embedding] backend 'local' needs an HTTP embedding service"
        )

    monkeypatch.setattr(embedders, "get_embedder", boom)
    monkeypatch.setattr(tools_mod, "_corpus_embedder", None)
    monkeypatch.setattr(tools_mod, "_corpus_embedder_signature", None)

    read = json.loads(tools_mod.read_document.invoke({"doc_id": "abc123"}))
    assert read["status"] == "success"

    metadata = json.loads(
        tools_mod.aggregate_documents.invoke({"mode": "count", "doc_type": "surat"})
    )
    assert metadata.get("status") != "error"
    assert metadata["count"] == 2

    keyword = json.loads(
        tools_mod.aggregate_documents.invoke(
            {"query": "persetujuan", "match": "keyword", "mode": "count"}
        )
    )
    assert keyword.get("status") in ("success", "no_results")
    assert keyword["count"] >= 1


def test_read_document_returns_markdown_and_metadata(populated):
    from esdc.chat.tools import read_document

    result = json.loads(read_document.invoke({"doc_id": "abc123"}))
    assert result["status"] == "success"
    doc = result["document"]
    assert doc["markdown"] == "# Surat\nisi"
    assert doc["truncated"] is False
    assert doc["file_name"] == "s.pdf"
    assert doc["subject"] == "Persetujuan"
    assert doc["doc_type"] == "surat"
    assert doc["wk_name"] == "Rokan"
    # Noise fields are stripped from the agent-facing payload.
    assert "embedding_model" not in doc
    assert "raw_entities" not in doc
    assert "metadata" not in doc


def test_read_document_truncates_markdown(populated):
    from esdc.chat.tools import read_document

    result = json.loads(read_document.invoke({"doc_id": "long01", "max_chars": 50}))
    assert result["status"] == "success"
    doc = result["document"]
    assert doc["truncated"] is True
    assert len(doc["markdown"]) <= 50


def test_document_pages_keep_json_valid_and_reconstruct_text(populated):
    from esdc.chat.tools import read_document

    markdown = '中\n"escaped"\\\t' * 1300
    with duckdb.connect(str(populated)) as conn:
        conn.execute("LOAD vss")
        conn.execute(
            "UPDATE documents SET markdown = ? WHERE doc_id = 'abc123'", [markdown]
        )
    text, offset = "", 0
    for _ in range(12):
        response = read_document.invoke({"doc_id": "abc123", "offset": offset})
        assert len(response) <= 10_000
        page = json.loads(response)["document"]
        assert page["doc_id"] == "abc123"
        assert page["file_name"] == "s.pdf"
        assert page["total_chars"] == len(markdown)
        assert page["offset"] == len(text)
        text += page["markdown"]
        offset = page["next_offset"]
        if offset is None:
            break
        assert offset == len(text)
        assert page["truncated"]
    assert text == markdown


def test_search_cache_rechecks_no_results_after_mirror_refresh(populated):
    from esdc.chat.tools import aggregate_documents, search_documents

    query = {"query": "rapat", "doc_type": "mom"}
    assert json.loads(search_documents.invoke(query))["status"] == "no_results"
    assert json.loads(aggregate_documents.invoke({"doc_type": "mom"}))["count"] == 0
    store = CorpusStore(db_path=populated, embedder=FakeEmbedder(), read_only=False)
    try:
        store.ensure_tables()
        store.insert_document(
            {**DOC, "doc_id": "minutes", "doc_type": "mom", "file_hash": "ef" * 32},
            [Chunk(0, None, "rapat")],
        )
        store.refresh_mirror()
        store.rebuild_indexes()
    finally:
        store.close()
    assert (
        json.loads(search_documents.invoke(query))["results"][0]["doc_id"] == "minutes"
    )
    assert json.loads(aggregate_documents.invoke({"doc_type": "mom"}))["count"] == 1


def test_corpus_key_tracks_model_instruction_and_rerank(tool_env, monkeypatch):
    from dataclasses import replace

    from esdc.chat.tools import _tool_cache_key
    from esdc.configs import Config
    from esdc.model_runtime import ResolvedTarget, ResolvedTask

    options = dict(Config.get_corpus_config())
    monkeypatch.setattr(Config, "get_corpus_config", lambda: options)
    monkeypatch.setattr(embedders, "config_signature", lambda: ("service",))
    target = ResolvedTarget("connection", {}, "ranker")
    task = ResolvedTask("rerank", "model", False, target)
    monkeypatch.setattr(Config, "resolve_model_task", lambda role: task)

    def key():
        return _tool_cache_key("search_documents", query="rapat", limit=5, year=2025)

    keys = [key()]
    options["query_instruct"] = not options["query_instruct"]
    keys.append(key())
    options["rerank_pool"] += 1
    keys.append(key())
    task = replace(task, enabled=True)
    keys.append(key())
    task = replace(task, primary=replace(target, model="another-model"))
    keys.append(key())
    monkeypatch.setattr(embedders, "MODEL_ID", "other-space")
    keys.append(key())
    monkeypatch.setattr(embedders, "config_signature", lambda: ("other-service",))
    keys.append(key())
    assert len(set(keys)) == len(keys)


def test_search_documents_and_fanout_share_only_document_hits(populated, monkeypatch):
    from unittest.mock import Mock

    from esdc.chat.tools import search_documents, semantic_search

    calls = 0
    search = CorpusStore.search

    def spy(*args, **kwargs):
        nonlocal calls
        calls += 1
        return search(*args, **kwargs)

    resolver = Mock()
    resolver.hybrid_search.return_value = {"status": "error", "message": "transient"}
    monkeypatch.setattr("esdc.chat.tools._get_semantic_resolver", lambda: resolver)
    monkeypatch.setattr(CorpusStore, "search", spy)
    doc = json.loads(search_documents.invoke({"query": "rapat"}))
    for _ in range(2):
        response = json.loads(semantic_search.invoke({"query": "rapat"}))
        assert response["documents"] == doc
        assert response["remarks"]["status"] == "error"
    assert calls == 1
    assert resolver.hybrid_search.call_count == 2


def test_keyword_fallback_empty_result_is_retried_as_semantic(tool_env, monkeypatch):
    from unittest.mock import Mock

    from esdc.chat.tools import semantic_search

    resolver = Mock()
    resolver.hybrid_search.side_effect = [
        {"status": "not_available"},
        {"status": "success", "results": [{"project_id": "P1"}]},
    ]
    monkeypatch.setattr("esdc.chat.tools._get_semantic_resolver", lambda: resolver)
    monkeypatch.setattr(
        "esdc.chat.tools._search_remarks_via_fts",
        lambda *args, **kwargs: {"status": "no_results"},
    )
    args = {"query": "transient embedding failure"}
    assert json.loads(semantic_search.invoke(args))["remarks"]["status"] == "no_results"
    assert json.loads(semantic_search.invoke(args))["remarks"]["status"] == "success"


def test_read_document_unknown_id_not_found(populated):
    from esdc.chat.tools import read_document

    result = json.loads(read_document.invoke({"doc_id": "nope"}))
    assert result["status"] == "not_found"
    assert result["doc_id"] == "nope"


class ExplodingStore:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("store exploded")


class _ReadinessFailStore:
    """Double: validates as a readiness failure before any query runs."""

    def __init__(self, *args, **kwargs):
        pass

    def validate_readiness(self, operation="search"):
        from esdc.corpus.store import CorpusNotReadyError

        raise CorpusNotReadyError(f"Corpus schema is out of date ({operation}).")

    def close(self):
        pass


class _SqlFailStore:
    """Double: readiness passes, then the query hits an unrelated SQL defect."""

    def __init__(self, *args, **kwargs):
        pass

    def validate_readiness(self, operation="search"):
        pass

    def search(self, *args, **kwargs):
        raise RuntimeError("Binder Error: unrelated column does not exist")

    def aggregate(self, *args, **kwargs):
        raise RuntimeError("Binder Error: unrelated column does not exist")

    def get_document(self, *args, **kwargs):
        raise RuntimeError("Binder Error: unrelated column does not exist")

    def close(self):
        pass


def test_tools_never_raise_on_store_explosion(tool_env, monkeypatch):
    import importlib

    from esdc.chat.tools import read_document, search_documents

    store_mod = importlib.import_module("esdc.corpus.store")

    monkeypatch.setattr(store_mod, "CorpusStore", ExplodingStore)

    result = json.loads(search_documents.invoke({"query": "anything at all"}))
    assert result["status"] == "error"

    result = json.loads(read_document.invoke({"doc_id": "abc123"}))
    assert result["status"] == "error"


def test_search_documents_readiness_failure_is_not_available_with_hint(
    tool_env, monkeypatch
):
    from esdc.chat.tools import search_documents

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _ReadinessFailStore)

    result = json.loads(search_documents.invoke({"query": "persetujuan POD"}))
    assert result["status"] == "not_available"
    assert "esdc corpus extract" in result["message"]
    assert result["query"] == "persetujuan POD"


def test_search_documents_unrelated_sql_error_is_error_envelope(tool_env, monkeypatch):
    from esdc.chat.tools import search_documents

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _SqlFailStore)

    result = json.loads(search_documents.invoke({"query": "persetujuan POD"}))
    assert result["status"] == "error"
    assert "Binder Error" in result["message"]
    assert "esdc corpus extract" not in result["message"]
    assert result["query"] == "persetujuan POD"


def test_aggregate_documents_readiness_failure_is_not_available_with_hint(
    tool_env, monkeypatch
):
    from esdc.chat.tools import aggregate_documents

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _ReadinessFailStore)

    result = json.loads(aggregate_documents.invoke({"query": "persetujuan"}))
    assert result["status"] == "not_available"
    assert "esdc corpus extract" in result["message"]
    assert result["query"] == "persetujuan"


def test_read_document_readiness_failure_is_not_available_with_hint(
    tool_env, monkeypatch
):
    from esdc.chat.tools import read_document

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _ReadinessFailStore)

    result = json.loads(read_document.invoke({"doc_id": "abc123"}))
    assert result["status"] == "not_available"
    assert "esdc corpus extract" in result["message"]
    assert result["doc_id"] == "abc123"


def test_aggregate_documents_unrelated_sql_error_is_error_envelope(
    tool_env, monkeypatch
):
    from esdc.chat.tools import aggregate_documents

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _SqlFailStore)

    result = json.loads(aggregate_documents.invoke({"query": "persetujuan"}))
    assert result["status"] == "error"
    assert "Binder Error" in result["message"]


def test_read_document_unrelated_sql_error_is_error_envelope(tool_env, monkeypatch):
    from esdc.chat.tools import read_document

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _SqlFailStore)

    result = json.loads(read_document.invoke({"doc_id": "abc123"}))
    assert result["status"] == "error"
    assert "Binder Error" in result["message"]


def test_semantic_search_corpus_readiness_is_not_available_with_hint(
    tool_env, monkeypatch
):
    """Expected readiness failure in the fan-out is not_available, remarks intact."""
    from unittest.mock import Mock, patch

    import esdc.chat.tools as tools_mod
    from esdc.chat.tools import semantic_search

    monkeypatch.setattr("esdc.corpus.store.CorpusStore", _ReadinessFailStore)
    tools_mod.invalidate_tool_cache()

    with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
        mock_resolver = Mock()
        mock_resolver.hybrid_search.return_value = {
            "status": "no_results",
            "count": 0,
            "results": [],
        }
        mock_resolver.close = Mock()
        resolver_cls.return_value = mock_resolver

        result = json.loads(semantic_search.invoke({"query": "kendala teknis"}))

    assert result["remarks"]["status"] == "no_results"
    assert result["documents"]["status"] == "not_available"
    assert "esdc corpus extract" in result["documents"]["message"]


def test_semantic_search_missing_db_reaches_fts_fallback(tool_env, monkeypatch):
    """A missing remarks DB must degrade to not_available and reach FTS fallback.

    tool_env points the resolver at a nonexistent tmp DuckDB (read-only, so
    it cannot be created). hybrid_search must return not_available rather than
    raising, which makes the tool's FTS-fallback branch reachable.
    """
    import esdc.chat.tools as tools_mod
    from esdc.chat.tools import semantic_search

    assert not tool_env.exists()

    fallback_calls: list[tuple] = []

    def _spy_fts(query, limit=10, table_name=None, filters=None):
        fallback_calls.append((query, limit, table_name, filters))
        return {
            "status": "fallback_to_fts",
            "message": "keyword fallback",
            "count": 0,
            "results": [],
        }

    monkeypatch.setattr(tools_mod, "_search_remarks_via_fts", _spy_fts)

    result = json.loads(
        semantic_search.invoke({"query": "kendala teknis", "report_year": 2025})
    )

    assert fallback_calls == [
        ("kendala teknis", 10, "project_resources", {"report_year": 2025})
    ]
    assert result["remarks"]["status"] == "fallback_to_fts"
    assert not tool_env.exists()


def test_search_documents_fts_absent_vector_only_fallback(tool_env):
    """No FTS index must not fail search: vector results stand alone."""
    from esdc.chat.tools import search_documents

    store = CorpusStore(db_path=tool_env, embedder=FakeEmbedder(), read_only=False)
    store.ensure_tables()
    store.insert_document(DOC, [Chunk(0, "Surat", "persetujuan POD lapangan Duri")])
    store.refresh_mirror()
    # Deliberately skip rebuild_indexes(): no FTS index exists.
    store.close()

    result = json.loads(search_documents.invoke({"query": "persetujuan POD Duri"}))
    assert result["status"] == "success"
    assert result["results"][0]["doc_id"] == "abc123"


def test_classifier_sets_include_document_tools():
    """Document tools are limited to DOCUMENT routes in the compact matrix."""
    from esdc.chat.query_classifier import (
        QueryClassification,
        QueryType,
        get_tools_for_classification,
    )
    from esdc.chat.tools import aggregate_documents, read_document, search_documents

    conceptual = QueryClassification(
        query_type=QueryType.CONCEPTUAL,
        confidence=0.9,
        detected_entities={},
        suggested_table=None,
        suggested_columns=[],
        reason="test",
    )
    conceptual_tools = get_tools_for_classification(conceptual)
    assert "Semantic Search" in conceptual_tools
    assert "Document Search" not in conceptual_tools
    assert "Document Reader" not in conceptual_tools

    document = QueryClassification(
        query_type=QueryType.DOCUMENT,
        confidence=0.9,
        detected_entities={},
        suggested_table=None,
        suggested_columns=[],
        reason="test",
    )
    document_tools = get_tools_for_classification(document)
    assert {
        search_documents.name,
        read_document.name,
        aggregate_documents.name,
    } == set(document_tools)


def test_search_documents_description_carries_schema_context():
    """Assert the schema-derived field guide is appended to `.description`.

    search_documents is a langchain StructuredTool; the LLM-facing text is
    `.description` (baked from the function docstring at decoration time),
    not `.__doc__` (which on a StructuredTool instance is the wrapper
    class's own docstring, not the wrapped function's) — see
    esdc/chat/openterminal.py's `run_command.description = ...` for the
    established pattern of appending to `.description` post-decoration.
    """
    from esdc.chat.tools import search_documents

    desc = search_documents.description
    assert "sender" in desc
    assert "organization" in desc.lower()
    assert "doc_level" in desc


def test_search_documents_reuses_embedder(tool_env, monkeypatch):
    """EmbeddingManager should be reused across corpus tool calls."""
    import esdc.chat.tools as tools_mod

    resolved = []

    class _CountingEmbedder:
        model = "fake"

        def __init__(self):
            resolved.append(1)

        def generate_embedding(self, text):
            return [0.0] * 4

        def generate_embeddings_batch(self, texts):
            return [[0.0] * 4 for _ in texts]

    monkeypatch.setattr(
        embedders, "get_embedder", lambda backend=None: _CountingEmbedder()
    )
    monkeypatch.setattr(tools_mod, "_corpus_embedder", None)
    # invalidate the tool cache so both calls hit the store
    tools_mod.invalidate_tool_cache()

    tools_mod.search_documents.invoke({"query": "query one"})
    tools_mod.search_documents.invoke({"query": "query two"})

    assert len(resolved) <= 1


class TestSemanticSearchCorpusFanOut:
    """Tests for semantic_search's fan-out to the document corpus.

    See docs/plans/2026-07-13-improve-document-search-usage.md. It must
    always return a `{"remarks": ..., "documents": ...}` envelope, and a
    corpus failure must never break the remarks section.
    """

    def test_fanout_returns_both_sections_with_documents_hit(
        self, populated, monkeypatch
    ):
        """Corpus has a matching doc -> documents section carries the hit."""
        from unittest.mock import Mock, patch

        import esdc.chat.tools as tools_mod
        from esdc.chat.tools import semantic_search

        # Force a fresh embedder lookup so it picks up tool_env's FakeEmbedder
        # instead of a global singleton some other test may have cached
        # (e.g. test_search_documents_reuses_embedder's _CountingEmbedder).
        monkeypatch.setattr(tools_mod, "_corpus_embedder", None)

        with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
            mock_resolver = Mock()
            mock_resolver.hybrid_search.return_value = {
                "status": "success",
                "count": 1,
                "results": [{"project_id": "P1", "similarity": 0.9}],
            }
            mock_resolver.close = Mock()
            resolver_cls.return_value = mock_resolver

            result = json.loads(
                semantic_search.invoke({"query": "persetujuan POD Duri"})
            )

        assert result["remarks"]["status"] == "success"
        assert result["remarks"]["count"] == 1
        assert result["documents"]["status"] == "success"
        assert result["documents"]["results"][0]["doc_id"] == "abc123"

    def test_fanout_corpus_error_never_breaks_remarks(self, tool_env, monkeypatch):
        """A corpus exception must not affect the remarks section at all."""
        import importlib
        from unittest.mock import Mock, patch

        from esdc.chat.tools import semantic_search

        store_mod = importlib.import_module("esdc.corpus.store")
        monkeypatch.setattr(store_mod, "CorpusStore", ExplodingStore)

        with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
            mock_resolver = Mock()
            mock_resolver.hybrid_search.return_value = {
                "status": "success",
                "count": 2,
                "results": [
                    {"project_id": "P1", "similarity": 0.95},
                    {"project_id": "P2", "similarity": 0.89},
                ],
            }
            mock_resolver.close = Mock()
            resolver_cls.return_value = mock_resolver

            result = json.loads(semantic_search.invoke({"query": "kendala teknis"}))

        assert result["remarks"]["status"] == "success"
        assert result["remarks"]["count"] == 2
        assert result["documents"]["status"] == "error"
        assert "store exploded" in result["documents"]["message"]

    def test_fanout_empty_corpus_reports_not_available(self, tool_env):
        """No corpus ingested -> documents section is not_available, remarks intact."""
        from unittest.mock import Mock, patch

        from esdc.chat.tools import semantic_search

        with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
            mock_resolver = Mock()
            mock_resolver.hybrid_search.return_value = {
                "status": "no_results",
                "count": 0,
                "results": [],
            }
            mock_resolver.close = Mock()
            resolver_cls.return_value = mock_resolver

            result = json.loads(semantic_search.invoke({"query": "apa saja"}))

        assert result["remarks"]["status"] == "no_results"
        assert result["documents"]["status"] == "not_available"

    def test_fanout_filters_mapped_to_corpus_schema(self, tool_env, monkeypatch):
        """report_year -> year; field_name/wk_name pass through; others dropped."""
        from unittest.mock import Mock, patch

        import esdc.chat.tools as tools_mod
        from esdc.chat.tools import semantic_search

        captured_filters = {}

        class _SpyStore:
            def __init__(self, *args, **kwargs):
                pass

            def validate_readiness(self, operation="search"):
                pass

            def search(self, query, limit, filters):
                captured_filters.update(filters or {})
                return {"status": "no_results", "count": 0, "results": []}

            def close(self):
                pass

        monkeypatch.setattr("esdc.corpus.store.CorpusStore", _SpyStore)
        tools_mod.invalidate_tool_cache()

        with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
            mock_resolver = Mock()
            mock_resolver.hybrid_search.return_value = {
                "status": "success",
                "count": 0,
                "results": [],
            }
            mock_resolver.close = Mock()
            resolver_cls.return_value = mock_resolver

            semantic_search.invoke(
                {
                    "query": "kendala teknis",
                    "report_year": 2024,
                    "field_name": "%Duri%",
                    "wk_name": "%Rokan%",
                    "province": "%Riau%",
                }
            )

        assert captured_filters == {
            "year": 2024,
            "field_name": "%Duri%",
            "wk_name": "%Rokan%",
        }

    def test_fanout_caches_remarks_while_retrying_documents(self, tool_env):
        """Retry an unavailable source while reusing a definitive answer."""
        from unittest.mock import Mock, patch

        from esdc.chat.tools import semantic_search

        with (
            patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls,
            patch("esdc.corpus.store.CorpusStore", wraps=_ReadinessFailStore) as stores,
        ):
            mock_resolver = Mock()
            mock_resolver.hybrid_search.return_value = {
                "status": "success",
                "count": 0,
                "results": [],
            }
            mock_resolver.close = Mock()
            resolver_cls.return_value = mock_resolver

            first = json.loads(semantic_search.invoke({"query": "kendala unik"}))
            second = json.loads(semantic_search.invoke({"query": "kendala unik"}))

        assert first["documents"]["status"] == "not_available"
        assert second["documents"]["status"] == "not_available"
        assert mock_resolver.hybrid_search.call_count == 1
        assert stores.call_count == 2

    def test_fanout_cached_when_both_sections_definitive(self, populated, monkeypatch):
        """Both sections success/no_results -> second call is a cache hit."""
        from unittest.mock import Mock, patch

        import esdc.chat.tools as tools_mod
        from esdc.chat.tools import semantic_search

        monkeypatch.setattr(tools_mod, "_corpus_embedder", None)

        with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
            mock_resolver = Mock()
            mock_resolver.hybrid_search.return_value = {
                "status": "success",
                "count": 1,
                "results": [{"project_id": "P1", "similarity": 0.9}],
            }
            mock_resolver.close = Mock()
            resolver_cls.return_value = mock_resolver

            first = json.loads(
                semantic_search.invoke({"query": "persetujuan POD Duri"})
            )
            second = json.loads(
                semantic_search.invoke({"query": "persetujuan POD Duri"})
            )

        assert first["documents"]["status"] == "success"
        assert second == first
        # Cache hit: the second call never reached the remarks search.
        assert mock_resolver.hybrid_search.call_count == 1


def test_semantic_search_reuses_cached_resolver():
    """_get_semantic_resolver() builds one SemanticResolver per thread and reuses it.

    Focused unit test on the cache getter itself -- no real DuckDB/network
    path. Within a single thread (this test), the resolver is built once and
    the same instance is returned on repeated calls. This is what makes the
    semantic_meta pin memo (see
    tests/search/test_semantic_resolver_embedder.py) actually pay off in
    production: semantic_search used to build a fresh SemanticResolver()
    per call, so the per-instance memo never fired.
    """
    from unittest.mock import MagicMock, patch

    import esdc.chat.tools as tools_mod

    # conftest's reset_semantic_resolver_cache autouse fixture already clears
    # the current thread's TLS slot before this test runs.
    with patch("esdc.search.semantic_resolver.SemanticResolver") as resolver_cls:
        instance = MagicMock()
        resolver_cls.return_value = instance

        first = tools_mod._get_semantic_resolver()
        second = tools_mod._get_semantic_resolver()

    resolver_cls.assert_called_once()
    assert first is instance
    assert second is instance


def test_semantic_resolver_is_thread_local():
    """Two different threads must get DISTINCT SemanticResolver instances.

    Regression test for the concurrency race fixed alongside this test: a
    module-global cached resolver was shared across all ThreadPoolExecutor
    worker threads that LangChain uses to run the sync semantic_search tool,
    so concurrent chat requests could share one DuckDBPyConnection (not
    thread-safe) and race on resolver.close() nulling it mid-query. Caching
    per-thread (via threading.local()) fixes this: each thread must observe
    its own resolver instance.
    """
    import threading
    from unittest.mock import MagicMock, patch

    import esdc.chat.tools as tools_mod

    results: dict[int, object] = {}

    def _worker(idx: int) -> None:
        # Each thread starts with a clean TLS slot (only ever set by this
        # thread itself, since threading.local() is per-thread storage).
        resolver = tools_mod._get_semantic_resolver()
        results[idx] = resolver

    with patch(
        "esdc.search.semantic_resolver.SemanticResolver",
        side_effect=lambda *a, **k: MagicMock(),
    ):
        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

    assert len(results) == 2
    assert results[0] is not results[1]


def test_aggregate_documents_filters_by_sender(populated):
    """The 'but it is from X' follow-up: narrow a count by the sending party."""
    from esdc.chat.tools import aggregate_documents

    # DOC's sender is "SKK"; 'skk' proves the match is case-insensitive
    # substring, which is the only usable form against the real corpus
    # where senders read "PERTAMINA BADAN PEMBINAAN PENGUSAHAAN...".
    hit = json.loads(aggregate_documents.invoke({"mode": "count", "sender": "skk"}))
    miss = json.loads(
        aggregate_documents.invoke({"mode": "count", "sender": "zzz-no-such-party"})
    )

    assert hit["count"] >= 1
    assert miss["count"] == 0
    assert miss["status"] == "no_results"


def test_aggregate_documents_filters_by_pod_name(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(
        aggregate_documents.invoke({"mode": "count", "pod_name": "zzz-no-such-pod"})
    )

    assert result["count"] == 0


def test_aggregate_documents_defaults_to_hybrid_with_provenance(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(aggregate_documents.invoke({"query": "persetujuan"}))

    assert result["match"] == "hybrid"
    assert result["approximate"] is False
    assert set(result["provenance"]) == {
        "exact_total",
        "semantic_extra",
        "semantic_extra_is_a_ranking",
    }
    assert result["provenance"]["exact_total"] == result["count"]


def test_aggregate_documents_semantic_candidates_carry_scores(populated):
    from esdc.chat.tools import aggregate_documents

    result = json.loads(
        aggregate_documents.invoke({"query": "persetujuan", "semantic_candidates": 2})
    )

    for cand in result.get("semantic_candidates", []):
        assert 0.0 <= cand["similarity"] <= 1.0
        assert "matched_snippet" in cand


def test_aggregate_documents_rejects_similarity_threshold(populated):
    """The removed parameter must not silently succeed as a no-op.

    LangChain's generated arg schema ignores unknown fields by default,
    so deleting the parameter alone would have left a caller passing it
    a silently unchanged result — the exact false-precision failure the
    threshold was removed for. `extra="forbid"` on this tool's schema is
    what turns it into a loud ValidationError instead.
    """
    from pydantic import ValidationError

    from esdc.chat.tools import aggregate_documents

    with pytest.raises(ValidationError, match="similarity_threshold"):
        aggregate_documents.invoke(
            {"query": "persetujuan", "similarity_threshold": 0.5}
        )


@pytest.mark.asyncio
async def test_default_agent_binds_document_search_and_reader(monkeypatch, tmp_path):
    """The real default registry must bind the document tools for a document route."""
    from typing import cast

    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage

    import esdc.chat.agent as agent_module

    class RecordingLLM:
        """Final answer with no tool calls; records the tools bound for one turn."""

        def __init__(self):
            self.bound_tool_names: list[list[str]] = []
            self.seen: list[list] = []

        def bind_tools(self, tools):
            self.bound_tool_names.append([tool.name for tool in tools])
            return self

        async def ainvoke(self, messages, **kwargs):
            self.seen.append(list(messages))
            return AIMessage(content="jawaban final")

    monkeypatch.setenv("ESDC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setattr(agent_module, "get_openterminal_tools", lambda: None)

    llm = RecordingLLM()
    agent = agent_module.create_agent(
        cast(BaseChatModel, llm), tools=None, checkpointer=None, context_length=8000
    )

    await agent.ainvoke(
        {
            "messages": [
                HumanMessage(
                    content="Cari dokumen persetujuan POD lapangan sintetis"
                )
            ]
        },
        config={"recursion_limit": 10},
    )

    assert llm.seen, "the agent must invoke the model"
    assert llm.bound_tool_names
    bound = set(llm.bound_tool_names[-1])
    assert bound == {"document_search", "document_reader", "document_aggregator"}
