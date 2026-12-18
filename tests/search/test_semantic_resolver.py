"""Tests for SemanticResolver."""

from unittest.mock import MagicMock

import duckdb
import pytest

from esdc import data_cache, embedders
from esdc.search.semantic_resolver import SemanticResolver


def test_semantic_resolver_initialization():
    """Test SemanticResolver can be initialized."""
    resolver = SemanticResolver(embedder=MagicMock())
    assert resolver is not None


def test_search_by_text():
    """Test semantic search by text query."""
    mock_emb = MagicMock()
    mock_emb.generate_embedding.return_value = [0.1] * 1024

    resolver = SemanticResolver(embedder=mock_emb)

    # Mock database connection - need to handle multiple execute calls
    resolver._get_connection = MagicMock()
    mock_conn = MagicMock()

    # One availability check and the actual search.
    mock_cursor1 = MagicMock()
    mock_cursor1.fetchone.return_value = [1]

    mock_cursor2 = MagicMock()
    # Result needs 19 columns matching semantic_resolver.py implementation:
    # project_id, report_year, field_name, project_name, pod_name, wk_name,
    # province, basin128, project_class, project_stage, project_level,
    # operator_name, operator_group, wk_subgroup, wk_regionisasi_ngi,
    # wk_area_perwakilan_skkmigas, project_remarks, groovy_report, similarity
    mock_cursor2.fetchall.return_value = [
        (
            "uuid-1",  # project_id
            2024,  # report_year
            "Field name",  # field_name
            "Project name",  # project_name
            "POD name",  # pod_name
            "WK name",  # wk_name
            "Province",  # province
            "Basin128",  # basin128
            "Class",  # project_class
            "Stage",  # project_stage
            "Level",  # project_level
            "Operator",  # operator_name
            "Group",  # operator_group
            "Subgroup",  # wk_subgroup
            "Region",  # wk_regionisasi_ngi
            "Area",  # wk_area_perwakilan_skkmigas
            "Project remarks text",  # project_remarks
            "GROOVY narrative",  # groovy_report
            0.95,  # similarity
        ),
    ]

    mock_conn.execute.side_effect = [mock_cursor1, mock_cursor2]
    resolver._get_connection.return_value = mock_conn
    resolver._ensure_semantic_meta = MagicMock(return_value=None)

    result = resolver.search_by_text("proyek masalah teknis", limit=5)

    assert result["status"] == "success"
    assert len(result["results"]) == 1
    assert result["results"][0]["project_id"] == "uuid-1"
    assert mock_conn.execute.call_count == 2
    sql, params = mock_conn.execute.call_args.args
    assert "array_cosine_similarity(embedding, ?::FLOAT[1024])" in sql
    assert params == [mock_emb.generate_embedding.return_value, 5]


def test_search_by_embedding():
    """Test semantic search by pre-computed embedding."""
    resolver = SemanticResolver(embedder=MagicMock())
    resolver._get_connection = MagicMock()
    mock_conn = MagicMock()

    # Mock availability check first (one document available)
    mock_cursor1 = MagicMock()
    mock_cursor1.fetchone.return_value = [1]

    # Mock search results (empty)
    mock_cursor2 = MagicMock()
    mock_cursor2.fetchall.return_value = []

    mock_conn.execute.side_effect = [mock_cursor1, mock_cursor2]
    resolver._get_connection.return_value = mock_conn

    query_embedding = [0.1] * 4096
    result = resolver.search_by_embedding(query_embedding, limit=10)

    assert result["status"] == "no_results"


def test_build_embeddings_table(tmp_path, monkeypatch):
    """Test building embeddings table."""
    mock_emb = MagicMock()
    mock_emb.generate_embedding.return_value = [0.0] * 1024

    db = tmp_path / "remarks.duckdb"
    bump = MagicMock()
    monkeypatch.setattr(data_cache, "bump_data_revision", bump)
    resolver = SemanticResolver(db_path=db, embedder=mock_emb, read_only=False)
    resolver._get_connection = MagicMock()
    mock_conn = MagicMock()
    resolver._get_connection.return_value = mock_conn

    result = resolver.build_embeddings_table()

    assert result is True
    bump.assert_called_once_with(db)


def test_generate_embeddings_includes_labeled_groovy_report(tmp_path):
    """GROOVY narrative must be embedded with project remarks when present."""
    mock_emb = MagicMock()
    mock_emb.model = "test-embedder"
    mock_emb.generate_embedding.return_value = [0.1, 0.2]
    mock_emb.generate_embeddings_batch.return_value = [[0.1, 0.2]]

    conn = duckdb.connect(":memory:")
    conn.execute("""
        CREATE TABLE project_resources (
            project_id VARCHAR, report_year INTEGER, field_name VARCHAR,
            project_name VARCHAR, pod_name VARCHAR, wk_name VARCHAR,
            province VARCHAR, basin128 VARCHAR, project_class VARCHAR,
            project_stage VARCHAR, project_level VARCHAR, operator_name VARCHAR,
            operator_group VARCHAR, wk_subgroup VARCHAR,
            wk_regionisasi_ngi VARCHAR, wk_area_perwakilan_skkmigas VARCHAR,
            project_remarks VARCHAR, groovy_report VARCHAR
        )
    """)
    conn.execute(
        "INSERT INTO project_resources VALUES "
        "('P-1', 2025, 'Field', 'Project', NULL, NULL, NULL, NULL, NULL, NULL, "
        "NULL, NULL, NULL, NULL, NULL, NULL, 'Operational constraint', "
        "'Current situation:\nGROOVY long-term strategy')"
    )

    resolver = SemanticResolver(tmp_path / "groovy.duckdb", mock_emb, read_only=False)
    resolver._get_connection = MagicMock(return_value=conn)

    assert resolver.build_embeddings_table()
    result = resolver.generate_and_store_embeddings()

    assert result == {"status": "success", "count": 1, "table": "project_resources"}
    mock_emb.generate_embeddings_batch.assert_called_once_with(
        [
            "Project remarks:\nOperational constraint\n\n"
            "GROOVY report:\nCurrent situation:\nGROOVY long-term strategy"
        ]
    )
    stored = conn.execute(
        "SELECT project_remarks, groovy_report FROM project_embeddings"
    ).fetchone()
    assert stored == (
        "Operational constraint",
        "Current situation:\nGROOVY long-term strategy",
    )
    conn.close()


def test_search_not_available():
    """Test search when embeddings not available."""
    mock_emb = MagicMock()
    mock_emb.generate_embedding.return_value = [0.1] * 4096

    resolver = SemanticResolver(embedder=mock_emb)
    resolver._get_connection = MagicMock()
    mock_conn = MagicMock()
    # No rows in the table
    mock_conn.execute.return_value.fetchall.return_value = []
    mock_conn.execute.return_value.fetchone.return_value = None
    resolver._get_connection.return_value = mock_conn

    result = resolver.search_by_text("test query")

    assert result["status"] == "not_available"


def test_search_by_text_no_embeddings_skips_query_embedding():
    """search_by_text must return not_available without calling the embedder.

    When the store has no embeddings, no embedder call should be needed.
    """

    def _boom(text):
        raise AssertionError("embedder must not be called")

    mock_emb = MagicMock()
    mock_emb.generate_embedding.side_effect = _boom

    resolver = SemanticResolver(embedder=mock_emb)
    resolver._get_connection = MagicMock()
    mock_conn = MagicMock()
    mock_conn.execute.return_value.fetchone.return_value = None
    resolver._get_connection.return_value = mock_conn

    result = resolver.search_by_text("test query")

    assert result["status"] == "not_available"


@pytest.fixture
def ranked_resolver(tmp_path, monkeypatch):
    monkeypatch.setattr(
        embedders, "config_signature", lambda: ("ollama", "http://example", "test", "")
    )
    emb = MagicMock(model="test")
    emb.generate_embedding.return_value = [2.0, 0.0]
    resolver = SemanticResolver(tmp_path / "remarks.duckdb", emb, read_only=False)
    try:
        assert resolver.build_embeddings_table()
        conn = resolver._get_connection()
        conn.executemany(
            "INSERT INTO project_embeddings "
            "(project_id, report_year, table_name, field_name, project_remarks, embedding) "
            "VALUES (?, ?, ?, ?, 'remarks', ?)",
            [
                ("A", 2024, "project_resources", "Duri", [3, 4]),
                ("B", 2024, "project_resources", "DuriUtara", [0, 3]),
                ("C", 2024, "project_resources", "Duri", [-2, 0]),
                ("D", 2023, "project_resources", "Duri", [1, 0]),
                ("E", 2024, "another_table", "Duri", [1, 0]),
            ],
        )
        yield resolver
    finally:
        resolver.close()


def test_exact_cosine_top_k_with_hnsw_index(ranked_resolver):
    resolver = ranked_resolver
    resolver._create_hnsw_index()
    conn = resolver._get_connection()
    spy = MagicMock(wraps=conn)
    resolver._conn = spy
    out = resolver.search_by_embedding(
        [2.0, 0.0], limit=3, filters={"report_year": 2024, "field_name": "durI"}
    )
    assert out["status"] == "success"
    assert [(r["project_id"], r["similarity"]) for r in out["results"]] == [
        ("A", 0.6),
        ("B", 0.0),
        ("C", -1.0),
    ]
    sql, params = spy.execute.call_args.args
    assert params == [[2.0, 0.0], 2024, "%durI%", 3]
    plan = conn.execute("EXPLAIN " + sql, params).fetchone()[1]
    assert "HNSW_INDEX_SCAN" not in plan
    assert resolver.search_by_embedding([1, 0], limit=0)["status"] == "no_results"
    first = resolver.search_by_embedding([1, 0], limit=1)
    assert first["results"][0]["project_id"] == "D"
    assert resolver.search_by_embedding([1], limit=1)["status"] == "error"


def test_undefined_cosine_cannot_outrank_valid_hits(ranked_resolver):
    conn = ranked_resolver._get_connection()
    conn.execute(
        "UPDATE project_embeddings SET embedding = "
        "CASE WHEN project_id = 'A' THEN NULL ELSE [0, 0] END "
        "WHERE project_id IN ('A', 'B')"
    )
    out = ranked_resolver.search_by_embedding([1, 0])
    assert [r["project_id"] for r in out["results"]] == ["D", "C"]
    for invalid in ([], [0, 0], [float("nan"), 0], [0, float("inf")]):
        assert ranked_resolver.search_by_embedding(invalid)["status"] == "error"


def test_bad_query_vector_is_not_a_cacheable_hybrid_miss(ranked_resolver):
    # First vector is the matching pin, second has the wrong dimension.
    ranked_resolver._embedder.generate_embedding.side_effect = [[2, 0], [1]]
    assert ranked_resolver.hybrid_search("topic")["status"] == "error"


def test_keyword_hits_after_vector_failure_are_marked_as_fallback(
    ranked_resolver, monkeypatch
):
    ranked_resolver._embedder.generate_embedding.side_effect = [[2, 0], [1]]
    monkeypatch.setattr(
        ranked_resolver,
        "_keyword_search",
        MagicMock(return_value=[{"project_id": "B", "report_year": 2024}]),
    )
    out = ranked_resolver.hybrid_search("topic")
    assert out["status"] == "fallback_to_fts"
    assert [r["project_id"] for r in out["results"]] == ["B"]


def test_hybrid_checks_availability_once_and_keeps_rrf(ranked_resolver, monkeypatch):
    resolver = ranked_resolver
    spy = MagicMock(wraps=resolver._get_connection())
    resolver._conn = spy
    keyword = MagicMock(return_value=[{"project_id": "B", "report_year": 2024}])
    monkeypatch.setattr(resolver, "_keyword_search", keyword)
    out = resolver.hybrid_search("raw", limit=2, filters={"report_year": 2024})
    assert [r["project_id"] for r in out["results"]] == ["B", "A"]
    assert out["results"][0]["semantic_similarity"] == 0
    assert out["results"][0]["similarity"] == round(0.7 / 62 + 0.3 / 61, 4)
    resolver._embedder.generate_embedding.assert_called_with("raw")
    keyword.assert_called_once_with("raw", 4, {"report_year": 2024})
    statements = [" ".join(call.args[0].split()) for call in spy.execute.call_args_list]
    assert statements.count("SELECT 1 FROM project_embeddings LIMIT 1") == 1
    assert "SELECT 1" not in statements


def test_hybrid_keyword_hits_cannot_bypass_project_filters(ranked_resolver):
    conn = ranked_resolver._get_connection()
    conn.execute(
        "UPDATE project_embeddings SET pod_name = 'POD South', project_stage = 'Study' "
        "WHERE project_id = 'A'"
    )
    conn.execute(
        "CREATE TABLE project_resources AS "
        "SELECT project_id AS uuid, project_id, report_year FROM project_embeddings"
    )
    # Make every row a keyword candidate, including rows outside the filters.
    conn.execute("CREATE SCHEMA fts_main_project_resources")
    conn.execute("CREATE MACRO fts_main_project_resources.match_bm25(id, q) AS 1.0")
    filters = {"pod_name": "south", "project_stage": "study"}
    result = ranked_resolver.hybrid_search("topic", filters=filters)
    assert [r["project_id"] for r in result["results"]] == ["A"]
    assert result["results"][0]["similarity"] == round(1 / 61, 4)


def test_keyword_ranking_uses_indexed_uuid_once_per_project_year(ranked_resolver):
    conn = ranked_resolver._get_connection()
    conn.execute("LOAD fts")
    conn.execute("""
        CREATE TABLE project_resources AS
        SELECT * FROM (VALUES
            (101, 'A', 2024, 'injection reservoir water formation'),
            (102, 'B', 2024, 'injection'),
            (103, 'B', 2024, 'injection reservoir'),
            (104, 'C', 2024, 'production'),
            (105, 'D', 2023, 'injection')
        ) t(uuid, project_id, report_year, project_remarks)
    """)
    conn.execute(
        "PRAGMA create_fts_index('project_resources', 'uuid', 'project_remarks')"
    )
    hits = ranked_resolver._keyword_search("injection", filters={"report_year": 2024})
    assert [r["project_id"] for r in hits] == ["B", "A"]
    assert hits[0]["bm25_score"] > hits[1]["bm25_score"] > 0


def test_generation_rolls_back_failed_batches_and_invalidates_on_commit(
    ranked_resolver, monkeypatch
):
    resolver = ranked_resolver
    conn = resolver._get_connection()
    conn.execute("CREATE TABLE project_resources AS SELECT * FROM project_embeddings")
    conn.execute("DELETE FROM project_embeddings")
    bump = MagicMock()
    monkeypatch.setattr(data_cache, "bump_data_revision", bump)
    resolver._embedder.generate_embeddings_batch.side_effect = [
        [[1.0, 0.0]],
        RuntimeError("failed second batch"),
    ]
    assert resolver.generate_and_store_embeddings(batch_size=1)["status"] == "error"
    assert conn.execute("SELECT COUNT(*) FROM project_embeddings").fetchone() == (0,)
    bump.assert_not_called()
    resolver._embedder.generate_embeddings_batch.side_effect = lambda texts: (
        [[1, 0]] * len(texts)
    )
    assert resolver.generate_and_store_embeddings()["status"] == "success"
    bump.assert_called_once_with(resolver._db_path)


def test_data_revision_change_rechecks_semantic_pin(ranked_resolver):
    resolver = ranked_resolver
    assert resolver._ensure_semantic_meta() is None
    resolver._embedder.generate_embedding.reset_mock()
    assert resolver._ensure_semantic_meta() is None
    resolver._embedder.generate_embedding.assert_not_called()
    data_cache.bump_data_revision(resolver._db_path)
    assert resolver._ensure_semantic_meta() is None
    resolver._embedder.generate_embedding.assert_called_once()


def test_pin_check_on_live_reader_cannot_certify_a_new_revision(ranked_resolver):
    db = ranked_resolver._db_path
    ranked_resolver.close()
    embedder = MagicMock()
    embedder.generate_embedding.return_value = [2.0, 0.0]
    reader = SemanticResolver(db, embedder)
    try:
        assert reader._embeddings_available() is None
        data_cache.bump_data_revision(db)
        assert reader._ensure_semantic_meta() is None
        reader.close()
        assert reader._ensure_semantic_meta() is None
        assert embedder.generate_embedding.call_count == 2
    finally:
        reader.close()


def test_readonly_flag_is_recorded():
    resolver = SemanticResolver(embedder=MagicMock(), read_only=True)
    assert resolver._read_only is True
    assert SemanticResolver(embedder=MagicMock())._read_only is True


def test_hybrid_search_missing_db_degrades_not_raises(tmp_path):
    """A missing DB file must degrade hybrid_search to not_available.

    A read-only resolver cannot create the file; the serving tool keys its
    FTS fallback off ``not_available``, so a raised IOException (mapped to a
    status="error" envelope) would silently skip the fallback.
    """
    mock_emb = MagicMock()
    resolver = SemanticResolver(
        db_path=tmp_path / "sub" / "missing.duckdb",
        embedder=mock_emb,
        read_only=True,
    )

    result = resolver.hybrid_search("kendala teknis")

    assert result["status"] == "not_available"
    assert result["results"] == []
    mock_emb.generate_embedding.assert_not_called()
    resolver.close()


def test_search_by_embedding_missing_db_degrades_not_raises(tmp_path):
    """search_by_embedding must check availability before connecting."""
    resolver = SemanticResolver(
        db_path=tmp_path / "sub" / "missing.duckdb",
        embedder=MagicMock(),
        read_only=True,
    )

    result = resolver.search_by_embedding([0.1] * 8, limit=5)

    assert result["status"] == "not_available"
    assert result["results"] == []
    resolver.close()


def test_readonly_validation_does_not_create_semantic_meta(tmp_path):
    """A read-only resolver must never seed semantic_meta on the read path."""
    db_path = tmp_path / "empty.duckdb"
    duckdb.connect(str(db_path)).close()

    mock_emb = MagicMock()
    resolver = SemanticResolver(db_path=db_path, embedder=mock_emb, read_only=True)
    out = resolver._ensure_semantic_meta()
    assert out is not None
    assert out["status"] == "not_available"
    # The read path neither created nor wrote semantic_meta.
    columns = (
        resolver._get_connection()
        .execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = 'semantic_meta'"
        )
        .fetchall()
    )
    assert columns == []
    mock_emb.generate_embedding.assert_not_called()
    resolver.close()


def test_readonly_mutator_guard_precedes_embedder(tmp_path):
    """build_embeddings_table rejects a reader before touching the embedder."""
    mock_emb = MagicMock()
    resolver = SemanticResolver(
        db_path=tmp_path / "ro.duckdb", embedder=mock_emb, read_only=True
    )
    with pytest.raises(PermissionError, match="read_only=False"):
        resolver.build_embeddings_table()
    mock_emb.generate_embedding.assert_not_called()
    assert resolver._conn is None
    resolver.close()
