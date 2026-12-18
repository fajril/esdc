"""Semantic search with a configured embedding service and a temporary index."""

import os
from contextlib import closing

import pytest


@pytest.mark.integration
@pytest.mark.skipif(
    os.environ.get("ESDC_RUN_INTEGRATION") != "1",
    reason="set ESDC_RUN_INTEGRATION=1 to use the configured Embeddings task",
)
def test_end_to_end_semantic_search(tmp_path):
    """Publish synthetic narratives, reopen read-only and verify both matches."""
    import duckdb

    from esdc.db_security import _load_sql_script
    from esdc.search.semantic_resolver import SemanticResolver

    db_path = tmp_path / "semantic.duckdb"
    with duckdb.connect(str(db_path)) as conn:
        conn.execute(_load_sql_script("create_table_project_resources.sql"))
        conn.execute("""
            INSERT INTO project_resources
                (project_id, report_year, field_name, project_remarks, groovy_report)
            VALUES
                ('P1', 2025, 'Alpha', 'Simulasi reservoir minyak kompleks.', NULL),
                ('P2', 2025, 'Beta', NULL, 'Penggantian pipa gas karena korosi.')
        """)

    with closing(SemanticResolver(db_path, read_only=False)) as writer:
        assert writer.build_embeddings_table()
        result = writer.generate_and_store_embeddings(batch_size=2)
        assert result["status"] == "success", result
        assert result["count"] == 2

    with closing(SemanticResolver(db_path)) as reader:
        for query, project, field in (
            ("proyek dengan reservoir kompleks", "P1", "Alpha"),
            ("korosi pada pipa gas", "P2", "Beta"),
        ):
            result = reader.search_by_text(query, limit=1)
            assert result["status"] == "success", result
            (hit,) = result["results"]
            assert (hit["project_id"], hit["report_year"]) == (project, 2025)
            assert hit["field_name"] == field
            assert -1 <= hit["similarity"] <= 1


@pytest.mark.integration
def test_semantic_search_fallback_no_ollama():
    """Test graceful fallback when Ollama is not available."""
    from esdc.search.embedding_manager import EmbeddingManager

    # Try to connect to non-existent Ollama
    manager = EmbeddingManager(model="nonexistent-model")

    # Health check should fail gracefully
    assert not manager.health_check()


@pytest.mark.integration
def test_semantic_search_no_embeddings(isolated_config):
    """Test behavior when no embeddings exist.

    Uses the isolated_config fixture so this doesn't depend on (or
    get contaminated by) whatever the developer's real ~/.esdc DB
    happens to contain -- the point is to exercise a store with zero
    embeddings, not "whatever store is on disk".
    """
    from esdc.configs import Config
    from esdc.search.semantic_resolver import SemanticResolver

    Config.get_db_dir().mkdir(parents=True, exist_ok=True)
    resolver = SemanticResolver()

    # This should return not_available, not error -- and it must not
    # require Ollama, since search_by_text should short-circuit before
    # ever generating a query embedding.
    result = resolver.search_by_text("test query")

    assert result["status"] == "not_available"
    assert "message" in result
