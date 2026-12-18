"""Real DuckDB regressions for substring SQL versus explicit BM25 search."""

import duckdb
import pytest

from esdc.chat.tools import (
    _execute_sql_sync,
    _rewrite_with_fts,
    _search_remarks_via_fts,
)
from esdc.configs import Config


@pytest.fixture
def indexed_db(tmp_path, monkeypatch):
    db = tmp_path / "indexed.duckdb"
    monkeypatch.setattr(Config, "get_db_file", lambda: db)
    monkeypatch.setattr(Config, "get_cache_dir", lambda: tmp_path / "cache")
    with duckdb.connect(str(db)) as conn:
        conn.execute("LOAD fts")
        conn.execute("""
            CREATE TABLE project_resources AS
            SELECT * FROM (VALUES
                (1, 'Duri',      'Rokan', 2025, 'Alpha', 'injection', 10),
                (2, 'DuriUtara', 'Rokan', 2025, 'Beta',  'injection', 20),
                (3, 'Other',     'Riau',  2024, 'Gamma', 'injection', 40)
            ) t(uuid, field_name, wk_name, report_year, project_name,
                project_remarks, res_oc)
        """)
        conn.execute("CREATE VIEW field_resources AS SELECT * FROM project_resources")
        conn.execute(
            "PRAGMA create_fts_index('project_resources', 'uuid', 'field_name', "
            "'project_remarks', lower=1, strip_accents=1, overwrite=1)"
        )
        # The index works, yet a token prefilter loses one valid substring hit.
        assert conn.execute(
            "SELECT count(*) FROM project_resources WHERE "
            "fts_main_project_resources.match_bm25(uuid, 'Duri') IS NOT NULL"
        ).fetchone() == (1,)
    return str(db)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        (
            "SELECT field_name FROM project_resources WHERE field_name ILIKE '%Duri%' "
            "ORDER BY field_name",
            ["Duri", "DuriUtara"],
        ),
        (
            "SELECT count(*), sum(res_oc) FROM project_resources WHERE field_name "
            "ILIKE '%duri%'",
            ["2 | 30"],
        ),
        (
            "SELECT wk_name, sum(res_oc) FROM field_resources WHERE field_name "
            "ILIKE '%Duri%' AND report_year = 2025 GROUP BY wk_name",
            ["Rokan | 30"],
        ),
        (
            "SELECT uuid FROM project_resources WHERE field_name ILIKE '%uri%' "
            "OR wk_name ILIKE '%Riau%' ORDER BY uuid",
            ["1", "2", "3"],
        ),
        (
            "SELECT pr.uuid FROM project_resources pr JOIN field_resources fr "
            "ON pr.uuid=fr.uuid WHERE fr.field_name ILIKE '%Duri%' ORDER BY pr.uuid "
            "LIMIT 1 OFFSET 1",
            ["2"],
        ),
        (
            "SELECT field_name FROM project_resources WHERE "
            "fts_main_project_resources.match_bm25(uuid, 'Duri') IS NOT NULL",
            ["Duri"],
        ),
    ],
)
def test_exact_results_even_with_populated_index(indexed_db, query, expected):
    assert _rewrite_with_fts(query) == query
    lines = _execute_sql_sync(query, indexed_db).splitlines()
    assert lines[2:-2] == expected
    assert lines[-1] == f"({len(expected)} rows returned)"


def test_empty_query_uses_original_predicate(indexed_db):
    assert (
        _execute_sql_sync(
            "SELECT * FROM project_resources WHERE field_name ILIKE '%missing%'",
            indexed_db,
        )
        == "Query executed successfully. No results returned."
    )


def test_explicit_token_fallback_respects_scope(indexed_db):
    result = _search_remarks_via_fts(
        "injection", filters={"report_year": 2025, "field_name": "Utara"}
    )
    assert result["status"] == "fallback_to_fts"
    assert result["count"] == 1
    assert result["results"][0]["field_name"] == "DuriUtara"
    assert (
        _search_remarks_via_fts("injection", filters={"report_year": 2020})["status"]
        == "no_results"
    )


def test_fallback_includes_labelled_groovy_narrative(indexed_db):
    with duckdb.connect(indexed_db) as conn:
        conn.execute("ALTER TABLE project_resources ADD COLUMN groovy_report VARCHAR")
        conn.execute(
            "UPDATE project_resources SET groovy_report = 'compressor outage' "
            "WHERE uuid = 2"
        )
        conn.execute("LOAD fts")
        conn.execute(
            "PRAGMA create_fts_index('project_resources', 'uuid', 'project_remarks', "
            "'groovy_report', overwrite=1)"
        )
    result = _search_remarks_via_fts("compressor", filters={"report_year": 2025})
    assert result["status"] == "fallback_to_fts"
    assert result["count"] == 1
    assert result["results"][0]["source_text"] == (
        "Project remarks:\ninjection\n\nGROOVY report:\ncompressor outage"
    )
