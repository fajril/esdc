"""Static catalog, direct permissions and independent SQL history checks."""

import sys

import duckdb
import pytest

from esdc import loaders
from esdc.chat.domain_knowledge import catalog
from esdc.chat.domain_knowledge.ksmi_loader import _load_schema
from esdc.chat.evidence import EvidenceText
from esdc.configs import Config


@pytest.fixture(autouse=True)
def compiled(monkeypatch):
    monkeypatch.setattr(Config, "get_iris_config", lambda: {"compiled_domain": True})


def test_graph_free_lookup(monkeypatch):
    from esdc.chat.domain_knowledge.ksmi_graph_builder import KSMIGraphBuilder

    monkeypatch.setitem(sys.modules, "ladybug", None)
    catalog.get_catalog.cache_clear()
    assert catalog.lookup_domain("E3").startswith("ksmi:E3")
    with pytest.raises(ImportError):
        KSMIGraphBuilder().build_from_yaml()


def test_all_pairs_and_nulls():
    matrix = _load_schema()["LevelTransitionRules"]["reachability_matrix"]
    levels = set(matrix) - {"description"}
    assert len(levels) == 18
    assert sum(len(catalog.reachable_targets(code)) for code in levels) == 81
    for code in levels:
        assert catalog.reachable_targets(code.lower()) == matrix[code]["reachable"]
        for dest in levels:
            outside = dest not in matrix[code]["reachable"]
            assert catalog.check_direct_transition(code, dest, {}) == (
                "denied" if outside else "unknown"
            )
    assert {
        code
        for code in levels
        if "is_pod_approved:** null" in catalog.lookup_domain(code)
    } == {"E0", "E4", "E6", "E7", "E8"}


def test_direct_evidence():
    check = catalog.check_direct_transition
    assert check("X1", "X0", {"is_pod_approved": True}) == "unknown"
    assert check("X1", "X0", {"is_pse_approved": True}) == "allowed"
    assert check("X4", "E2", {"is_pod_approved": False}) == "denied"
    assert check("X4", "E2", {"is_pod_approved": True}) == "allowed"
    assert check("X5", "E2", {"is_pod_approved": True}) == "unknown"
    assert check("E7", "E4", {"is_pod_approved": True}) == "unknown"
    assert (
        check("E7", "E4", {"is_pod_approved": True, "is_new_license": True})
        == "allowed"
    )
    assert check("E3", "E4", {"is_pod_approved": True}) == "denied"
    assert "E3 → E4: denied" in catalog.lookup_domain("E3 ke E4")
    assert "X6 → E0" in catalog.lookup_domain("ksmi:reachability_matrix")


def test_history():
    rows = [
        {
            "project_id": "p",
            "project_level": "E3",
            "report_year": y,
            "groovy_isactive": False,
            "cprd_sls_oil": 0,
        }
        for y in range(2020, 2024)
    ]
    assert not catalog.validate_history(rows[:2])
    assert [v.rule_id for v in catalog.validate_history(rows)] == ["RE5008"]
    rows[-1]["groovy_isactive"] = True
    assert not catalog.validate_history(rows)
    rows[-1]["project_level"] = "E4"
    assert [v.rule_id for v in catalog.validate_history(rows)] == ["RE5010"]
    with pytest.raises(ValueError, match="KSMI-R01"):
        catalog.validate_history([*rows, dict(rows[-1], project_level="E0")])
    diffs = catalog.re5_differences()
    assert len(diffs) == 21
    assert sum(bool(d.allowed) for d in diffs) == 13
    assert sum(len(d.re5_only) for d in diffs) == 6
    assert sum(len(d.matrix_only) for d in diffs) == 19
    by_id = {row.rule_id: row for row in diffs}
    assert by_id["RE5010"].comparison == "RE5 broader"
    assert by_id["RE5008"].comparison == "conditional"
    assert by_id["RE5008"].max_wap == 3
    assert by_id["RE5008"].groovy_max_wap is None
    assert by_id["RE5008"].groovy is False
    assert by_id["RE5017"].document_rules == ("TR-01", "TR-02")
    assert by_id["RE5017"].comparison == "different"
    assert by_id["RE5023"].comparison == "matrix broader"
    assert by_id["RE5012"].comparison == "same targets"


def test_all_234_history_targets_match_sql():
    rows = []
    expected = set()
    for rule in catalog.re5_differences():
        if not rule.allowed:
            continue
        for target in catalog.transitions().levels:
            project = rule.origin + target
            rows.append(
                {
                    "project_id": project,
                    "project_level_previous": rule.origin,
                    "project_level": target,
                    "report_year": 2025,
                }
            )
            if target not in rule.allowed:
                expected.add((project, rule.rule_id))
    assert len(rows) == 234
    assert {
        (v.identifiers["project_id"], v.rule_id) for v in catalog.validate_history(rows)
    } == expected


def test_catalog(monkeypatch):
    lookup = catalog.lookup_domain
    e3 = lookup("E3")
    assert isinstance(e3, EvidenceText) and e3.sources
    assert e3.startswith("ksmi:E3")
    assert e3.sources[0].get("yaml_path") == "ProjectLevel.E3_JustifiedForDevelopment"
    assert "RE5010" in {ref.get("rule_id") for ref in e3.sources}
    assert "RE5010" in e3 and "WAP-C04" in e3 and "working" in e3
    assert lookup("ksmi:FEED") == e3
    assert lookup("Justified for Development") == e3
    assert "ksmi:e3" in lookup("ksmi:ProjectClassification.Reserves")
    for query, expected in [
        ("glossary:TBS", "Trustee Borrowing"),
        ("pod:m_pod", "v2/"),
        ("documents:jenis dokumen", "doc_type"),
        ("graph:Field", "graph:nodes.project"),
        ("entity:profil_produksi", "field_timeseries"),
        ("guideline:pod", "extraction only"),
        ("ksmi:eur_reserves", "Ultimate Reserves"),
        ("ksmi:2P", "P50"),
        ("ksmi:TR-02", "is_pse_approved"),
        ("RE5010", "Hanya RE5: E3"),
    ]:
        assert expected in lookup(query)
    monkeypatch.setattr(Config, "get_iris_config", lambda: {"compiled_domain": False})
    assert "Justified for Development" in lookup("E3")


def test_loaded_schema_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "test.duckdb"
    monkeypatch.setattr(Config, "get_db_file", lambda: path)
    monkeypatch.setattr(loaders, "get_duckdb_connection", duckdb.connect)
    monkeypatch.setattr(loaders, "build_loaded_schema_graph", lambda *_: pytest.fail())
    with duckdb.connect(str(path)) as conn:
        loaders._create_metadata_table(conn)
        for name in ("t1", "t2"):
            conn.execute(
                "INSERT INTO _loaded_table_schemas VALUES (?, 'desc', 'sheet', ?, now())",
                [
                    name,
                    "columns: [{name: rate, aliases: [flow], type: double, empty_meaning: missing}]",
                ],
            )
    assert "Loaded table: t1" in catalog.lookup_domain("spreadsheet:t1")
    assert "t1.rate, t2.rate" in (loaders.lookup_loaded_schema("flow") or "")
    assert "Empty: missing" in (loaders.lookup_loaded_schema("T1.Flow") or "")
    with duckdb.connect(str(path)) as conn:
        conn.execute("DELETE FROM _loaded_table_schemas WHERE table_name='t1'")
    assert "Loaded column: t2.rate" in (loaders.lookup_loaded_schema("rate") or "")
    assert loaders.lookup_loaded_schema("t1") is None


def test_strategy_scope_and_middle_value():
    from esdc.summarizer import _strategic_analysis_data, strategic_analysis_data

    assert strategic_analysis_data is _strategic_analysis_data
    with duckdb.connect(":memory:") as conn:
        conn.execute("""
            CREATE TABLE project_resources AS
            SELECT 2025 report_year, 2026 onstream_year, project_id,
                project_id AS project_name, wk_name, '' operator_name, '' field_name,
                'X2. Development Undetermined' project_level, uncert_level,
                1 rec_oc, 1 rec_an, rec_mboe, '' project_remarks
            FROM (VALUES
                ('A', 'WK1', '2. Middle Value', 60),
                ('B', 'WK1', '2. Middle Value', 25),
                ('C', 'WK1', '2. Middle Value', 15),
                ('D', 'WK1', '3. High Value', 1000),
                ('E', 'WK2', '2. Middle Value', 900)
            ) s(project_id, wk_name, uncert_level, rec_mboe)
        """)
        conn.execute("""CREATE TABLE project_timeseries(
            project_id TEXT, report_year INTEGER, year INTEGER,
            tpf_oc DOUBLE, tpf_an DOUBLE)""")
        area = strategic_analysis_data(conn, 2025, "WK1")["exploration_highlights"]
        national = strategic_analysis_data(conn, 2025)["exploration_highlights"]
    assert area["total_rec_mboe"] == 100
    assert [p["contribution_pct"] for p in area["priority_projects"]] == [60, 25]
    assert national["total_rec_mboe"] == 1000
    assert national["priority_projects"][0]["contribution_pct"] == 90
