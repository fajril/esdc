"""Red contracts for route-aware capability and skill selection."""

import pytest

from esdc.chat.query_classifier import RoutePlan, route_query
from esdc.chat.skills import discover_skills, select_skills_for_route
from esdc.chat.tool_registry import canonical_tool_name
from esdc.configs import Config


@pytest.mark.parametrize(
    ("query", "required", "excluded", "skills", "knowledge"),
    [
        (
            "Bolehkah E3 ke E4?",
            {"Knowledge Traversal"},
            {"Semantic Search", "Document Search"},
            {"ksmi_reasoning"},
            {("transition", "E3")},
        ),
        (
            "Bagaimana transisi E3 ke E4 pada proyek WK Rokan tahun 2025?",
            {"Knowledge Traversal", "SQL Executor"},
            {"Semantic Search", "Document Search"},
            {"ksmi_reasoning"},
            {("transition", "E3")},
        ),
        (
            "Apa isi GROOVY dan kendala proyek di WK Rokan?",
            {"Semantic Search", "SQL Executor"},
            {"Knowledge Traversal", "Document Search"},
            {"project_narrative_analysis"},
            set(),
        ),
        (
            "Apa formula GROOVY untuk level E3?",
            {"Knowledge Traversal"},
            {"Semantic Search", "Document Search", "SQL Executor"},
            {"ksmi_reasoning"},
            {("document", "GROOVY")},
        ),
        (
            "Berapa cadangan minyak Lapangan Duri tahun 2025?",
            {"Simple Data Query"},
            {"Knowledge Traversal", "Document Search", "Spatial Resolver"},
            {"resource_sql"},
            set(),
        ),
    ],
)
def test_route_query_selects_only_required_capabilities(
    query: str,
    required: set[str],
    excluded: set[str],
    skills: set[str],
    knowledge: set[tuple[str, str]],
) -> None:
    decision = route_query(query)
    assert required <= set(decision.allowed_tools)
    assert not excluded & set(decision.allowed_tools)
    assert set(decision.skill_names) == skills
    assert {(r.topic, r.entity) for r in decision.required_knowledge} == knowledge


def test_simple_factual_route_selects_at_most_two_tools() -> None:
    """The simple factual route exposes at most two tools to the model."""
    decision = route_query("Berapa cadangan minyak Lapangan Duri tahun 2025?")
    assert len(decision.allowed_tools) <= 2


@pytest.mark.parametrize(
    "number",
    [
        "SRT-0012/ZZ/2023/A1",
        "/Z1122/2023-E3",
        "123-ZZZ12/2023-S1",
        "SRT-0X12/ZZ1234/2023/A1",
        "SRT-12/3 /ZZ1234/2023/A1",
        "SRT- 0123 ABCDEFGH/2023/E3",
    ],
)
def test_literal_letter_is_not_a_level_or_report_year(number):
    route = route_query(f"Cari {number}")
    assert isinstance(route, RoutePlan)
    assert route.skill_names == ("document_evidence",)
    assert "Document Search" in route.allowed_tools
    assert not route.required_knowledge and not route.report_year
    mixed = route_query(f"Bandingkan {number} dengan data proyek WAP 2025")
    assert isinstance(mixed, RoutePlan) and mixed.report_year == 2025
    assert {"resource_sql", "document_evidence"} <= set(mixed.skill_names)


def test_visualization_is_additive_to_the_spatial_route() -> None:
    ordinary = route_query("Which fields are within a 10 km radius of Duri?")
    visualization = route_query(
        "Show a map overlay of fields within a 10 km radius of Duri."
    )

    assert ordinary.visualization is False
    assert visualization.visualization is True
    # The visualization flag is additive: the route keeps its spatial/data
    # capability set; configured rendering tools are added at binding time
    # (covered by tests/test_agent_single_system_message.py).
    assert set(visualization.allowed_tools) == set(ordinary.allowed_tools)
    assert {"Spatial Resolver", "SQL Executor"} <= set(visualization.allowed_tools)
    assert visualization.skill_names == ordinary.skill_names == ("spatial_analysis",)


@pytest.mark.parametrize(
    ("query", "skills", "tools", "evidence"),
    [
        (
            "Analisis strategis nasional",
            ("resource_sql", "strategic_analysis"),
            {"execute_sql"},
            {"records"},
        ),
        (
            "Apakah POD Duri direvisi?",
            ("entity_history",),
            {"explore_entity"},
            {"identity", "revision"},
        ),
        (
            "Bandingkan komitmen dalam surat dengan data proyek 2025",
            ("entity_history", "document_evidence", "resource_sql"),
            {"explore_entity", "read_document", "execute_sql"},
            {"identity", "document_read", "records"},
        ),
        (
            "Berapa dokumen tentang POD?",
            ("document_evidence",),
            {"aggregate_documents"},
            {"document_count"},
        ),
    ],
)
def test_composite_tasks(query, skills, tools, evidence):
    plan = route_query(query)
    assert isinstance(plan, RoutePlan)
    assert plan.skill_names == skills
    assert (
        tuple(s.name for s in select_skills_for_route(plan, discover_skills()))
        == skills
    )
    assert tools <= set(map(canonical_tool_name, plan.initial_tools))
    assert set(plan.required_evidence) == evidence


def test_effective_date_and_wap_are_distinct():
    plan = route_query(
        "Apakah POD Duri direvisi per 2023-06-01? Tunjukkan surat 2022 dan halaman yang "
        "mengubah komitmen sumur, lalu bandingkan dengan realisasi proyek pada WAP 2025."
    )
    assert isinstance(plan, RoutePlan)
    assert plan.report_year == 2025 and plan.as_of == "2023-06-01"
    assert plan.classification.detected_entities["report_year"] == "2025"
    assert plan.required_knowledge == ()
    assert plan.skill_names == ("entity_history", "document_evidence", "resource_sql")
    assert "Read Document Section" in plan.deferred_tools
    assert "Read Document Section" not in plan.initial_tools


def test_independent_rollbacks(monkeypatch):
    flags = {"composite_routing": True, "document_navigation": False}
    monkeypatch.setattr(Config, "get_iris_config", lambda: flags)
    plan = route_query("Bandingkan surat dengan data proyek 2025")
    assert isinstance(plan, RoutePlan)
    assert "SQL Executor" in plan.allowed_tools
    assert "Read Document Section" not in plan.deferred_tools
    flags["composite_routing"] = False
    legacy = route_query("Bandingkan surat dengan data proyek 2025")
    assert not isinstance(legacy, RoutePlan)
    assert legacy.skill_names == ("document_evidence",)
    assert "SQL Executor" not in legacy.allowed_tools


def test_prior_request_supplies_subject_but_never_a_document_location():
    plan = route_query("Apa pengecualiannya?", conversation_context="Baca surat doc-7")
    assert isinstance(plan, RoutePlan)
    assert plan.skill_names == ("document_evidence",)
    assert plan.doc_id is None
    assert "Document Reader" in plan.initial_tools
    assert "Read Document Pages" not in plan.initial_tools
