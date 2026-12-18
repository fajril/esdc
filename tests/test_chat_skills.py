"""Unit tests for deterministic chat-skill selection."""

from pathlib import Path

import pytest

from esdc.chat.query_classifier import route_query
from esdc.chat.skills import (
    Skill,
    _load_skills,
    discover_skills,
    select_skills,
    select_skills_for_route,
    skill_catalog,
    skill_matches_query,
)


def test_catalog_from_manifests():
    catalog = skill_catalog()
    assert {row["name"] for row in catalog} == {s.name for s in discover_skills()}
    assert all(
        "instructions" not in row and row["required_evidence"] for row in catalog
    )
    assert (
        next(row for row in catalog if row["name"] == "strategic_analysis")["role"]
        == "companion"
    )


@pytest.mark.parametrize(
    "invalid",
    [
        "version: 2",
        "query_types: [FAKE]",
        "tools: [fake]",
        "optional_tools: [fake]",
        "depends_on: [other]",
        "instructions: ../secret.md",
        "token_budget: 0",
    ],
)
def test_reject_invalid_manifest(tmp_path, invalid):
    (tmp_path / "secret.md").write_text("outside")
    directory = tmp_path / "local"
    directory.mkdir()
    (directory / "skill.yaml").write_text(invalid)
    with pytest.raises(ValueError):
        _load_skills(tmp_path)


def test_legacy_and_duplicate_or_cyclic_manifests(tmp_path):
    for name in ("first", "second"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "skill.yaml").write_text("name: first")
    with pytest.raises(ValueError, match="Duplicate"):
        _load_skills(tmp_path)
    (tmp_path / "second/skill.yaml").write_text("depends_on: [first]")
    (tmp_path / "first/skill.yaml").write_text("depends_on: [second]")
    with pytest.raises(ValueError, match="cyclic"):
        _load_skills(tmp_path)
    (tmp_path / "first/skill.yaml").write_text("description: legacy")
    assert _load_skills(tmp_path)[0] == Skill(name="first", description="legacy")


def _strategic_skill(triggers: list[str] | None = None) -> Skill:
    return Skill(
        name="strategic_analysis",
        description="test strategic skill",
        triggers=tuple(
            triggers
            if triggers is not None
            else ["analisis strategis", "exploration highlight"]
        ),
        instructions="# Strategic Analysis Skill\n",
    )


def test_select_skills_returns_no_skill_for_greeting() -> None:
    assert select_skills("halo", [_strategic_skill()]) == []


def test_select_skills_returns_no_skill_for_ordinary_resource_lookup() -> None:
    query = "berapa potensi lapangan dan cadangan minyak tahun 2025?"
    assert select_skills(query, [_strategic_skill()]) == []


def test_select_skills_returns_strategic_skill_for_explicit_request() -> None:
    selected = select_skills("Buat ANALISIS STRATEGIS nasional", [_strategic_skill()])
    assert [skill.name for skill in selected] == ["strategic_analysis"]


def test_select_skills_normalizes_whitespace() -> None:
    selected = select_skills("buat  exploration\n highlight", [_strategic_skill()])
    assert [skill.name for skill in selected] == ["strategic_analysis"]


def test_skill_matches_query_does_not_match_inside_word() -> None:
    skill = _strategic_skill(["analisis"])
    assert skill_matches_query(skill, "praanalisis data") is False


def test_skill_matches_query_ignores_empty_trigger() -> None:
    assert skill_matches_query(_strategic_skill([]), "analisis strategis") is False
    assert skill_matches_query(_strategic_skill([""]), "analisis strategis") is False
    assert (
        skill_matches_query(
            _strategic_skill(["", "analisis strategis"]), "analisis strategis"
        )
        is True
    )


def test_repository_strategic_skill_requires_explicit_analysis_request() -> None:
    skills = discover_skills()
    assert select_skills("berapa potensi lapangan Duri?", skills) == []
    selected = select_skills("buat analisis strategis nasional", skills)
    assert [skill.name for skill in selected] == ["strategic_analysis"]


def test_ksmi_skill_does_not_need_literal_trigger() -> None:
    decision = route_query("Bolehkah proyek berpindah dari E3 ke E4?")
    selected = select_skills_for_route(decision, discover_skills())
    assert [skill.name for skill in selected] == ["ksmi_reasoning"]


def test_groovy_content_route_selects_narrative_playbook() -> None:
    decision = route_query("Apa isi GROOVY dan kendala proyek di WK Rokan?")
    selected = select_skills_for_route(decision, discover_skills())
    assert [skill.name for skill in selected] == ["project_narrative_analysis"]


def test_route_selection_rejects_unbound_tool_contract() -> None:
    decision = route_query("berapa cadangan minyak Lapangan Duri tahun 2025?")
    skill = Skill(
        name="resource_sql",
        description="resource workflow",
        query_types=("SIMPLE_FACTUAL",),
        tools=("SQL Executor",),
    )
    assert select_skills_for_route(decision, [skill]) == []


def test_repository_playbooks_have_expected_route_contracts() -> None:
    by_name = {skill.name: skill for skill in discover_skills()}
    assert {
        "ksmi_reasoning",
        "resource_sql",
        "project_narrative_analysis",
        "spatial_analysis",
        "document_evidence",
    } <= set(by_name)
    assert by_name["ksmi_reasoning"].tools == ("Knowledge Traversal",)
    assert by_name["document_evidence"].query_types == ("DOCUMENT",)


def test_missing_yaml_lists_are_empty_tuples() -> None:
    skill = Skill(name="minimal", description="minimal")
    assert skill.query_types == ()
    assert skill.tools == ()
    assert skill.triggers == ()


def test_spatial_skill_requires_catalog_first_attribution_and_geometry_rules() -> None:
    instructions = (
        Path(__file__).parents[1]
        / "esdc"
        / "chat"
        / "skills"
        / "spatial_analysis"
        / "instructions.md"
    ).read_text(encoding="utf-8")
    required = (
        "spatial_layer_catalog",
        "existing `DB_PATH`",
        "authoritative geometry",
        "Reproject geometries",
        "layer name, version",
        "CRS, and attribution",
        "omit that overlay",
        "geopandas",
        "shapely",
        "pyproj",
    )
    for phrase in required:
        assert phrase in instructions


def test_spatial_skill_forbids_host_paths_and_runtime_downloads() -> None:
    instructions = " ".join(
        (
            Path(__file__).parents[1]
            / "esdc"
            / "chat"
            / "skills"
            / "spatial_analysis"
            / "instructions.md"
        )
        .read_text(encoding="utf-8")
        .split()
    )
    forbidden = (
        "download runtime tiles",
        "add host paths or mount variables",
        "model-controlled package installation path",
    )
    for phrase in forbidden:
        assert phrase in instructions
