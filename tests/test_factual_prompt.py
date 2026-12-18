"""Coverage of lightweight factual lookups and category-specific fallback."""

import pytest

from esdc.chat.prompts import get_system_prompt
from esdc.chat.query_classifier import (
    QueryClassifier,
    QueryType,
    format_classification_for_prompt,
    get_tools_for_classification,
)


def test_short_prompt_retains_general_data_and_source_rules():
    prompt = get_system_prompt(simple=True)
    assert len(prompt) < 6000
    for rule in (
        "IRIS",
        "read-only",
        "report_year",
        "uncert_level",
        "2. Middle Value",
        "Never sum uncertainty",
        "project_class",
        "project_stage",
        "MSTB",
        "BSCF",
        "5.615",
        "cite",
        "[doc_id]",
        "Document Aggregator",
        "Semantic Search",
        "Spatial Resolver",
        "Knowledge Traversal",
        "Entity Knowledge Explorer",
    ):
        assert rule in prompt


def test_factual_tools_can_expand_after_an_inconclusive_lookup():
    result = QueryClassifier().classify("berapa cadangan lapangan Duri tahun 2024?")
    narrow = get_tools_for_classification(result, simple=True)
    assert set(narrow) == {"Simple Data Query", "SQL Executor", "Schema Inspector"}
    assert "newly available tools" in format_classification_for_prompt(result)
    broad = get_tools_for_classification(result)
    assert set(narrow) < set(broad)
    assert {"Entity Knowledge Explorer", "Document Search", "Entity Resolver"} <= set(
        broad
    )


@pytest.mark.parametrize(
    ("question", "category", "specialist"),
    [
        ("cadangan menurut surat 2024", QueryType.DOCUMENT, "Document Search"),
        ("cadangan di dekat Duri", QueryType.SPATIAL, "Spatial Resolver"),
        ("kendala teknis cadangan", QueryType.CONCEPTUAL, "Semantic Search"),
        ("definisi cadangan KSMI", QueryType.COMPLEX_FACTUAL, "Knowledge Traversal"),
        ("status proyek Abadi", QueryType.COMPLEX_FACTUAL, "Entity Knowledge Explorer"),
        ("halo", QueryType.AMBIGUOUS, "Entity Knowledge Explorer"),
    ],
)
def test_narrow_tools_do_not_hide_specialist_queries(question, category, specialist):
    result = QueryClassifier().classify(question)
    assert result.query_type == category
    assert specialist in get_tools_for_classification(result, simple=True)


def test_timeseries_and_in_place_queries_have_the_right_table_and_guide():
    classifier = QueryClassifier()
    result = classifier.classify("profil produksi")
    assert result.suggested_table == "field_timeseries"
    narrow = get_tools_for_classification(result, simple=True)
    assert "Timeseries Column Guide" in narrow
    assert "Timeseries Column Guide" in format_classification_for_prompt(result)
    inplace = classifier.classify("IOIP lapangan Duri")
    assert inplace.suggested_table == "project_resources"
    prospective = classifier.classify("potensi eksplorasi")
    assert "rec_oc_risked" in prospective.suggested_columns


def test_long_pasted_text_is_not_copied_into_classification_instructions():
    result = QueryClassifier().classify("cadangan lapangan " + "sensitive " * 10_000)
    assert result.query_type == QueryType.AMBIGUOUS
    assert "sensitive" not in format_classification_for_prompt(result)


def test_document_followups_and_mixed_intents_keep_their_lookup_tools():
    classifier = QueryClassifier()
    for query in ["Cari semua dokumen POD", "Find all documents about POD"]:
        result = classifier.classify(query)
        initial = get_tools_for_classification(result, simple=True)
        assert "Document Aggregator" in initial
        assert "Document Search" in get_tools_for_classification(result)
    generic = classifier.classify("Surat persetujuan POD Duri")
    assert set(get_tools_for_classification(generic, simple=True)) == {
        "Document Aggregator",
        "Document Search",
        "Document Reader",
    }
    remarks = classifier.classify("Apa isu teknis dalam project remarks level E3?")
    assert "project_name" not in remarks.detected_entities
    assert {"Semantic Search", "Problem Cluster Search", "Knowledge Traversal"} <= set(
        get_tools_for_classification(remarks, simple=True)
    )


def test_year_comparison_of_forecasts_uses_timeseries_guide():
    result = QueryClassifier().classify("Bandingkan profil produksi Duri 2023 vs 2024")
    assert result.query_type == QueryType.YEAR_TRANSITION
    assert result.suggested_table == "field_timeseries"
    initial = get_tools_for_classification(result, simple=True)
    assert "Timeseries Column Guide" in initial
    assert "forecast `year`" in format_classification_for_prompt(result)


def test_transition_instructions_also_work_with_the_local_knowledge_fallback():
    from esdc.chat.domain_knowledge.ksmi_loader import ksmi_retrieve

    result = QueryClassifier().classify("Apakah E3 bisa langsung menjadi E4?")
    assert 'topic="transition" without an entity' in format_classification_for_prompt(
        result
    )
    # In the YAML fallback an entity argument retrieves a level definition.
    assert "E3 → E0, E2, E5" in ksmi_retrieve("transition")
