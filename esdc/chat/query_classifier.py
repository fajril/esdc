"""Query classification for optimal tool selection.

Pre-classifies incoming queries to determine the minimal set of tools needed.
This reduces tool calls from 3-4 per query to 1-2 for most cases.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto
from typing import Literal


class QueryType(Enum):
    """Query classification types."""

    SIMPLE_FACTUAL = auto()
    COMPLEX_FACTUAL = auto()
    CONCEPTUAL = auto()
    SPATIAL = auto()
    YEAR_TRANSITION = auto()
    AMBIGUOUS = auto()
    DOCUMENT = auto()


@dataclass
class QueryClassification:
    """Result of query classification."""

    query_type: QueryType
    confidence: float  # 0.0-1.0
    detected_entities: dict[str, str]  # e.g., {"field_name": "Duri"}
    suggested_table: str | None
    suggested_columns: list[str]
    reason: str  # Explanation for classification
    document_action: Literal["aggregate", "search"] | None = None
    needs_knowledge: bool = False

    @property
    def can_narrow(self) -> bool:
        """Only restrict the first lookup when there is a concrete intent."""
        if self.query_type == QueryType.AMBIGUOUS or self.confidence < 0.7:
            return False
        if self.query_type == QueryType.COMPLEX_FACTUAL:
            return self.needs_knowledge or bool(
                self.detected_entities.keys() - {"report_year"}
            )
        return True


class QueryClassifier:
    """Classify queries to optimize tool selection."""

    # Simple factual patterns (high confidence, direct SQL possible)
    SIMPLE_PATTERNS = {
        "reserves": {
            "patterns": [
                r"berapa\s+cadangan",
                r"jumlah\s+cadangan",
                r"total\s+cadangan",
                r"cadangan\s+(?:minyak|gas|oil|gas)",
                r"cadangan\s+(?:lapangan|field|wk|wilayah)",
                r"cadangan\s+(?:nasional|indonesia)",
                r"\bcadangan\b",
                r"berapa\s+reserves",
                r"reserves\s+(?:of|in)",
            ],
            "columns": ["res_oc", "res_an", "res_oil", "res_ga", "res_gn"],
            "tables": ["field_resources", "wa_resources", "project_resources"],
            "project_class": "Reserves & GRR",
        },
        "contingent": {
            "patterns": [
                r"potensi\s+contingent",
                r"contingent\s+resources?",
                r"contingent\b",
                r"sumber\s+daya\s+contingent",
                r"potensi\s+(?:tidak\s+)?terkategorikan",
            ],
            "columns": ["rec_oc", "rec_an", "rec_oil", "rec_ga", "rec_gn"],
            "tables": ["field_resources", "wa_resources", "project_resources"],
            "project_class": "Contingent",
        },
        "prospective": {
            "patterns": [
                r"potensi\s+prospective",
                r"potensi\s+eksplorasi",
                r"prospective\s+resources?",
                r"prospective\b",
                r"sumber\s+daya\s+prospective",
                r"sumber\s+daya\s+eksplorasi",
            ],
            "columns": ["rec_oc_risked", "rec_an_risked"],
            "tables": ["field_resources", "wa_resources", "project_resources"],
            "project_class": "Prospective",
        },
        "resources": {
            "patterns": [
                r"berapa\s+sumber\s+daya",
                r"jumlah\s+sumber\s+daya",
                r"total\s+sumber\s+daya",
                r"sumber\s+daya\s+(?:minyak|gas)",
                r"potensi\s+(?:minyak|gas)",
                r"\bpotensi\b",
                r"berapa\s+potensi",
                r"jumlah\s+potensi",
                r"total\s+potensi",
                r"potensi\s+(?:lapangan|field|wk|wilayah|kerja)",
                r"apa\s+potensi",
                r"resources\b",
            ],
            "columns": ["rec_oc", "rec_an", "rec_oil", "rec_ga", "rec_gn"],
            "tables": ["field_resources", "wa_resources", "project_resources"],
            "project_class": None,  # Can be any class
        },
        "production_profile": {
            "patterns": [
                r"profil\s+produksi",
                r"forecast",
                r"proyeksi\s+produksi",
                r"produksi\s+(?:minyak|gas)\s+(?:tahun|tahunan)",
            ],
            "columns": ["tpf_oc", "tpf_an", "slf_oc", "slf_an", "year"],
            "tables": ["field_timeseries", "project_timeseries"],
            "project_class": None,
        },
        "inplace": {
            "patterns": [
                r"(?:initial|original)\s+(?:oil|gas)\s+in\s+place",
                r"ioip|igip",
                r"(?:minyak|gas)\s+in\s+place",
            ],
            "columns": ["prj_ioip", "prj_igip"],
            "tables": ["project_resources"],
            "project_class": None,
        },
    }

    # Entity detection patterns
    ENTITY_PATTERNS = {
        "project_name": [
            r"(?:proyek|project)\s+(?!remarks?\b|level\b|class\b|stage\b)"
            r"(.+?)(?=\s+(?:tahun|year|di|pada|oleh|operator|untuk|dengan|dan)\b|$)",
        ],
        "field_name": [
            r"(?:lapangan|field)\s+(.+?)(?=\s+(?:tahun|year|di|pada|oleh|operator|untuk|dengan|dan|wk|wilayah\s+kerja)\b|$)",
            r"di\s+(\w+)\s+(?:tahun|tahun\s+\d{4})",  # Contextual
        ],
        "wk_name": [
            r"(?:wk|wilayah\s+kerja|working\s+area)\s+(.+?)(?=\s+(?:tahun|year|di|pada|oleh|operator|untuk|dengan|dan|lapangan|field)\b|$)",
        ],
        "operator_name": [
            r"(?:operator|perusahaan|oleh)\s+(.+?)(?=\s+(?:tahun|year|di|pada|untuk|dengan|dan|wk|wilayah\s+kerja|lapangan|field)\b|$)",
        ],
        "report_year": [
            r"tahun\s+(\d{4})",
            r"year\s+(\d{4})",
            r"(?:\s)(\d{4})(?:\s|$)",  # Standalone year
        ],
        "province": [
            r"provinsi\s+(\w+)",
            r"di\s+(\w+)\s+(?:provinsi|province)",
        ],
        "basin": [
            r"cekungan\s+(\w+)",
            r"basin\s+(\w+)",
        ],
    }

    # Conceptual patterns (need semantic search)
    CONCEPTUAL_PATTERNS = {
        "project_remarks": [
            r"\b(?:project[ _])?remarks?\b",
            r"\b(?:isu|masalah|kendala)\s+(?:teknis|ekonomi|proyek|project)\b",
            r"\bproblem[ _]clusters?\b",
        ],
        "economic_issues": [
            r"tidak\s+ekonomis",
            r"economic\s+issue",
            r"low\s+oil\s+price",
            r"tidak\s+layak",
            r"not\s+viable",
            r"suboptimal",
        ],
        "technical_problems": [
            r"kendala\s+teknis",
            r"technical\s+problem",
            r"challenges",
            r"issues",
            r"masalah\s+teknis",
            r"kompleksitas",
            r"complexity",
        ],
        "reservoir_issues": [
            r"ketebalan",
            r"porositas",
            r"permeabilitas",
            r"heterogen",
        ],
    }

    # Document patterns (surat, MoM, berita acara, official correspondence)
    DOCUMENT_PATTERNS = {
        "document_enumeration": [
            r"\b(?:berapa|jumlah|daftar)\s+(?:banyak\s+)?(?:dokumen|surat)\b",
            r"\b(?:semua|seluruh)\s+(?:dokumen|surat)\b",
            r"\b(?:dokumen|surat)\s+(?:apa|mana)\s+saja\b",
            r"\b(?:how\s+many|count|all)\s+documents?\b",
        ],
        "document_types": [
            r"\b(?:surat|dokumen|documents?)\b",
            r"\bmom\b",
            r"minutes\s+of\s+meeting",
            r"berita\s+acara",
            r"notulen",
            r"korespondensi",
            r"correspondence",
            r"official\s+letter",
        ],
        "document_references": [
            r"pod\s+(?:i{1,3}|iv|\d+|pertama|kedua|ketiga)\s+.*revisi",
            r"revisi\s+\d+",
            r"persetujuan\s+(?:pod|wp&?b|afe|poffd|pofd)",
        ],
    }

    # Spatial patterns
    SPATIAL_PATTERNS = {
        "proximity": [
            r"\bdekat(?:in)?\b",
            r"near",
            r"terdekat",
            r"closest",
            r"sekitar",
        ],
        "distance": [
            r"jarak",
            r"distance",
            r"radius",
            r"km\s+dari",
        ],
    }

    # Year transition patterns (comparing data across years)
    YEAR_TRANSITION_PATTERNS = [
        r"tahun\s+\d{4}.*(?:namun|tetapi|tapi|namun\s+di)\s+(?:tahun\s+)?\d{4}",
        r"dari\s+tahun\s+\d{4}.*(?:ke|menjadi)\s+(?:tahun\s+)?\d{4}",
        r"di\s+\d{4}.*(?:menjadi|berubah|berpindah).*\d{4}",
        r"in\s+\d{4}.*(?:became|changed|moved|transitioned).*\d{4}",
        r"\d{4}\s+(?:to|vs|versus)\s+\d{4}",
    ]

    def classify(self, query: str) -> QueryClassification:
        """Classify a query and return optimal tool configuration.

        Args:
            query: The user's query string

        Returns:
            QueryClassification with type, confidence, and suggestions
        """
        # Long pasted text can make entity and transition patterns expensive
        # and duplicate much of the input in the system instructions. Leave
        # the complete user message for the model's context guard.
        if len(query) > 4096:
            return QueryClassification(
                query_type=QueryType.AMBIGUOUS,
                confidence=0.5,
                detected_entities={},
                suggested_table=None,
                suggested_columns=[],
                reason="Long input; choose tools from the full query.",
            )
        query_lower = query.lower()
        detected_entities = self._extract_entities(query_lower)
        # Maturity codes also occur in questions with no explicit "KSMI".
        needs_knowledge = bool(
            re.search(r"\b(?:ksmi|prms|e[0-8]|x[0-6]|a[12])\b", query_lower)
        )

        # Check for document queries first (highest priority) — surat/MoM/
        # berita acara wording (e.g. "persetujuan") could otherwise drift
        # into CONCEPTUAL, so document intent must be resolved explicitly.
        document_match = self._match_patterns(query_lower, self.DOCUMENT_PATTERNS)
        if document_match:
            action: Literal["aggregate", "search"] | None = None
            if document_match == "document_enumeration":
                action = "aggregate"
            elif re.search(
                r"\b(?:cari|carikan|temukan|find|search|kutip|quote|baca|read)\b",
                query_lower,
            ):
                action = "search"
            return QueryClassification(
                query_type=QueryType.DOCUMENT,
                confidence=0.9,
                detected_entities=detected_entities,
                suggested_table=None,
                suggested_columns=[],
                reason=f"Document query detected: {document_match}",
                document_action=action,
                needs_knowledge=needs_knowledge,
            )

        # Check for conceptual queries
        conceptual_match = self._match_patterns(query_lower, self.CONCEPTUAL_PATTERNS)
        if conceptual_match:
            return QueryClassification(
                query_type=QueryType.CONCEPTUAL,
                confidence=0.9,
                detected_entities=detected_entities,
                suggested_table=None,  # Semantic search first
                suggested_columns=[],
                reason=f"Conceptual query detected: {conceptual_match}",
                needs_knowledge=needs_knowledge,
            )

        # Check for spatial queries
        spatial_match = self._match_patterns(query_lower, self.SPATIAL_PATTERNS)
        if spatial_match:
            return QueryClassification(
                query_type=QueryType.SPATIAL,
                confidence=0.85,
                detected_entities=detected_entities,
                suggested_table=None,
                suggested_columns=[],
                reason=f"Spatial query detected: {spatial_match}",
                needs_knowledge=needs_knowledge,
            )

        # Check for year transition queries
        if self._matches_year_transition(query_lower):
            profile = any(
                re.search(pattern, query_lower)
                for pattern in self.SIMPLE_PATTERNS["production_profile"]["patterns"]
            )
            return QueryClassification(
                query_type=QueryType.YEAR_TRANSITION,
                confidence=0.85,
                detected_entities=detected_entities,
                suggested_table=(
                    self._suggest_table("production_profile", detected_entities)
                    if profile
                    else "project_resources"
                ),
                suggested_columns=(
                    ["year", "report_year", "tpf_oc", "tpf_an"]
                    if profile
                    else ["project_class", "report_year"]
                ),
                reason="Year-over-year transition/comparison query detected",
                needs_knowledge=needs_knowledge,
            )

        # Domain questions often also contain a simple volume keyword.
        if needs_knowledge or re.search(
            r"\b(?:definisi|definition|apa itu)\b", query_lower
        ):
            return QueryClassification(
                query_type=QueryType.COMPLEX_FACTUAL,
                confidence=0.85,
                detected_entities=detected_entities,
                suggested_table=None,
                suggested_columns=[],
                reason="Check domain definitions and rules with Knowledge Traversal.",
                needs_knowledge=True,
            )

        # Check for simple factual queries
        for query_category, config in self.SIMPLE_PATTERNS.items():
            for pattern in config["patterns"]:
                if re.search(pattern, query_lower, re.IGNORECASE):
                    # Determine table based on entities
                    suggested_table = self._suggest_table(
                        query_category, detected_entities
                    )

                    return QueryClassification(
                        query_type=QueryType.SIMPLE_FACTUAL,
                        confidence=0.9,
                        detected_entities=detected_entities,
                        suggested_table=suggested_table,
                        suggested_columns=config["columns"],
                        reason=f"Matched '{query_category}' pattern: {pattern}",
                    )

        # Check for complex patterns (has entities but not simple)
        if detected_entities:
            return QueryClassification(
                query_type=QueryType.COMPLEX_FACTUAL,
                confidence=0.7,
                detected_entities=detected_entities,
                suggested_table="project_resources",  # Default
                suggested_columns=["project_name", "project_remarks"],
                reason="Entities detected but no simple pattern match",
            )

        # Fallback
        return QueryClassification(
            query_type=QueryType.AMBIGUOUS,
            confidence=0.5,
            detected_entities=detected_entities,
            suggested_table=None,
            suggested_columns=[],
            reason="No clear pattern match, using full tool set",
        )

    def _extract_entities(self, query: str) -> dict[str, str]:
        """Extract entities from query."""
        entities = {}
        for entity_type, patterns in self.ENTITY_PATTERNS.items():
            for pattern in patterns:
                match = re.search(pattern, query, re.IGNORECASE)
                if match:
                    value = match.group(1)
                    if entity_type != "report_year":
                        value = self._clean_entity_value(value)
                    if value:
                        entities[entity_type] = value
                    break
        return entities

    def _clean_entity_value(self, value: str) -> str:
        """Normalize a regex-captured entity phrase."""
        cleaned = re.sub(r"\b20\d{2}\b", "", value)
        cleaned = re.sub(r"[^\w\s&./'-]", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        first_word = cleaned.split(" ", 1)[0] if cleaned else ""
        if first_word in {"apa", "yang", "siapa", "berapa", "mana"}:
            return ""
        return cleaned

    def _match_patterns(self, query: str, pattern_groups: dict) -> str | None:
        """Check if query matches any pattern in groups.

        Returns:
            Matched category name or None
        """
        for category, patterns in pattern_groups.items():
            for pattern in patterns:
                if re.search(pattern, query, re.IGNORECASE):
                    return category
        return None

    def _suggest_table(self, query_category: str, entities: dict[str, str]) -> str:
        """Suggest optimal table based on query type and entities."""
        if query_category == "inplace":
            return "project_resources"
        suffix = "timeseries" if query_category == "production_profile" else "resources"
        if "field_name" in entities:
            return f"field_{suffix}"
        if "wk_name" in entities:
            return f"wa_{suffix}"
        if "project_name" in entities or "operator_name" in entities:
            return f"project_{suffix}"
        return f"field_{suffix}"

    def _matches_year_transition(self, query: str) -> bool:
        """Check if query involves year-over-year transition or comparison."""
        for pattern in self.YEAR_TRANSITION_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                return True
        return False


_SCHEMA_TOOLS = ["Schema Inspector", "Table Lister", "Table Selector"]


def _initial_tools(classification: QueryClassification) -> list[str]:
    """Choose the first lookup and its immediate verification tools."""
    kind = classification.query_type
    tools = ["SQL Executor", "Schema Inspector"]
    if kind == QueryType.DOCUMENT:
        tools = ["Document Reader"]
        if classification.document_action != "aggregate":
            tools.append("Document Search")
        if classification.document_action != "search":
            tools.append("Document Aggregator")
    elif kind == QueryType.SIMPLE_FACTUAL:
        tools.insert(0, "Simple Data Query")
    elif kind == QueryType.CONCEPTUAL:
        tools.extend(["Semantic Search", "Problem Cluster Search", "Document Reader"])
    elif kind == QueryType.SPATIAL:
        tools.extend(["Spatial Resolver", "Entity Resolver"])
    elif kind == QueryType.YEAR_TRANSITION:
        tools.append("Entity Resolver")
    elif kind == QueryType.COMPLEX_FACTUAL and not classification.needs_knowledge:
        tools.extend(
            ["Entity Resolver", "Entity Knowledge Explorer", "Document Reader"]
        )

    if classification.needs_knowledge or kind == QueryType.YEAR_TRANSITION:
        tools.append("Knowledge Traversal")
    if (classification.suggested_table or "").endswith("_timeseries"):
        tools.append("Timeseries Column Guide")
    return tools


def get_tools_for_classification(
    classification: QueryClassification, *, simple: bool = False
) -> list[str]:
    """Select LangChain tool names for the query.

    Opt into the narrow initial set only when the agent can expand it after
    unsuccessful lookups. Other callers retain the full category-specific set.
    """
    if simple and classification.can_narrow:
        return _initial_tools(classification)

    base_tools = [
        "Entity Resolver",
        "Entity Knowledge Explorer",
        "Knowledge Traversal",
        "SQL Executor",
        "Simple Data Query",
        "Code Interpreter",
        "Shell Executor",
        "Resources Column Guide",
        "Timeseries Column Guide",
        "Document Search",
        "Document Reader",
        "Document Aggregator",
    ] + _SCHEMA_TOOLS

    if classification.query_type in (
        QueryType.SIMPLE_FACTUAL,
        QueryType.YEAR_TRANSITION,
    ):
        return base_tools

    elif classification.query_type == QueryType.CONCEPTUAL:
        return ["Semantic Search"] + base_tools

    elif classification.query_type == QueryType.SPATIAL:
        return ["Spatial Resolver"] + base_tools

    elif classification.query_type == QueryType.COMPLEX_FACTUAL:
        return ["Uncertainty Resolver", "Problem Cluster Search"] + base_tools

    elif classification.query_type == QueryType.DOCUMENT:
        return ["Semantic Search"] + base_tools  # doc tools already in base_tools

    else:  # AMBIGUOUS
        return [
            "Semantic Search",
            "Spatial Resolver",
            "Uncertainty Resolver",
            "Problem Cluster Search",
        ] + base_tools


def format_classification_for_prompt(classification: QueryClassification) -> str:
    """Format classification as string to inject into system prompt.

    This gives the LLM explicit guidance on how to handle this query.
    """
    lines = [
        "## Query Analysis (Pre-computed)",
        f"- **Query type**: {classification.query_type.name.replace('_', ' ').title()}",
        f"- **Confidence**: {classification.confidence:.0%}",
    ]

    if classification.detected_entities:
        lines.append("- **Detected entities**:")
        for key, value in classification.detected_entities.items():
            lines.append(f"  - {key}: '{value}'")

    if classification.suggested_table:
        lines.append(f"- **Suggested table**: `{classification.suggested_table}`")

    if classification.suggested_columns:
        cols = ", ".join(f"`{c}`" for c in classification.suggested_columns[:4])
        lines.append(f"- **Key columns**: {cols}")

    # Add execution strategy
    lines.append("")
    lines.append("### Execution Strategy")

    if classification.query_type == QueryType.SIMPLE_FACTUAL:
        if (classification.suggested_table or "").endswith("_timeseries"):
            lines.append("Check Timeseries Column Guide before SQL Executor.")
        else:
            lines.append(
                "Use simple_data_query for supported aggregates. Otherwise write "
                "SQL directly using the suggested table and columns if applicable."
            )
        lines.append("- DO NOT call entity_resolver if the entity is clear.")
        lines.append("- DO NOT call get_recommended_table if the table is clear.")
        lines.append("- Default: report_year = MAX, uncert_level = '2. Middle Value'")
        lines.append(
            "- On failure or insufficient results, use newly available tools to "
            "verify the entity, schema or sources. Avoid repeating the same call."
        )

    elif classification.query_type == QueryType.YEAR_TRANSITION:
        lines.append("**This is a year-over-year transition/comparison query.**")
        lines.append("- Write ONE SQL query using CASE WHEN or conditional aggregation")
        if (classification.suggested_table or "").endswith("_timeseries"):
            lines.append(
                "- Check Timeseries Column Guide. Compare forecast `year` values "
                "within the requested WAP unless comparing distinct WAP snapshots."
            )
        else:
            lines.append(
                "- Filter `report_year IN (year1, year2)`. For transitions match "
                "the same project_id across WAPs and compare its class or level. "
                "For yearly totals GROUP BY report_year."
            )

    elif classification.query_type == QueryType.CONCEPTUAL:
        lines.append("**This is a conceptual query about issues/problems.**")
        lines.append(
            "1. Use Semantic Search (semantic_search) for a concept phrase of "
            "at least five words with the requested filters. For literal name or "
            "keyword matches use SQL ILIKE. Use Problem Cluster Search to check "
            "official issue definitions."
        )
        lines.append(
            "2. WAIT for results. Verify project_ids from `remarks` using SQL "
            "Executor. If remarks.status is fallback_to_fts or not_available, "
            "disclose this and suggest `esdc reload --embeddings-only`."
        )
        lines.append(
            "3. Cite relevant document hits with [doc_id], subject and date. "
            "Ignore an unavailable document corpus unless asked about documents."
        )

    elif classification.query_type == QueryType.SPATIAL:
        lines.append("**This is a spatial query.**")
        lines.append(
            "1. Call Spatial Resolver (resolve_spatial) with the requested radius "
            "and pass wk_name whenever a working area is given."
        )
        lines.append("2. WAIT for results")
        lines.append("3. Use returned entity IDs in SQL Executor for related data.")

    elif (
        classification.query_type == QueryType.COMPLEX_FACTUAL
        and classification.suggested_table
    ):
        lines.append("**Entity resolution may be needed.**")
        lines.append("- If the entity is unambiguous → write SQL directly")
        lines.append("- If entities are unclear → call entity_resolver")

    elif classification.query_type == QueryType.DOCUMENT:
        lines.append("**This is a document query (surat/MoM/berita acara).**")
        if classification.document_action != "aggregate":
            lines.append(
                "- For passages, use Document Search (search_documents) with "
                "the query and filters."
            )
        lines.append("- DO NOT call entity_resolver — it cannot find documents")
        lines.append(
            "- Use Document Reader (read_document) for comparisons and quotes. "
            "For another page, pass offset=next_offset."
        )
        lines.append(
            "- If no results: tell the user no matching documents are ingested"
        )
        if classification.document_action != "search":
            lines.append(
                "- For exhaustive counts/lists use Document Aggregator "
                "(aggregate_documents). Keep prior filters on follow-ups. "
                "Report exact `count` separately from `semantic_candidates`. "
                "Mark semantic-only rankings approximate and truncated lists partial."
            )

    if classification.needs_knowledge:
        lines.append(
            '- Verify KSMI rules with Knowledge Traversal. Use topic="level" '
            'for level definitions. For transitions use topic="transition" without '
            "an entity and check the source row in the reachability matrix. "
            "Distinguish direct changes from multi-step paths."
        )

    lines.append("")
    lines.append(f"*Reason: {classification.reason}*")

    return "\n".join(lines)
