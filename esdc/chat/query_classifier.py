"""Query classification for optimal tool selection.

Pre-classifies incoming queries to determine the minimal set of tools needed.
This reduces tool calls from 3-4 per query to 1-2 for most cases.
"""

from __future__ import annotations

import contextlib
import re
from dataclasses import dataclass, replace
from datetime import date
from enum import Enum, auto


class QueryType(Enum):
    """Query classification types."""

    SIMPLE_FACTUAL = auto()
    COMPLEX_FACTUAL = auto()
    CONCEPTUAL = auto()
    SPATIAL = auto()
    YEAR_TRANSITION = auto()
    AMBIGUOUS = auto()
    DOCUMENT = auto()
    KSMI = auto()


@dataclass(frozen=True)
class KnowledgeRequest:
    """A declarative request for a domain-knowledge lookup."""

    topic: str
    entity: str | None = None


@dataclass(frozen=True)
class RoutingDecision:
    """Minimal capabilities and declarative context for one query."""

    classification: QueryClassification
    allowed_tools: tuple[str, ...]
    skill_names: tuple[str, ...]
    required_knowledge: tuple[KnowledgeRequest, ...]
    visualization: bool = False


NAVIGATION_TOOLS = (
    "get_document_structure",
    "search_within_document",
    "read_document_section",
    "read_document_pages",
)


@dataclass(frozen=True)
class RoutePlan(RoutingDecision):
    """The legacy allowed_tools are the initial bindings, in display order."""

    tasks: tuple[tuple[str, str], ...] = ()
    deferred_tools: tuple[str, ...] = ()
    required_evidence: tuple[str, ...] = ()
    selected_identity: str | None = None
    as_of: str | None = None
    report_year: int | None = None
    doc_id: str | None = None
    document_version: str | None = None
    location: str | None = None
    follow_up: bool = False
    well_count: bool = False

    @property
    def initial_tools(self) -> tuple[str, ...]:
        return self.allowed_tools

    @property
    def permitted_tools(self) -> tuple[str, ...]:
        return self.initial_tools + self.deferred_tools

    @property
    def primary_goal(self) -> str:
        return (
            self.skill_names[0]
            if self.skill_names
            else self.classification.query_type.name
        )

    @property
    def companion_tasks(self) -> tuple[str, ...]:
        return self.skill_names[1:]


@dataclass
class QueryClassification:
    """Result of query classification."""

    query_type: QueryType
    confidence: float  # 0.0-1.0
    detected_entities: dict[str, str]  # e.g., {"field_name": "Duri"}
    suggested_table: str | None
    suggested_columns: list[str]
    reason: str  # Explanation for classification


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
            r"(?:\s)(\d{4})(?:\s|$|[?.!,;:])",  # Standalone year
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
        "document_types": [
            r"\b(?:surat|dokumen|documents?)\b",
            r"\bmom\b",
            r"minutes\s+of\s+meeting",
            r"berita\s+acara",
            r"notulen",
            r"korespondensi",
            r"correspondence",
            r"official\s+letter",
            r"dokumen\s+(?:resmi|persetujuan|terkait)",
        ],
        "document_references": [
            r"pod\s+(?:i{1,3}|iv|\d+|pertama|kedua|ketiga)\s+.*revisi",
            r"revisi\s+\d+",
            r"persetujuan\s+(?:pod|wp&?b|afe|poffd|pofd)",
        ],
        "document_enumeration": [
            r"berapa\s+(?:banyak\s+)?dokumen",
            r"dokumen\s+(?:apa|mana)\s+saja",
            r"how\s+many\s+documents",
            r"(?:list|show)\s+all\s+documents",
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
        if len(query) > 4096:
            return QueryClassification(
                QueryType.AMBIGUOUS, 0.5, {}, None, [], "Long input."
            )
        query_lower = query.lower()
        detected_entities = self._extract_entities(query_lower)

        # KSMI terminology is deliberately checked before generic conceptual,
        # factual, and fallback classification.  A level is extracted only
        # from an explicit token (for example, ``E3``), never inferred from
        # surrounding prose.
        if self._matches_ksmi(query_lower):
            return QueryClassification(
                query_type=QueryType.KSMI,
                confidence=0.9,
                detected_entities=detected_entities,
                suggested_table=None,
                suggested_columns=[],
                reason="KSMI classification or domain-knowledge query detected",
            )

        # Check for document queries first (highest priority) — surat/MoM/
        # berita acara wording (e.g. "persetujuan") could otherwise drift
        # into CONCEPTUAL, so document intent must be resolved explicitly.
        document_match = self._match_patterns(query_lower, self.DOCUMENT_PATTERNS)
        if document_match:
            return QueryClassification(
                query_type=QueryType.DOCUMENT,
                confidence=0.9,
                detected_entities=detected_entities,
                suggested_table=None,
                suggested_columns=[],
                reason=f"Document query detected: {document_match}",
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
                suggested_table=self._suggest_table(
                    "production_profile", detected_entities
                )
                if profile
                else "project_resources",
                suggested_columns=["year", "report_year", "tpf_oc", "tpf_an"]
                if profile
                else ["project_class", "report_year"],
                reason="Year-over-year transition/comparison query detected",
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
        """Extract entities from query.

        Report years prefer the earliest match across all patterns so that a
        year in the current request wins over a later year carried in from
        conversation context; other entity types keep pattern priority.
        """
        entities = {}
        for entity_type, patterns in self.ENTITY_PATTERNS.items():
            match = None
            for pattern in patterns:
                candidate = re.search(pattern, query, re.IGNORECASE)
                if candidate is None:
                    continue
                if entity_type != "report_year":
                    match = candidate
                    break
                if match is None or candidate.start() < match.start():
                    match = candidate
            if match:
                value = match.group(1)
                if entity_type != "report_year":
                    value = self._clean_entity_value(value)
                if value:
                    entities[entity_type] = value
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
        _resource_categories = (
            "reserves",
            "resources",
            "contingent",
            "prospective",
            "inplace",
        )

        if "field_name" in entities:
            if query_category in _resource_categories:
                return "field_resources"
            elif query_category == "production_profile":
                return "field_timeseries"

        if "wk_name" in entities:
            if query_category in _resource_categories:
                return "wa_resources"
            elif query_category == "production_profile":
                return "wa_timeseries"

        if "project_name" in entities or "operator_name" in entities:
            if query_category == "production_profile":
                return "project_timeseries"
            return "project_resources"

        if query_category in _resource_categories:
            return "field_resources"

        if query_category == "production_profile":
            return "field_timeseries"
        return "project_resources"

    def _matches_year_transition(self, query: str) -> bool:
        """Check if query involves year-over-year transition or comparison."""
        for pattern in self.YEAR_TRANSITION_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                return True
        return False

    def _matches_ksmi(self, query: str) -> bool:
        """Check for explicit KSMI vocabulary or level/classification intent."""
        if re.search(r"\bksmi\b", query, re.IGNORECASE):
            return True
        if _KSMI_LEVEL_RE.search(query):
            return True
        return bool(
            re.search(
                r"\b(?:wap|groovy|pse|izin\s+berproduksi|transisi|transition)\b",
                query,
                re.IGNORECASE,
            )
            or re.search(
                r"\b(?:formula|formulasi|rumus|hierarki|hierarchy|klasifikasi|classification)\b"
                r".*\b(?:ksmi|level|proyek|project)\b",
                query,
                re.IGNORECASE,
            )
        )


_KSMI_LEVEL_RE = re.compile(r"\b(?:E[0-8]|X[0-6]|A[12])\b", re.IGNORECASE)
_KSMI_RECORD_TERMS = re.compile(
    r"\b(?:proyek|project|lapangan|field|wk|wilayah\s+kerja|\d{4})\b",
    re.IGNORECASE,
)

_VISUALIZATION_NOUN = (
    r"(?:peta|pemetaan|petakan|map|mapping|plot|plotting|grafik|chart|"
    r"visualisasi|visualisasikan|visuali[sz]e|visualization|overlay|gambar)"
)
_VISUALIZATION_MENTION_RE = re.compile(rf"\b{_VISUALIZATION_NOUN}\b", re.IGNORECASE)
# Contrast boundaries reset negation scope; coordination ("atau"/"dan"/"or"/
# "and") deliberately does not, so "jangan peta atau grafik" stays negated.
# A comma only resets scope when the following text starts an independent
# affirmative command. This keeps noun lists ("peta, grafik, atau gambar")
# under the same negator while allowing "jangan peta, tampilkan grafik".
_VISUALIZATION_CLAUSE_RE = re.compile(
    r"[;.]|,\s*(?=(?:(?:tolong|please)\s+)?(?:tampilkan|"
    r"tampilkanlah|buat|buatkan|bikin|show|display|create|make|"
    r"visualisasikan|visuali[sz]e|generate)\b)|"
    r"\b(?:tapi|tetapi|namun|melainkan|but|however|yet)\b",
    re.IGNORECASE,
)
_VIZ_NEGATOR_RE = re.compile(
    r"\b(?:jangan(?!\s+lupa\b)|tanpa|bukan|no|not|don't|do\s+not|"
    r"without|tidak(?!\s+hanya))\b",
    re.IGNORECASE,
)

# Only explicit deictic/anaphoric markers or a year-only elliptical reference
# count as an incomplete request. A complete but unrecognized question
# ("berapa produksi sumur tahun 2025?") must not inherit an older subject.
_ANAPHORA_RE = re.compile(
    r"\b(?:tersebut|tadi|sebelumnya|itu|this|that|those|these|them|its)\b"
    r"|^\s*(?:dan|lalu|kemudian|kalau|jika|bagaimana\s+dengan|"
    r"what\s+about|how\s+about)\b",
    re.IGNORECASE,
)
_DEFINITION_RE = re.compile(
    r"^\s*(?:apa\s+itu|apa\s+yang\s+dimaksud|what\s+is|jelaskan|explain|"
    r"definisi|definition)\b",
    re.IGNORECASE,
)
_YEAR_ONLY_STRIP_RE = re.compile(
    r"\b(?:bagaimana|berapa|apakah|apa|what|how|about|kalau|jika|dan|lalu|"
    r"kemudian|tahun|year|nya|di|pada|untuk|dong|ya|kah|sih)\b"
    r"|\b\d{4}\b",
    re.IGNORECASE,
)


def _is_elliptical_year_follow_up(query: str) -> bool:
    """True when a query is only a year reference plus filler question words."""
    stripped = _YEAR_ONLY_STRIP_RE.sub(" ", query)
    stripped = re.sub(r"[^\w\s]", " ", stripped)
    return not re.sub(r"\s+", " ", stripped).strip()


def _needs_conversation_context(
    query: str, classification: QueryClassification
) -> bool:
    """Return True only for a genuinely incomplete or anaphoric request."""
    if classification.query_type == QueryType.COMPLEX_FACTUAL:
        return _is_elliptical_year_follow_up(query)
    if classification.query_type != QueryType.AMBIGUOUS:
        return False
    if _DEFINITION_RE.search(query):
        return False
    return bool(_ANAPHORA_RE.search(query))


def _visualization_requested(query: str) -> bool:
    """True when any visualization mention survives its local negation scope.

    Each mention is evaluated inside its own contrast clause, so a negated map
    does not suppress an explicitly requested chart, while a negation scoped
    over coordination ("jangan peta atau grafik") still disables all mentions.
    """
    for clause in _VISUALIZATION_CLAUSE_RE.split(query):
        for mention in _VISUALIZATION_MENTION_RE.finditer(clause):
            prefix = clause[: mention.start()]
            negators = list(_VIZ_NEGATOR_RE.finditer(prefix))
            if not negators:
                return True
            # Once a negator appears in this clause, keep its scope through
            # arbitrary verbs, articles, coordinators, and named subjects.
            # Unknown words are not affirmative evidence; only an explicit
            # clause boundary (contrast or independent command) can reset it.
    return False


def _explicit_ksmi_level(query: str) -> str | None:
    """Return the first explicitly written KSMI level token, if any."""
    match = _KSMI_LEVEL_RE.search(query)
    return match.group(0).upper() if match else None


def _ksmi_entity(query: str) -> str:
    """Return the stable entity label used by declarative KSMI lookups."""
    lowered = query.lower()
    if "groovy" in lowered:
        return "GROOVY"
    if "pse" in lowered:
        return "PSE"
    return "izin berproduksi"


def _single_route(query: str, *, conversation_context: str = "") -> RoutingDecision:
    """Classify *query* and select the smallest required capability set.

    The current query is classified first. Prior conversation context is used
    only to resolve a genuinely incomplete or anaphoric request (no subject and
    no explicit capability pattern); it is never concatenated into an otherwise
    complete route, so a stale KSMI/document topic cannot override an explicit
    new request.
    """
    if len(query) > 4096:
        return RoutingDecision(
            QueryClassifier().classify(query),
            ("Entity Resolver", "Schema Inspector", "Table Lister"),
            (),
            (),
        )
    normalized = re.sub(r"\s+", " ", query.strip().lower())
    classification = QueryClassifier().classify(normalized)
    if _needs_conversation_context(normalized, classification) and (
        conversation_context.strip()
    ):
        # Current query first so its explicit entities/years win the
        # classifier's first-match extraction; context only supplies the
        # missing subject.
        combined = re.sub(
            r"\s+", " ", f"{query} {conversation_context}".strip().lower()
        )
        combined_classification = QueryClassifier().classify(combined)
        # Context may supply a missing subject but must not import mandatory
        # domain knowledge (KSMI) the current query never asked for.
        if not (
            combined_classification.query_type == QueryType.KSMI
            and classification.query_type != QueryType.KSMI
        ):
            normalized = combined
            classification = combined_classification
    visualization = _visualization_requested(query)

    if classification.query_type == QueryType.KSMI:
        level = _explicit_ksmi_level(normalized)
        is_transition = bool(
            re.search(r"\b(?:transisi|transition|berpindah|pindah)\b", normalized)
            or re.search(r"\b(?:ke|menjadi|to)\s+(?:e[0-8]|x[0-6]|a[12])\b", normalized)
        )
        if is_transition and level:
            tools = ["Knowledge Traversal"]
            if _KSMI_RECORD_TERMS.search(normalized):
                tools.append("SQL Executor")
            return RoutingDecision(
                classification,
                tuple(tools),
                ("ksmi_reasoning",),
                (KnowledgeRequest("transition", level),),
                visualization=visualization,
            )

        if re.search(r"\b(?:groovy|pse|izin\s+berproduksi)\b", normalized):
            if "groovy" in normalized and re.search(
                r"\b(?:isi|laporan|report|kendala|narasi|content)\b", normalized
            ):
                return RoutingDecision(
                    classification,
                    ("Semantic Search", "SQL Executor"),
                    ("project_narrative_analysis",),
                    (),
                    visualization=visualization,
                )
            tools = ["Knowledge Traversal"]
            if _KSMI_RECORD_TERMS.search(normalized):
                tools.append("SQL Executor")
            return RoutingDecision(
                classification,
                tuple(tools),
                ("ksmi_reasoning",),
                (KnowledgeRequest("document", _ksmi_entity(normalized)),),
                visualization=visualization,
            )

        if re.search(r"\b(?:formula|formulasi|rumus|perhitungan)\b", normalized):
            topic = "formula"
        elif re.search(
            r"\b(?:hierarki|hierarchy|klasifikasi|classification)\b", normalized
        ):
            topic = "hierarchy"
        else:
            topic = "level" if level else "definition"
        knowledge = (
            [KnowledgeRequest(topic, level)] if level else [KnowledgeRequest(topic)]
        )
        tools = ["Knowledge Traversal"]
        if _KSMI_RECORD_TERMS.search(normalized) and not is_transition:
            tools.append("SQL Executor")
        return RoutingDecision(
            classification,
            tuple(tools),
            ("ksmi_reasoning",),
            tuple(knowledge),
            visualization=visualization,
        )

    if (classification.suggested_table or "").endswith("_timeseries"):
        return RoutingDecision(
            classification,
            ("Timeseries Column Guide", "SQL Executor"),
            ("resource_sql",),
            (),
            visualization=visualization,
        )
    if classification.query_type == QueryType.SIMPLE_FACTUAL:
        return RoutingDecision(
            classification,
            ("Simple Data Query",),
            ("resource_sql",),
            (),
            visualization=visualization,
        )
    if classification.query_type == QueryType.CONCEPTUAL:
        return RoutingDecision(
            classification,
            ("Semantic Search", "SQL Executor"),
            ("project_narrative_analysis",),
            (),
            visualization=visualization,
        )
    if classification.query_type == QueryType.SPATIAL:
        return RoutingDecision(
            classification,
            ("Spatial Resolver", "SQL Executor"),
            ("spatial_analysis",),
            (),
            visualization=visualization,
        )
    if classification.query_type == QueryType.DOCUMENT:
        return RoutingDecision(
            classification,
            ("Document Search", "Document Reader", "Document Aggregator"),
            ("document_evidence",),
            (),
            visualization=visualization,
        )
    if classification.query_type == QueryType.YEAR_TRANSITION:
        return RoutingDecision(
            classification,
            ("SQL Executor", "Resources Column Guide", "Uncertainty Resolver"),
            ("resource_sql",),
            (),
            visualization=visualization,
        )
    if classification.query_type == QueryType.COMPLEX_FACTUAL:
        return RoutingDecision(
            classification,
            (
                "SQL Executor",
                "Entity Resolver",
                "Schema Inspector",
                "Resources Column Guide",
                "Uncertainty Resolver",
            ),
            ("resource_sql",),
            (),
            visualization=visualization,
        )
    return RoutingDecision(
        classification,
        ("Entity Resolver", "Schema Inspector", "Table Lister"),
        (),
        (),
        visualization=visualization,
    )


_DOC_FOLLOW_UP = re.compile(
    r"\b(?:pengecualian|lampiran|pasal|halaman|exceptions?|annex|appendix|clause|page)(?:nya)?\b",
    re.I,
)
_AS_OF = re.compile(
    r"\b(?:as[_ ]of|per|berlaku(?: pada| sejak)?)\s*[:=]?\s*(\d{4}-\d\d-\d\d)\b", re.I
)


def route_query(
    query: str, *, conversation_context: str = "", previous: RoutePlan | None = None
) -> RoutingDecision:
    """Compose explicit tasks. Prior reads supply references, never evidence."""
    from esdc.chat.skills import discover_skills, skill_matches_query
    from esdc.chat.tool_registry import display_tool_name
    from esdc.configs import Config
    from esdc.corpus.citations import mask_letter_numbers

    if len(query) > 4096:
        return _single_route(query)
    options = Config.get_iris_config()
    catalog = {s.name: s for s in discover_skills()}
    strategic = skill_matches_query(catalog["strategic_analysis"], query)
    if not options["composite_routing"]:
        legacy = _single_route(query, conversation_context=conversation_context)
        if (
            strategic
            and legacy.classification.query_type.name
            in catalog["strategic_analysis"].query_types
        ):
            return replace(
                legacy, skill_names=(*legacy.skill_names, "strategic_analysis")
            )
        return legacy

    text = " ".join(query.lower().split())
    if options["document_navigation"] and "/" in text:
        text = mask_letter_numbers(text)
    as_of = None
    if match := _AS_OF.search(text):
        with contextlib.suppress(ValueError):
            as_of = date.fromisoformat(match[1]).isoformat()
        text = _AS_OF.sub("", text)
    # WAP followed by a year is a reporting filter, unless asking about policy.
    wap_year = re.search(r"\bwap\s+(20\d\d)\b", text)
    if not re.search(r"\b(?:aturan|syarat|batas|definisi|durasi|ksmi)\b", text):
        text = re.sub(r"\bwap\s+(?=20\d\d\b)", "tahun ", text)
    current = QueryClassifier().classify(text)
    # A prior request can supply the subject for another search. Only an
    # observed read can supply the ID and version for direct navigation.
    doc_ref = bool(
        (
            (_DOC_FOLLOW_UP.search(text) and current.query_type == QueryType.AMBIGUOUS)
            or re.search(r"\b(?:surat|dokumen) (?:itu|tadi|tersebut)\b", text)
        )
        and (
            (
                previous
                and (previous.doc_id or "document_evidence" in previous.skill_names)
            )
            or (
                not previous
                and re.search(
                    r"\b(?:surat|dokumen|documents?|letters?)\b",
                    conversation_context[-2000:],
                    re.I,
                )
            )
        )
    )
    follow = doc_ref or _needs_conversation_context(text, current)
    base = _single_route(
        text, conversation_context="" if doc_ref else conversation_context
    )
    classification = base.classification
    kind = classification.query_type
    tasks = dict.fromkeys(base.skill_names, kind.name)
    tools = list(base.allowed_tools)
    history = bool(
        re.search(r"\b(?:pod|proyek|project)\b", text)
        and re.search(
            r"\b(?:direvisi|revisi|revised|revisions?|riwayat|history|menggantikan|berlaku)\b",
            query,
            re.I,
        )
    )
    document = (
        doc_ref
        or kind == QueryType.DOCUMENT
        or bool(
            re.search(
                r"\b(?:surat|letters?|documents?|dokumen|notulen|berita acara)\b", text
            )
            and (
                history
                or not base.required_knowledge
                or re.search(
                    r"\b(?:baca|kutip|tunjukkan|cari|halaman|isi surat)\b", text
                )
            )
        )
    )
    compare = bool(
        (document or history)
        and re.search(
            r"\b(?:realisasi|actuals?|cadangan|reserves?|data proyek|project data|"
            r"produksi|production)\b",
            text,
        )
    )
    if history or document or strategic:
        if not base.required_knowledge:
            tasks, tools = {}, []
        if history or compare:
            tasks["entity_history"] = "COMPLEX_FACTUAL"
            tools.extend(["Entity Knowledge Explorer", "SQL Executor"])
        if document:
            tasks["document_evidence"] = "DOCUMENT"
            tools.extend(catalog["document_evidence"].tools)
        if compare or strategic:
            tasks["resource_sql"] = "COMPLEX_FACTUAL"
            tools.extend(["SQL Executor", "Schema Inspector"])
        if strategic:
            tasks["strategic_analysis"] = "COMPLEX_FACTUAL"
            tools.append("strategic_analysis_data")
        primary = QueryType[next(iter(tasks.values()))]
        if primary != kind:
            classification = replace(
                classification,
                query_type=primary,
                suggested_table=None,
                suggested_columns=[],
                reason="Explicit task in current request",
            )
    if base.required_knowledge and re.search(
        r"\b(?:remarks?|narasi proyek|isi groovy)\b", text
    ):
        tasks["project_narrative_analysis"] = "CONCEPTUAL"
        tools.extend(catalog["project_narrative_analysis"].tools)

    evidence = [item for name in tasks for item in catalog[name].required_evidence]
    if history:
        evidence.append("revision")
        if document and compare and re.search(r"\b(?:halaman|pages?)\b", text):
            evidence.append("revision_pages")
    if compare and re.search(r"\b(?:realisasi|actuals?)\b", text):
        evidence.append("actuals")
    if document and re.search(
        r"\b(?:(?:berapa(?: banyak)?|jumlah|hitung|how many|count|semua|all) "
        r"(?:dokumen|surat|documents?|letters?)|dokumen (?:apa|mana) saja)\b",
        text,
    ):
        evidence[evidence.index("document_read")] = "document_count"
    if base.required_knowledge and "SQL Executor" in tools:
        evidence.append("records")
    deferred = (
        []
        if base.required_knowledge
        else ["Entity Resolver", "Schema Inspector", "Table Lister"]
    )
    if "resource_sql" in tasks and not base.required_knowledge:
        deferred.extend(
            ["SQL Executor", "Entity Knowledge Explorer", "Semantic Search"]
        )
    doc_id = previous.doc_id if doc_ref and previous else None
    if document and options["document_navigation"]:
        (tools if doc_id else deferred).extend(map(display_tool_name, NAVIGATION_TOOLS))
    entities = classification.detected_entities
    year = wap_year[1] if wap_year else entities.get("report_year")
    if wap_year:
        classification = replace(
            classification, detected_entities={**entities, "report_year": year}
        )
    prior = previous if follow else None
    return RoutePlan(
        classification,
        tuple(dict.fromkeys(tools)),
        tuple(tasks),
        base.required_knowledge,
        base.visualization,
        tuple(tasks.items()),
        tuple(n for n in deferred if n not in tools),
        tuple(dict.fromkeys(evidence)),
        selected_identity=prior.selected_identity if prior else None,
        as_of=as_of or (prior.as_of if prior else None),
        report_year=int(year) if year else (prior.report_year if prior else None),
        doc_id=doc_id,
        follow_up=follow,
        well_count=bool(re.search(r"\b(?:sumur|wells?)\b", text)),
        document_version=prior.document_version if prior and doc_id else None,
        location=prior.location if prior and doc_id else None,
    )


def get_tools_for_classification(classification: QueryClassification) -> list[str]:
    """Return a static minimal route for legacy classification callers."""
    routes: dict[QueryType, list[str]] = {
        QueryType.SIMPLE_FACTUAL: ["Simple Data Query"],
        QueryType.COMPLEX_FACTUAL: [
            "SQL Executor",
            "Entity Resolver",
            "Schema Inspector",
            "Resources Column Guide",
            "Uncertainty Resolver",
        ],
        QueryType.CONCEPTUAL: ["Semantic Search", "SQL Executor"],
        QueryType.SPATIAL: ["Spatial Resolver", "SQL Executor"],
        QueryType.YEAR_TRANSITION: [
            "SQL Executor",
            "Resources Column Guide",
            "Uncertainty Resolver",
        ],
        QueryType.DOCUMENT: [
            "Document Search",
            "Document Reader",
            "Document Aggregator",
        ],
        QueryType.KSMI: ["Knowledge Traversal"],
        QueryType.AMBIGUOUS: ["Entity Resolver", "Schema Inspector", "Table Lister"],
    }
    return list(routes[classification.query_type])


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
            lines.append("Use simple_data_query for supported aggregates.")
        lines.append("On failure, verify with newly available tools before retrying.")
        lines.append("- DO NOT call entity_resolver")
        lines.append("- DO NOT call get_recommended_table")
        lines.append("- DO NOT call get_resources_columns")
        lines.append("- Use suggested table and columns above")
        lines.append("- Default: report_year = MAX, uncert_level = '2. Middle Value'")

    elif classification.query_type == QueryType.YEAR_TRANSITION:
        lines.append("**This is a year-over-year transition/comparison query.**")
        lines.append("- Write ONE SQL query using CASE WHEN or conditional aggregation")
        lines.append(
            "- Compare both years in a single query (avoid sequential queries)"
        )
        if (classification.suggested_table or "").endswith("_timeseries"):
            lines.append(
                "Check Timeseries Column Guide; compare forecast `year` in one WAP."
            )
        else:
            lines.append(
                "- Use `report_year IN (year1, year2)` with GROUP BY report_year; "
                "match the same project_id."
            )
        lines.append("- DO NOT query one year then another — combine them")

    elif classification.query_type == QueryType.CONCEPTUAL:
        lines.append("**This is a conceptual query about issues/problems.**")
        lines.append("1. Call semantic_search(query, filters) FIRST")
        lines.append("2. WAIT for results")
        lines.append("3. Verify returned project_ids with sql_executor.")
        lines.append("Disclose fallback_to_fts when semantic retrieval is unavailable.")

    elif classification.query_type == QueryType.SPATIAL:
        lines.append("**This is a spatial query.**")
        lines.append("1. Call spatial_resolver(query_type, target, radius_km)")
        lines.append("Include wk_name when a working area is specified.")
        lines.append("2. WAIT for results")
        lines.append("3. Use returned entity IDs in sql_executor")

    elif classification.query_type == QueryType.COMPLEX_FACTUAL:
        lines.append("**Entity resolution may be needed.**")
        lines.append(
            "- If auto-resolved entities above are sufficient → write SQL directly"
        )
        lines.append("- If entities are unclear use the bound identity lookup first")

    elif classification.query_type == QueryType.DOCUMENT:
        lines.append("**This is a document query (surat/MoM/berita acara).**")
        lines.append("- For excerpts call document_search with query and filters.")
        lines.append("- DO NOT call entity_resolver — it cannot find documents")
        lines.append(
            "- Use document_reader(doc_id) for full text; page with offset=next_offset."
        )
        lines.append("- If no results: disclose the filters and lack of matches")
        lines.append(
            "- For 'berapa dokumen / dokumen apa saja / dokumen mana saja': "
            "call document_aggregator, NOT document_search (which returns "
            "only the top few)"
        )
        lines.append(
            "- document_aggregator returns an exact `count` plus separate "
            "`semantic_candidates`; report the count as the answer and the "
            "candidates as related documents, never summed"
        )

    lines.append("")
    lines.append(f"*Reason: {classification.reason}*")

    return "\n".join(lines)
