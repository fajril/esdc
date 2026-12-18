"""KSMI domain knowledge graph manager using LadybugDB.

Provides three query modes:
1. find(query) — BM25 FTS search for entity resolution (replaces buggy string matching)
2. traverse(entity_code, rel_type) — Cypher relationship traversal
3. query(cypher) — Raw Cypher for complex queries

Wraps an in-memory LadybugDB instance loaded from ksmi_schema.yaml.
Lazy-initializes on first access. Thread-safe via module-level singleton.
"""

from __future__ import annotations

import logging
import re
import threading
from typing import Any

from esdc.chat.domain_knowledge.ksmi_graph_builder import KSMI_INDEXES, KSMIGraphBuilder

logger = logging.getLogger(__name__)


class KSMIGraphManager:
    """Manage KSMI knowledge graph queries via LadybugDB.

    Wraps an in-memory LadybugDB instance loaded from ksmi_schema.yaml.
    Lazy-initializes on first access. Uses module-level singleton pattern.
    """

    _instance: KSMIGraphManager | None = None
    _builder: KSMIGraphBuilder
    _initialized: bool
    _lock: threading.Lock = threading.Lock()

    def __new__(cls) -> KSMIGraphManager:
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._builder = KSMIGraphBuilder()
                cls._instance._initialized = False
            return cls._instance

    def _ensure_initialized(self) -> None:
        with KSMIGraphManager._lock:
            if not self._initialized:
                try:
                    self._builder.build_from_yaml()
                    self._initialized = True
                    logger.info("[KSMI-KG] graph_initialized_successfully")
                except Exception as e:
                    logger.error("[KSMI-KG] initialization_failed | error=%s", e)
                    raise

    def _execute_cypher(
        self, cypher: str, parameters: dict[str, Any] | None = None
    ) -> list[list[Any]]:
        """Execute a Cypher query and return result rows.

        Wraps LadybugDB's result iteration API which differs from
        the type stubs (uses has_next/get_next at runtime).
        """
        result = self._builder.conn.execute(cypher, parameters)
        rows: list[list[Any]] = []
        while result.has_next():  # type: ignore[union-attr]
            rows.append(result.get_next())  # type: ignore[union-attr]
        return rows

    @property
    def conn(self) -> Any:
        self._ensure_initialized()
        return self._builder.conn

    @property
    def is_available(self) -> bool:
        return self._initialized and self._builder.is_built

    def find(
        self, query: str, top_k: int = 5, table: str = "KSMIEntity"
    ) -> list[dict[str, Any]]:
        """Find entities using BM25 full-text search.

        Native FTS uses the Indonesian stemmer. Offline BM25 searches
        literal words in the same table-specific properties.

        Args:
            query: Search string (e.g., "reserves", "cadangan", "E0")
            top_k: Maximum number of results to return
            table: Table to search (KSMIEntity, ProjectLevel, VolumeType,
                    VolumeSubstance, KSMIFrameworkNode)

        Returns:
            List of dicts with node properties and relevance scores.
        """
        self._ensure_initialized()
        try:
            return self._builder.search.find(table, query, top_k)
        except Exception as e:
            logger.warning("[KSMI-KG] find_error | error=%s", type(e).__name__)
            return []

    def find_all(self, query: str, top_k: int = 3) -> list[dict[str, Any]]:
        """Search across all tables and merge results by score.

        Args:
            query: Search string
            top_k: Max results per table

        Returns:
            Merged and deduplicated results sorted by score descending.
        """
        all_results: list[dict[str, Any]] = []
        seen_codes: set[str] = set()
        for table in KSMI_INDEXES:
            results = self.find(query, top_k=top_k, table=table)
            for r in results:
                code = r.get("code", "")
                if code not in seen_codes:
                    seen_codes.add(code)
                    r["source_table"] = table
                    all_results.append(r)
        all_results.sort(key=lambda x: x.get("score", 0), reverse=True)
        return all_results

    def traverse(self, entity_code: str, rel_type: str) -> list[dict[str, Any]]:
        """Traverse relationships from an entity.

        Args:
            entity_code: Code of the source entity (e.g., "E0", "Reserves")
            rel_type: Relationship type (e.g., "CLASSIFIED_AS",
                      "REPORTED_AS", "CAN_TRANSITION_TO")

        Returns:
            List of target node properties.
        """
        return self._traverse(entity_code, rel_type, reverse=False)

    def traverse_reverse(self, entity_code: str, rel_type: str) -> list[dict[str, Any]]:
        """Traverse reverse relationships (incoming edges).

        Args:
            entity_code: Code of the target entity
            rel_type: Relationship type (traversed backwards)

        Returns:
            List of source node properties.
        """
        return self._traverse(entity_code, rel_type, reverse=True)

    def _traverse(
        self, entity_code: str, rel_type: str, *, reverse: bool
    ) -> list[dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", rel_type):
            return []
        self._ensure_initialized()
        edge = f"<-[:{rel_type}]-" if reverse else f"-[:{rel_type}]->"
        cypher = (
            f"MATCH (e {{code: $code}}){edge}(other) "
            "RETURN other.code, other.name, label(other)"
        )
        try:
            raw_rows = self._execute_cypher(cypher, {"code": entity_code})
            return [
                {"code": row[0], "name": row[1], "type": row[2]} for row in raw_rows
            ]
        except Exception as e:
            logger.warning("[KSMI-KG] traverse_error | error=%s", type(e).__name__)
            return []

    def query(self, cypher: str) -> list[dict[str, Any]]:
        """Execute arbitrary Cypher query on KSMI graph.

        Args:
            cypher: Cypher query string (must start with MATCH)

        Returns:
            List of result rows as dicts with string keys.
        """
        self._ensure_initialized()
        if not cypher.strip().upper().startswith("MATCH"):
            logger.warning("[KSMI-KG] query_rejected | non-MATCH cypher")
            return []
        try:
            raw_rows = self._execute_cypher(cypher)
            rows: list[dict[str, Any]] = []
            for row in raw_rows:
                row_dict = {str(i): v for i, v in enumerate(row)}
                rows.append(row_dict)
            return rows
        except Exception as e:
            logger.warning("[KSMI-KG] query_error | error=%s", type(e).__name__)
            return []

    def find_levels(self, project_class: str | None = None) -> list[dict[str, Any]]:
        """Find project levels, optionally filtered by classification.

        Args:
            project_class: Filter by classification code
                          (e.g., "Reserves & GRR").
                          If None, returns all levels.

        Returns:
            List of project level properties.
        """
        self._ensure_initialized()
        cypher = "MATCH (l:ProjectLevel)"
        if project_class:
            cypher += " WHERE l.project_classification CONTAINS $project_class"
        cypher += (
            " RETURN l.code, l.name, l.is_pod_approved,"
            " l.is_pse_approved, l.project_classification"
        )
        try:
            raw_rows = self._execute_cypher(
                cypher, {"project_class": project_class} if project_class else None
            )
            return [
                {
                    "code": row[0],
                    "name": row[1],
                    "is_pod_approved": row[2],
                    "is_pse_approved": row[3],
                    "project_classification": row[4],
                }
                for row in raw_rows
            ]
        except Exception as e:
            logger.warning("[KSMI-KG] find_levels_error | error=%s", type(e).__name__)
            return []

    def get_transitions(self, from_level: str | None = None) -> list[dict[str, Any]]:
        """Get level transition rules.

        Args:
            from_level: Source level code (e.g., "E0"). If None, returns all.

        Returns:
            List of transition dicts with from, to, condition, rule_note.
        """
        self._ensure_initialized()
        cypher = "MATCH (from:ProjectLevel)-[r:CAN_TRANSITION_TO]->(to:ProjectLevel)"
        if from_level:
            cypher += " WHERE from.code = $code"
        cypher += " RETURN from.code, to.code, r.condition, r.rule_note"
        try:
            raw_rows = self._execute_cypher(
                cypher, {"code": from_level} if from_level else None
            )
            return [
                {
                    "from": row[0],
                    "to": row[1],
                    "condition": row[2],
                    "rule_note": row[3],
                }
                for row in raw_rows
            ]
        except Exception as e:
            logger.warning(
                "[KSMI-KG] get_transitions_error | error=%s", type(e).__name__
            )
            return []

    def format_reachability(self, highlight: str | None = None) -> str:
        """Format reachability matrix as compact markdown.

        Reads CAN_TRANSITION_TO edges from the graph and renders a
        level-by-level table of allowed targets. Optionally highlights
        one source level with a marker for visual focus.

        A1 and A2 (Abandoned absorbing states) are always included even
        if they are not stored as ProjectLevel nodes in the graph.

        Args:
            highlight: Optional level code to mark (e.g., "E3").

        Returns:
            Formatted string covering all 18 levels (E0-E8, X0-X6, A1, A2).
        """
        self._ensure_initialized()
        transitions = self.get_transitions()

        from collections import defaultdict

        matrix: dict[str, set[str]] = defaultdict(set)
        for t in transitions:
            matrix[t["from"]].add(t["to"])

        for absorbing in ("A1", "A2"):
            if absorbing not in matrix:
                matrix[absorbing].add(absorbing)

        def sort_key(code: str) -> tuple[int, int]:
            if code.startswith("E"):
                return (0, int(code[1:]))
            if code.startswith("X"):
                return (1, int(code[1:]))
            return (2, int(code[1:]))

        lines = ["## Reachability Matrix (Level → Allowed Targets)", ""]
        for code in sorted(matrix.keys(), key=sort_key):
            targets = sorted(matrix[code], key=sort_key)
            prefix = ">>>" if code == highlight else "   "
            lines.append(f"{prefix} {code} → {', '.join(targets)}")
        return "\n".join(lines)

    def close(self) -> None:
        with KSMIGraphManager._lock:
            if self._initialized:
                self._builder.close()
                self._initialized = False
