"""Read-only projections of the registered RE5 inter-WAP checks."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb

from esdc.validate import rule_re5 as rules
from esdc.validate import rule_re5_helpers as helpers
from esdc.validate.rule_re5_helpers import SALES_COLUMNS, ProjectLevel
from esdc.validate.rules import TOLERANCE, Violation

HISTORY_RULES = tuple(getattr(rules, f"RE5{i:03d}") for i in range(3, 24))
RULE_VERSION = hashlib.sha256(
    Path(rules.__file__).read_bytes()
    + Path(helpers.__file__).read_bytes()
    + str(TOLERANCE).encode()
).hexdigest()[:12]


@dataclass(frozen=True)
class RuleDifference:
    rule_id: str
    origin: str
    previous_years: int
    year_scope: str
    groovy: bool | None
    no_production: bool
    allowed: tuple[str, ...]
    re5_only: tuple[str, ...]
    matrix_only: tuple[str, ...]
    reason: str
    wap_id: str
    max_wap: int | None
    groovy_max_wap: int | None
    document_rules: tuple[str, ...]
    matrix_source: str
    source: str = f"rule_re5.py + rule_re5_helpers.py @{RULE_VERSION}"
    checks_producing_license: bool = False
    checks_pse: bool = False

    @property
    def comparison(self) -> str:
        if not self.allowed:
            return "conditional"
        if self.re5_only and self.matrix_only:
            return "different"
        if self.re5_only:
            return "RE5 broader"
        if self.matrix_only:
            return "matrix broader"
        return "same targets"


def differences(
    matrix: Mapping[str, Iterable[str]],
    wap: Mapping[str, dict],
    documents: list[dict],
    version: str,
) -> tuple[RuleDifference, ...]:
    """Compare only unconditional lists. Conditional implications are separate."""
    rows = []
    for rule in HISTORY_RULES:
        years, groovy, production = 1, None, False
        allowed = ()
        scope = "project_level_previous"
        if issubclass(rule, rules.RE5TransitionRule):
            origin = ProjectLevel(rule.previous_level).name
            allowed = tuple(ProjectLevel(level).name for level in rule.allowed_levels)
        elif issubclass(rule, rules.RE5MultiYearTransitionRule):
            origin = ProjectLevel(rule.previous_levels[0]).name
            years, groovy, production = (
                rule.n_years,
                rule.groovy_condition,
                rule.no_production,
            )
        elif rule is rules.RE5018:
            origin, years = "X1", 2
        elif rule is rules.RE5013:
            origin, groovy = "E7", True
        else:
            origin = rule.previous_level.name
            groovy, production = rule.groovy_value, rule.require_no_production
        if years > 1:
            scope = f"t-1 … t-{years}, same project_id/uncert_level"
        elif production:
            scope += " + t-1, same project_id/uncert_level"
        constraint = wap[origin]
        rows.append(
            RuleDifference(
                rule.rule_id,
                origin,
                years,
                scope,
                groovy,
                production,
                allowed,
                tuple(sorted(set(allowed) - set(matrix[origin]))),
                tuple(sorted(set(matrix[origin]) - set(allowed))) if allowed else (),
                rule.description,
                constraint["id"],
                constraint["max_wap"],
                constraint.get("groovy_max_wap", constraint["max_wap"]),
                tuple(doc["id"] for doc in documents if origin in doc["from_levels"]),
                f"ksmi_schema.yaml:LevelTransitionRules ({version})",
            )
        )
    return tuple(rows)


def _level(value: str | None) -> str | None:
    if value is None:
        return None
    if value in ProjectLevel.__members__:
        return ProjectLevel[value].value
    return ProjectLevel(value).value


def validate_history(records: Iterable[Mapping[str, Any]]) -> list[Violation]:
    """Run RE5003–RE5023 against supplied project_resources rows only.

    Short codes and full SQL labels are accepted. An omitted previous level
    can be inferred from the immediately preceding WAP; explicit NULL stays
    NULL. Supply cumulative sales for production checks: as in SQL, missing
    components count as zero. No findings do not establish direct permission.
    """
    rows = list(records)
    if not rows:
        return []
    levels = {}
    for row in rows:
        key = (str(row["project_id"]), int(row["report_year"]))
        level = _level(row["project_level"])
        if levels.setdefault(key, level) != level:
            raise ValueError(f"Conflicting project levels at {key} (KSMI-R01)")
    values = []
    for row in rows:
        project, year = str(row["project_id"]), int(row["report_year"])
        previous = row.get("project_level_previous", levels.get((project, year - 1)))
        values.append(
            (
                project,
                year,
                row.get("project_name"),
                row.get("wk_name"),
                row.get("field_name"),
                row.get("uncert_level", ""),
                levels[project, year],
                _level(previous),
                row.get("groovy_isactive"),
                *(row.get(name) for name in SALES_COLUMNS),
            )
        )
    sales = ", ".join(f"{column} DOUBLE" for column in SALES_COLUMNS)
    with duckdb.connect(":memory:") as conn:
        conn.execute(f"""CREATE TABLE project_resources(
            project_id VARCHAR, report_year INTEGER, project_name VARCHAR,
            wk_name VARCHAR, field_name VARCHAR, uncert_level VARCHAR,
            project_level VARCHAR, project_level_previous VARCHAR,
            groovy_isactive BOOLEAN, {sales})""")
        placeholders = ", ".join("?" for _ in values[0])
        conn.executemany(
            f"INSERT INTO project_resources VALUES ({placeholders})", values
        )
        return [finding for rule in HISTORY_RULES for finding in rule().check(conn)]
