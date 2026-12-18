"""Validate reported measurements against a resolved identifier and WAP."""

import json
import math
import re
from typing import Any

import duckdb

_ACTUAL = re.compile(r"(?:^|_)(actuals?|realisasi|real|realization)(?:_|$)")
_IDS = {"pod_id", "project_id"}
_DATES = {"report_year", "reported_date", "wap"}
_MONITORING = {"pod_monitoring", "pod_monitoring_api", "monitoring"}


def _monitoring_source(table: dict) -> bool:
    """Allow only monitoring rows and a registry join on their internal key."""
    if table["type"] == "BASE_TABLE":
        return (
            not table.get("column_name_alias")
            and table["table_name"].casefold() in _MONITORING
        )
    if table["type"] != "JOIN" or table["join_type"] != "INNER":
        return False
    sides = (table["left"], table["right"])
    if any(t["type"] != "BASE_TABLE" or t.get("column_name_alias") for t in sides):
        return False
    tables = {t["table_name"].casefold() for t in sides}
    if not tables & _MONITORING or not tables & {"pod_project", "m_pod"}:
        return False
    if table.get("using_columns"):
        return [k.casefold() for k in table["using_columns"]] == ["pod_id_seq"]
    condition = table.get("condition", {})
    if condition.get("type") != "COMPARE_EQUAL":
        return False
    keys = {
        tuple(k.casefold() for k in condition[side]["column_names"])
        for side in ("left", "right")
    }
    return keys == {
        ((t.get("alias") or t["table_name"]).casefold(), "pod_id_seq") for t in sides
    }


def _column(node: dict) -> str:
    if node.get("class") == "COLUMN_REF":
        return node["column_names"][-1].casefold()
    if (
        node.get("function_name") == "year"
        and len(node.get("children", [])) == 1
        and _column(node["children"][0]) == "reported_date"
    ):
        return "report_year"
    return ""


def _equalities(node: dict) -> dict:
    """Only unconditional equalities can stand in for a missing output column."""
    if node.get("type") == "CONJUNCTION_AND":
        return {k: v for c in node["children"] for k, v in _equalities(c).items()}
    if node.get("type") == "COMPARE_EQUAL":
        left, right = node["left"], node["right"]
        if left.get("class") == "CONSTANT":
            left, right = right, left
        if right.get("class") == "CONSTANT":
            return {_column(left): right["value"].get("value")}
    return {}


def _rows(data: dict, text: str) -> list[dict]:
    if data:
        rows = data.get("rows", data.get("results", []))
        if not isinstance(rows, list):
            return []
        return [r for r in rows if isinstance(r, dict)]
    lines = text.splitlines()
    if len(lines) < 3:
        return []
    headers = [s.strip() for s in lines[0].split("|")]
    if len(set(headers)) != len(headers):
        return []
    return [
        dict(zip(headers, map(str.strip, values), strict=True))
        for line in lines[2:]
        if len(values := line.split("|")) == len(headers)
        and not line.startswith(("(", "..."))
    ]


def measured_actuals(
    data: dict[str, Any],
    text: str,
    query: str,
    identity: str | None,
    year: int | None,
    *,
    wells: bool = False,
) -> bool:
    """Require raw measurements, never a target, computed alias or missing value.

    A year or ID merely appearing somewhere in the SQL is insufficient. Match
    the actual row, or a direct equality in the same SELECT. Unrecognized
    projections require a narrower query before drawing a conclusion.
    """
    if not identity or not query or len(query) > 65536:
        return False
    try:
        with duckdb.default_connection().cursor() as parser:
            row = parser.execute(
                "SELECT json_serialize_sql(?, skip_empty:=true, skip_null:=true)",
                [query],
            ).fetchone()
        if not row:
            return False
        (statement,) = json.loads(row[0])["statements"]
        node = statement["node"]
        if node["type"] != "SELECT_NODE" or node.get("cte_map"):
            return False
        if not _monitoring_source(node["from_table"]):
            return False
        columns = {}
        for expr in node["select_list"]:
            key = _column(expr)
            label = (expr.get("alias") or key).casefold()
            if label in columns or expr.get("class") == "STAR":
                return False
            columns[label] = key
        filters = _equalities(node.get("where_clause", {}))
        for result in _rows(data, text):
            fields = {
                **filters,
                **{columns.get(k.casefold(), ""): v for k, v in result.items()},
            }
            if not any(str(fields.get(k)) == identity for k in _IDS):
                continue
            periods = [
                str(fields[k])[:4] if k == "reported_date" else str(fields[k])
                for k in _DATES
                if k in fields
            ]
            if year and (not periods or any(p != str(year) for p in periods)):
                continue
            for name, value in result.items():
                key = columns.get(name.casefold(), "")
                if wells and key not in {"well_total_real", "actual_wells"}:
                    continue
                if _ACTUAL.search(key):
                    try:
                        if math.isfinite(float(str(value))):
                            return True
                    except ValueError:
                        continue
    except (
        duckdb.Error,
        AttributeError,
        LookupError,
        TypeError,
        ValueError,
        RecursionError,
    ):
        return False
    return False
