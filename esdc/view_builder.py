"""SQL view construction for dataset selection."""

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from esdc.selection import TableName


class DetailLevel(str, Enum):
    """Detail level for view queries.

    Determines which columns to include based on user's information needs:
    - RESERVES: Reserve-related volume columns (res_oc, res_oil, res_an, etc.)
    - RESOURCES: Resource-related volume columns (rec_oc, rec_oil, rec_an, etc.)
    - RESOURCES_RISKED: Risked prospective resources
    - INPLACE: In-place volume columns
    - CUMPROD: Cumulative production columns
    - RATE: Production rate columns
    - ALL: All available columns
    """

    RESERVES = "reserves"
    RESOURCES = "resources"
    RESOURCES_RISKED = "resources_risked"
    INPLACE = "inplace"
    CUMPROD = "cumprod"
    RATE = "rate"
    ALL = "all"


VALID_DETAILS = {d.value for d in DetailLevel}


@dataclass
class ViewColumn:
    """Column definition for a view.

    Attributes:
        name: Column name as exposed in the view
        alias: Optional alias for display purposes
    """

    name: str
    alias: str | None = None

    def to_sql(self) -> str:
        """Generate SQL expression for this column.

        Returns:
            SQL column expression with optional alias
        """
        if self.alias:
            return f"{self.name} AS '{self.alias}'"
        return self.name


@dataclass
class ViewDefinition:
    """Definition of a database view.

    Attributes:
        table_name: Source table for the view
        default_where_column: Default column for WHERE conditions
        mandatory_columns: Columns that must always be included
        order_by: Columns to order by
    """

    table_name: str
    default_where_column: str | None = None
    mandatory_columns: list[str] = field(default_factory=list)
    order_by: list[str] = field(default_factory=list)


VIEW_DEFINITIONS: dict[TableName, ViewDefinition] = {
    TableName.PROJECT_RESOURCES: ViewDefinition(
        table_name="project_resources",
        default_where_column="project_name",
        mandatory_columns=[
            "report_year",
            "project_name",
            "field_name",
            "wk_name",
            "project_level",
            "uncert_level",
        ],
        order_by=[
            "report_year",
            "project_stage",
            "project_class",
            "project_level",
            "wk_name",
            "field_name",
            "project_name",
            "uncert_level",
        ],
    ),
    TableName.FIELD_RESOURCES: ViewDefinition(
        table_name="field_resources",
        default_where_column="field_name",
        mandatory_columns=[
            "report_year",
            "field_name",
            "wk_name",
            "project_stage",
            "project_class",
            "uncert_level",
        ],
        order_by=[
            "report_year",
            "wk_name",
            "field_name",
            "project_stage",
            "project_class",
            "project_level",
            "uncert_level",
        ],
    ),
    TableName.WA_RESOURCES: ViewDefinition(
        table_name="wa_resources",
        default_where_column="wk_name",
        mandatory_columns=[
            "report_year",
            "wk_name",
            "project_stage",
            "project_class",
            "uncert_level",
        ],
        order_by=[
            "report_year",
            "wk_name",
            "project_stage",
            "project_class",
            "project_level",
            "uncert_level",
        ],
    ),
    TableName.NKRI_RESOURCES: ViewDefinition(
        table_name="nkri_resources",
        default_where_column=None,
        mandatory_columns=[
            "report_year",
            "project_stage",
            "project_class",
            "uncert_level",
        ],
        order_by=["report_year", "project_stage", "project_class", "uncert_level"],
    ),
}

DETAIL_COLUMNS: dict[str, dict[TableName, list[ViewColumn]]] = {
    "reserves": {
        TableName.PROJECT_RESOURCES: [
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.FIELD_RESOURCES: [
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.WA_RESOURCES: [
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.NKRI_RESOURCES: [
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
    },
    "resources": {
        TableName.PROJECT_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.FIELD_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.WA_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.NKRI_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
    },
    "resources_risked": {
        TableName.PROJECT_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.FIELD_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.WA_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
        TableName.NKRI_RESOURCES: [
            ViewColumn("rec_oc_risked", "resources_mstb"),
            ViewColumn("rec_an_risked", "resources_bscf"),
            ViewColumn("res_oc", "reserves_mstb"),
            ViewColumn("res_an", "reserves_bscf"),
        ],
    },
    "inplace": {
        TableName.PROJECT_RESOURCES: [
            ViewColumn("prj_ioip", "ioip"),
            ViewColumn("prj_igip", "igip"),
        ],
        TableName.FIELD_RESOURCES: [
            ViewColumn("ioip", "ioip"),
            ViewColumn("igip", "igip"),
        ],
        TableName.WA_RESOURCES: [
            ViewColumn("ioip", "ioip"),
            ViewColumn("igip", "igip"),
        ],
        TableName.NKRI_RESOURCES: [
            ViewColumn("ioip", "ioip"),
            ViewColumn("igip", "igip"),
        ],
    },
    "cumprod": {
        TableName.PROJECT_RESOURCES: [
            ViewColumn("cprd_sls_oc", "sales_cumprod_mstb"),
            ViewColumn("cprd_sls_an", "sales_cumprod_bscf"),
            ViewColumn("cprd_grs_oc", "gross_cumprod_mstb"),
            ViewColumn("cprd_grs_an", "gross_cumprod_bscf"),
        ],
        TableName.FIELD_RESOURCES: [
            ViewColumn("cprd_sls_oc", "sales_cumprod_mstb"),
            ViewColumn("cprd_sls_an", "sales_cumprod_bscf"),
            ViewColumn("is_discovered"),
            ViewColumn("ioip", "ioip"),
            ViewColumn("igip", "igip"),
        ],
        TableName.WA_RESOURCES: [
            ViewColumn("cprd_sls_oc", "sales_cumprod_mstb"),
            ViewColumn("cprd_sls_an", "sales_cumprod_bscf"),
            ViewColumn("ioip", "ioip"),
            ViewColumn("igip", "igip"),
        ],
        TableName.NKRI_RESOURCES: [
            ViewColumn("cprd_sls_oc", "sales_cumprod_mstb"),
            ViewColumn("cprd_sls_an", "sales_cumprod_bscf"),
            ViewColumn("is_discovered"),
            ViewColumn("ioip", "ioip"),
            ViewColumn("igip", "igip"),
        ],
    },
    "rate": {
        TableName.PROJECT_RESOURCES: [
            ViewColumn("rate_sls_oc", "sales_rate_mstb"),
            ViewColumn("rate_sls_an", "sales_rate_bscf"),
            ViewColumn("rate_grs_oc", "gross_rate_mstb"),
            ViewColumn("rate_grs_an", "gross_rate_bscf"),
        ],
        TableName.FIELD_RESOURCES: [
            ViewColumn("rate_sls_oc", "sales_rate_mstb"),
            ViewColumn("rate_sls_an", "sales_rate_bscf"),
            ViewColumn("rate_grs_oc", "gross_rate_mstb"),
            ViewColumn("rate_grs_an", "gross_rate_bscf"),
        ],
        TableName.WA_RESOURCES: [
            ViewColumn("rate_sls_oc", "sales_rate_mstb"),
            ViewColumn("rate_sls_an", "sales_rate_bscf"),
            ViewColumn("rate_grs_oc", "gross_rate_mstb"),
            ViewColumn("rate_grs_an", "gross_rate_bscf"),
        ],
        TableName.NKRI_RESOURCES: [
            ViewColumn("rate_sls_oc", "sales_rate_mstb"),
            ViewColumn("rate_sls_an", "sales_rate_bscf"),
            ViewColumn("rate_grs_oc", "gross_rate_mstb"),
            ViewColumn("rate_grs_an", "gross_rate_bscf"),
        ],
    },
}

_LIKE_SPECIAL_CHARS = re.compile(r"([%_\\])")


def _escape_like(value: str) -> str:
    escaped = _LIKE_SPECIAL_CHARS.sub(r"\\\1", value)
    return f"%{escaped}%"


def _escape_like_value(value: str) -> str:
    """Escape LIKE special characters only (no wildcard wrapping)."""
    return _LIKE_SPECIAL_CHARS.sub(r"\\\1", value)


# ── Smart Query Builder ───────────────────────────────────────────

# Query type to detail level mapping
QUERY_TYPE_DETAIL: dict[str, str] = {
    "reserves": "reserves",
    "resources": "resources",
    "contingent": "resources",
    "prospective": "resources_risked",
    "cumprod": "cumprod",
    "prodrate": "rate",
}

# Query type to GROUP BY columns (None means no grouping)
QUERY_TYPE_GROUP_BY: dict[str, list[str] | None] = {
    "reserves": None,
    "resources": ["project_class", "project_stage"],
    "contingent": None,
    "prospective": None,
    "cumprod": None,
    "prodrate": None,
}

# Query type to project_class LIKE filter
QUERY_TYPE_PROJECT_CLASS: dict[str, str | None] = {
    "reserves": None,
    "resources": None,
    "contingent": "Contingent",
    "prospective": "Prospective",
    "cumprod": None,
    "prodrate": None,
}

# Uncertainty level mapping: maps shorthand to DB uncert_level values
# IMPORTANT: All values are single-value tuples. DB levels are already cumulative:
#   2. Middle Value = sum of Low + Mid, 3. High Value = sum of Low + Mid + High
# Using IN with multiple values would double/triple count.
UNCERTAINTY_MAP: dict[str, tuple[str, ...]] = {
    # Generic P-notation (works for any query type)
    "P90": ("1. Low Value",),
    "P50": ("2. Middle Value",),
    "P10": ("3. High Value",),
    # Reserves
    "1P": ("1. Low Value",),
    "2P": ("2. Middle Value",),
    "3P": ("3. High Value",),
    # Contingent
    "1C": ("1. Low Value",),
    "2C": ("2. Middle Value",),
    "3C": ("3. High Value",),
    # Prospective
    "1U": ("1. Low Value",),
    "2U": ("2. Middle Value",),
    "3U": ("3. High Value",),
    # GRR (Resources)
    "1R": ("1. Low Value",),
    "2R": ("2. Middle Value",),
    "3R": ("3. High Value",),
}

# Entity-level filter column per table
TABLE_FILTER_COLUMN: dict[TableName, str | None] = {
    TableName.PROJECT_RESOURCES: "project_name",
    TableName.FIELD_RESOURCES: "field_name",
    TableName.WA_RESOURCES: "wk_name",
    TableName.NKRI_RESOURCES: None,
}


def build_smart_query(
    query_type: str,
    table: TableName,
    entity_name: str | None = None,
    uncertainty: str = "P50",
    report_years: list[int] | None = None,
) -> dict[str, Any]:
    """Build a smart aggregate SQL query for standardized data retrieval.

    Unlike ``build_view_query`` (raw row-level queries), this produces
    aggregated queries with ``SUM``, ``GROUP BY``, uncertainty filtering,
    and report-year fallback.

    Parameters
    ----------
    query_type:
        One of ``reserves``, ``resources``, ``contingent``, ``prospective``,
        ``cumprod``, ``prodrate``.
    table:
        Target aggregation table (``TableName`` enum).
    entity_name:
        Entity name to filter via ``ILIKE``.  ``None`` for national (no
        entity filter).
    uncertainty:
        Uncertainty level shorthand.  Default ``"P50"``.
        Generic: ``P90``, ``P50``, ``P10``.
        Reserves: ``1P``, ``2P``, ``3P``.
        Contingent: ``1C``, ``2C``, ``3C``.
        Prospective: ``1U``, ``2U``, ``3U``.
        GRR: ``1R``, ``2R``, ``3R``.
    report_years:
        Year filter.  ``None`` → latest year only; ``[2024]`` → single
        year; ``[2023, 2024]`` → comparison/trend mode with ``GROUP BY
        report_year``.

    Returns:
    -------
    dict
        Keys: ``sql``, ``params``, ``query_type``, ``table``,
        ``report_years_used``.

    Raises:
    ------
    ValueError
        If *query_type* is invalid.
    """
    valid_types = set(QUERY_TYPE_DETAIL.keys())
    if query_type not in valid_types:
        raise ValueError(
            f"Invalid query_type '{query_type}'. Must be one of: {sorted(valid_types)}"
        )

    view_def = VIEW_DEFINITIONS[table]
    filter_col = TABLE_FILTER_COLUMN[table]

    detail = QUERY_TYPE_DETAIL[query_type]
    detail_cols = DETAIL_COLUMNS[detail][table]
    group_by_cols = list(QUERY_TYPE_GROUP_BY[query_type] or ())
    if report_years and len(report_years) > 1:
        # Compare each WAP independently, including within a project class/stage.
        group_by_cols.insert(0, "report_year")
    project_class_filter = QUERY_TYPE_PROJECT_CLASS[query_type]

    # Build aggregate expressions: SUM(vc.name) AS vc.alias_or_name
    agg_parts: list[str] = []
    for vc in detail_cols:
        alias = vc.alias or vc.name
        # Keep snake_case alias internally; downstream can pretty-print
        agg_parts.append(f"SUM({vc.name}) AS {alias}")

    # Determine SELECT and GROUP BY
    if "report_year" in group_by_cols:
        # Multi-year comparison: report_year already in GROUP BY
        select_parts = list(group_by_cols) + agg_parts
        group_by_clause = f"GROUP BY {', '.join(group_by_cols)}"
    elif group_by_cols:
        # Grouped by business columns — all rows share same year after WHERE filter
        select_parts = (
            list(group_by_cols) + ["MAX(report_year) AS report_year"] + agg_parts
        )
        group_by_clause = f"GROUP BY {', '.join(group_by_cols)}"
    else:
        # Single aggregate result — add year for context
        select_parts = ["MAX(report_year) AS report_year"] + agg_parts
        group_by_clause = ""

    select_clause = ",\n    ".join(select_parts)

    sql = f"SELECT\n    {select_clause}\nFROM {view_def.table_name}"

    conditions: list[str] = []
    params: list[str | int] = []

    # Entity filter
    if filter_col and entity_name:
        conditions.append(f"{filter_col} ILIKE ? ESCAPE '\\'")
        params.append(_escape_like(entity_name))

    # Uncertainty filter
    if uncertainty not in UNCERTAINTY_MAP:
        raise ValueError(f"Invalid uncertainty: {uncertainty}")
    uncert_levels = UNCERTAINTY_MAP[uncertainty]
    if len(uncert_levels) == 1:
        conditions.append("uncert_level = ?")
        params.append(uncert_levels[0])
    else:
        placeholders = ", ".join("?" for _ in uncert_levels)
        conditions.append(f"uncert_level IN ({placeholders})")
        params.extend(uncert_levels)

    # Project class filter
    if project_class_filter:
        conditions.append("project_class LIKE ?")
        params.append(f"%{project_class_filter}%")

    # Report year filter / fallback
    report_years_used = report_years
    if report_years and len(report_years) == 1:
        conditions.append("report_year = ?")
        params.append(report_years[0])
    elif report_years and len(report_years) > 1:
        placeholders = ", ".join("?" for _ in report_years)
        conditions.append(f"report_year IN ({placeholders})")
        params.extend(report_years)
    else:
        # Fallback: latest year, scoped by entity filter if provided
        if filter_col and entity_name:
            subquery = (
                f"SELECT MAX(report_year) FROM {view_def.table_name} "
                f"WHERE {filter_col} ILIKE ? ESCAPE '\\'"
            )
            conditions.append(f"report_year = ({subquery})")
            params.append(_escape_like(entity_name))
        else:
            subquery = f"SELECT MAX(report_year) FROM {view_def.table_name}"
            conditions.append(f"report_year = ({subquery})")
        report_years_used = None

    if conditions:
        sql += "\nWHERE " + "\n    AND ".join(conditions)

    if group_by_clause:
        sql += f"\n{group_by_clause}"

    if report_years and len(report_years) > 1:
        sql += "\nORDER BY " + ", ".join(group_by_cols)

    return {
        "sql": sql,
        "params": params,
        "query_type": query_type,
        "table": view_def.table_name,
        "report_years_used": report_years_used,
    }


def build_view_query(
    table: TableName,
    details: list[str] | None = None,
    where: str | None = None,
    like: str | None = None,
    years: list[int] | None = None,
    columns: str | list[str] = "",
) -> tuple[str, list[str | int]]:
    """Build a parameterized SQL query for the specified view.

    Args:
        table: The table/view to query.
        details: List of detail levels (reserves, resources, resources_risked,
            inplace, cumprod, rate, all). Defaults to ["resources"].
        where: Column name for WHERE ILIKE clause (overrides default).
        like: Value for ILIKE pattern matching (case-insensitive substring).
        years: List of year filter values.
        columns: Specific columns to select instead of default.

    Returns:
        Tuple of (parameterized_query, params_list).

    Raises:
        ValueError: If an invalid detail name is provided.
    """
    view_def = VIEW_DEFINITIONS[table]

    if details is None:
        details = ["resources"]

    for detail in details:
        if detail not in VALID_DETAILS:
            raise ValueError(
                f"Invalid detail '{detail}'. "
                f"Valid options: {', '.join(sorted(VALID_DETAILS))}"
            )

    if columns:
        col_list = list(columns) if isinstance(columns, list) else [columns]
        select_clause = ", ".join(col_list)
    elif "all" in details:
        select_clause = "*"
    else:
        seen: set[str] = set()
        col_parts: list[str] = []

        for col in view_def.mandatory_columns:
            if col not in seen:
                col_parts.append(col)
                seen.add(col)

        for detail in details:
            if detail == "all":
                continue
            for vc in DETAIL_COLUMNS[detail][table]:
                if vc.name not in seen:
                    col_parts.append(vc.to_sql())
                    seen.add(vc.name)

        select_clause = ", ".join(col_parts)

    query = f"SELECT {select_clause}\nFROM {view_def.table_name}"

    conditions: list[str] = []
    params: list[str | int] = []

    if like is not None and view_def.default_where_column is not None:
        where_col = where or view_def.default_where_column
        conditions.append(f"{where_col} ILIKE ? ESCAPE '\\'")
        params.append(_escape_like(like))

    if years:
        if len(years) == 1:
            conditions.append("report_year = ?")
            params.append(years[0])
        else:
            placeholders = ", ".join("?" for _ in years)
            conditions.append(f"report_year IN ({placeholders})")
            params.extend(years)

    if conditions:
        query += "\nWHERE " + " AND ".join(conditions)

    if view_def.order_by:
        query += "\nORDER BY " + ", ".join(view_def.order_by)

    return query, params
