"""Read-only access to the same portfolio calculation used by summaries."""

import json
from contextlib import closing

from esdc.chat.evidence import EvidenceText
from esdc.query_results import database_tool


@database_tool("strategic_analysis_data")
def strategic_analysis_data(
    report_year: int | None = None, wk_name: str | None = None
) -> str:
    """Middle-estimate project rankings and contributions for NKRI or one exact WK.

    Omit report_year for the latest available reporting year in that scope.
    """
    from esdc.chat.tools import get_db_connection
    from esdc.summarizer import strategic_analysis_data as calculate

    if wk_name is not None:
        wk_name = wk_name.strip()
        if not wk_name:
            return json.dumps({"status": "ambiguous"})
    with closing(get_db_connection(isolated=True)) as conn:
        conn.execute("BEGIN")
        if report_year is None:
            row = conn.execute(
                "SELECT max(report_year) FROM project_resources "
                "WHERE (? IS NULL OR wk_name = ?)",
                [wk_name, wk_name],
            ).fetchone()
            report_year = row[0] if row else None
        if report_year is None:
            return json.dumps({"status": "no_results"})
        data = calculate(conn, report_year, wk_name)
    segments = {k: v for k, v in data.items() if isinstance(v, dict)}
    if not any(s.get("total_projects_reviewed") for s in segments.values()):
        return json.dumps({"status": "no_results", "report_year": report_year})
    for segment in segments.values():
        projects = segment["priority_projects"]
        segment["priority_projects"] = [
            {
                k: v
                for k, v in project.items()
                if k
                in {
                    "wk_name",
                    "project_name",
                    "contribution_pct",
                    "cumulative_contribution_pct",
                    "mbopd",
                    "mmscfd",
                    "rec_mboe",
                }
            }
            for project in projects[:8]
        ]
        segment["truncated"] = len(projects) > 8
        segment.pop("top3_projects", None)
        segment.pop("outlook_top3_projects", None)
    return EvidenceText(
        json.dumps(
            {"status": "success", "wk_name": wk_name, "result": data}, default=str
        ),
        sources=[
            {
                "resource_type": "sql",
                "resource_id": table,
                "table": table,
                "period": str(report_year),
                "filters": {"wk_name": wk_name, "uncertainty": "middle"},
                "aggregation": "strategic_analysis_data",
            }
            for table in ("project_resources", "project_timeseries")
        ],
    )
