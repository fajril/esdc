"""Names shared by tool dispatch, client tool filtering and citations.

Keep this registry independent of the LangChain tools and their DB dependencies.
"""

from esdc.chat.tool_names import sanitize_tool_name

TOOL_ALIASES = {
    "simple_data_query": "Simple Data Query",
    "entity_resolver": "Entity Resolver",
    "knowledge_traversal": "Knowledge Traversal",
    "explore_entity": "Entity Knowledge Explorer",
    "resolve_spatial": "Spatial Resolver",
    "semantic_search": "Semantic Search",
    "search_documents": "Document Search",
    "aggregate_documents": "Document Aggregator",
    "read_document": "Document Reader",
    "execute_sql": "SQL Executor",
    "get_schema": "Schema Inspector",
    "list_tables": "Table Lister",
    "get_recommended_table": "Table Selector",
    "resolve_uncertainty_level": "Uncertainty Resolver",
    "search_problem_cluster": "Problem Cluster Search",
    "get_timeseries_columns": "Timeseries Column Guide",
    "get_resources_columns": "Resources Column Guide",
    "list_available_models": "Model Checker",
    # Keep run_command and run_python available for client passthrough.
    "esdc_shell_executor": "Shell Executor",
    "esdc_code_interpreter": "Code Interpreter",
}

_PROVIDER_NAMES = {
    display: sanitize_tool_name(display) for display in TOOL_ALIASES.values()
}
TOOL_ALIASES.update({wire: display for display, wire in _PROVIDER_NAMES.items()})
INTERNAL_TOOL_NAMES = {*TOOL_ALIASES, *_PROVIDER_NAMES}


def provider_tool_name(name: str) -> str:
    """Use API-safe identifiers for built-ins, preserving client identifiers."""
    return _PROVIDER_NAMES.get(canonical_tool_name(name), name)


def canonical_tool_name(name: str) -> str:
    """Resolve an ESDC Python alias, preserving all other names verbatim."""
    return TOOL_ALIASES.get(name, name)
