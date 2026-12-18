"""External tool categorization for hybrid tool execution.

Separates tools into internal (ESDC) and external (OpenTerminal etc.)
categories for the Responses API tool passthrough feature.

When OpenWebUI sends a /responses request with `tools` parameter containing
OpenTerminal tool definitions (run_command, write_file, etc.), ESDC categorizes
them as external tools. Internal tools (execute_sql, get_schema, etc.) are
executed server-side. The graph hands accepted external calls back to the
client with their original call IDs and arguments.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from typing import Any

from esdc.chat.tool_registry import INTERNAL_TOOL_NAMES

logger = logging.getLogger("esdc.chat.external_tools")

EXTERNAL_TOOL_MARKER_PREFIX = "[EXTERNAL_TOOL_CALL:"


def _external_specs(
    tools: list[dict[str, Any]],
) -> Iterator[tuple[str, dict[str, Any]]]:
    """Reserve all built-in names and bind only the first spec for each name."""
    seen: set[str] = set()
    for tool in tools:
        func = tool.get("function", tool)
        if not isinstance(func, dict):
            continue
        name = func.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        if name in INTERNAL_TOOL_NAMES or name in seen:
            continue
        seen.add(name)
        yield name, tool


def categorize_tools(
    tools: list[dict[str, Any]] | None = None,
) -> tuple[set[str], set[str], list[dict[str, Any]]]:
    """Categorize tools into internal (ESDC) and external (OpenTerminal etc.).

    Args:
        tools: List of tool definitions from the Responses API request.
            Each tool is a dict with format:
            {"type": "function", "function": {"name": "...", ...}}
            If None, returns all internal tools and no external tools.

    Returns:
        Tuple of:
        - internal_names: Set of internal tool names (always includes all ESDC tools)
        - external_names: Set of external tool names from the request
        - external_specs: List of external tool specs (for binding to LLM)
    """
    internal_names = INTERNAL_TOOL_NAMES.copy()
    external_names: set[str] = set()
    external_specs: list[dict[str, Any]] = []

    if tools is None:
        return internal_names, external_names, external_specs

    for name, spec in _external_specs(tools):
        external_names.add(name)
        external_specs.append(spec)

    logger.debug(
        "[EXTERNAL_TOOLS] Categorized: internal=%d, external=%d, external_names=%s",
        len(internal_names),
        len(external_names),
        sorted(external_names),
    )

    return internal_names, external_names, external_specs


def convert_external_specs_to_langchain(
    external_specs: list[dict[str, Any]],
) -> list:
    """Convert OpenAI-style function specs to LangChain tool format.

    Keep the original JSON schema, including required fields and nested types.
    The graph intercepts these calls before invocation. The marker callback
    remains available for standalone callers of the converted tool.
    """
    if not external_specs:
        return []

    from langchain_core.tools import StructuredTool

    langchain_tools: list = []

    for name, spec in _external_specs(external_specs):
        func = spec.get("function", spec)
        description = func.get("description") or ""
        parameters = func.get("parameters") or {"type": "object", "properties": {}}

        def _make_external_fn(tool_name: str):
            async def _external_tool_callback(**kwargs):
                return f"{EXTERNAL_TOOL_MARKER_PREFIX}{tool_name}]"

            return _external_tool_callback

        tool = StructuredTool.from_function(
            coroutine=_make_external_fn(name),
            name=name,
            description=description,
            args_schema=parameters,
        )
        langchain_tools.append(tool)

    logger.debug(
        "[EXTERNAL_TOOLS] Converted %d external specs to LangChain tools: %s",
        len(langchain_tools),
        [t.name for t in langchain_tools],
    )

    return langchain_tools


def is_external_tool_marker(result: str) -> bool:
    """Check if a tool result is an external tool call marker."""
    return result.strip().startswith(EXTERNAL_TOOL_MARKER_PREFIX)


def parse_external_tool_name(result: str) -> str | None:
    """Extract the external tool name from a marker result string.

    Args:
        result: Tool result string, possibly containing an external tool marker.

    Returns:
        Tool name if the result is an external tool marker, None otherwise.
    """
    result = result.strip()
    if not result.startswith(EXTERNAL_TOOL_MARKER_PREFIX):
        return None
    inner = result[len(EXTERNAL_TOOL_MARKER_PREFIX) : -1]
    return inner if inner else None
