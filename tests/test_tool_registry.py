"""Keep built-in tool names and client bindings consistent."""

import re

from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool

from esdc.chat import smart_query, tools
from esdc.chat.external_tools import (
    categorize_tools,
    convert_external_specs_to_langchain,
)
from esdc.chat.tool_names import sanitize_tool_name
from esdc.chat.tool_registry import (
    TOOL_ALIASES,
    canonical_tool_name,
    display_tool_name,
    provider_tool_name,
)


def test_registered_tools_are_reserved_under_both_names():
    for alias, display in TOOL_ALIASES.items():
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", alias)
        assert (
            provider_tool_name(display)
            == provider_tool_name(alias)
            == sanitize_tool_name(display)
        )
        assert display_tool_name(alias) == display
        assert canonical_tool_name(alias) == canonical_tool_name(display)
    registered = {
        alias: tool.name
        for module in (tools, smart_query)
        for alias, tool in vars(module).items()
        if isinstance(tool, BaseTool)
    }
    assert registered["execute_sql"] == "SQL Executor"
    specs = []
    for alias, display in registered.items():
        assert canonical_tool_name(alias) == canonical_tool_name(display) == alias
        assert canonical_tool_name(provider_tool_name(display)) == alias
        specs.extend([{"name": alias}, {"function": {"name": display}}])
    specs.extend([{"name": "Shell Executor"}, {"name": "Code Interpreter"}])
    _, external, filtered = categorize_tools(specs)
    assert not external
    assert not filtered
    assert not convert_external_specs_to_langchain(specs)


def test_passthrough_names_and_first_client_schema_are_preserved():
    schema = {
        "type": "object",
        "properties": {
            "commands": {"type": "array", "items": {"type": "string"}},
            "timeout": {"type": "integer"},
        },
        "required": ["commands"],
    }
    first = {"name": "run_command", "parameters": schema}
    second = {"function": {"name": "run_python"}}
    client = {"name": "My_Custom_Client"}
    specs = [
        {"name": "execute_sql"},
        first,
        {"function": {"name": "run_command", "parameters": {}}},
        second,
        client,
    ]
    _, names, filtered = categorize_tools(specs)
    assert names == {"run_command", "run_python", "My_Custom_Client"}
    assert all(canonical_tool_name(name) == name for name in names)
    assert filtered == [first, second, client]
    bound = convert_external_specs_to_langchain(specs)
    assert [t.name for t in bound] == ["run_command", "run_python", "My_Custom_Client"]
    assert convert_to_openai_tool(bound[0])["function"]["parameters"] == schema
