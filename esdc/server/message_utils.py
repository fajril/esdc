"""Shared message utilities for LangGraph event handling.

This module contains common functions used by both Chat Completions API
(agent_wrapper.py) and Responses API (responses_wrapper.py).
"""

from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import tool_call

from esdc.chat.tool_registry import provider_tool_name
from esdc.server.cache import parse_tool_arguments


def get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Read the same field from JSON input or a validated Pydantic model."""
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _input_text(content: Any) -> str:
    if isinstance(content, list):
        return "\n".join(
            part if isinstance(part, str) else str(get_field(part, "text") or "")
            for part in content
        )
    return str(content) if content else ""


def append_response_items(
    messages: list[Any], items: list[Any], *, default_role: str | None = None
) -> None:
    """Replay Responses items or Chat's OpenWebUI output array as model history."""
    summary = ""
    for item in items:
        if isinstance(item, str):
            continue
        kind = get_field(item, "type", "message")
        if kind == "reasoning":
            summary = _input_text(get_field(item, "summary"))
            continue
        reasoning = get_field(item, "reasoning_content") or summary
        summary = ""
        extra = {"reasoning_content": reasoning} if reasoning else {}
        if kind == "message":
            text = _input_text(get_field(item, "content"))
            role = get_field(item, "role", default_role)
            if role == "user":
                messages.append(HumanMessage(content=text))
            elif role in ("system", "developer"):
                messages.append(SystemMessage(content=text))
            elif role == "assistant" and (text or reasoning or default_role):
                messages.append(AIMessage(content=text, additional_kwargs=extra))
        elif kind == "function_call":
            call = tool_call(
                id=get_field(item, "call_id") or get_field(item, "id") or "",
                name=provider_tool_name(get_field(item, "name") or ""),
                args=parse_tool_arguments(get_field(item, "arguments")),
            )
            # A mixed internal/external batch belongs to one assistant turn.
            # All its ToolMessages must follow that turn, in any result order.
            previous = messages[-1] if messages else None
            if isinstance(previous, AIMessage) and previous.tool_calls:
                previous.tool_calls.append(call)
                if reasoning:
                    previous.additional_kwargs.setdefault(
                        "reasoning_content", reasoning
                    )
            else:
                messages.append(
                    AIMessage(content="", tool_calls=[call], additional_kwargs=extra)
                )
        elif kind == "function_call_output":
            messages.append(
                ToolMessage(
                    content=_input_text(get_field(item, "output")),
                    tool_call_id=get_field(item, "call_id") or "",
                    status="error"
                    if get_field(item, "status") == "failed"
                    else "success",
                )
            )


def extract_ai_message_from_event(event: dict[str, Any]) -> AIMessage | None:
    """Extract AIMessage from LangGraph event.

    LangGraph events have structure: {node_name: {messages: [...]}}.
    We look for the 'agent' node which contains AI responses.

    Args:
        event: LangGraph event dictionary with node data

    Returns:
        AIMessage if found in event, None otherwise

    Example:
        >>> event = {"agent": {"messages": [AIMessage(content="Hello")]}}
        >>> msg = extract_ai_message_from_event(event)
        >>> msg.content
        'Hello'
    """
    if "agent" in event:
        agent_data = event["agent"]
        if isinstance(agent_data, dict) and "messages" in agent_data:
            messages = agent_data["messages"]
            if messages:
                last_msg = messages[-1]
                if isinstance(last_msg, AIMessage):
                    return last_msg

    for _key, value in event.items():
        if isinstance(value, dict) and "messages" in value:
            messages = value["messages"]
            if messages:
                last_msg = messages[-1]
                if isinstance(last_msg, AIMessage):
                    return last_msg

    return None


def extract_content_str(content: Any) -> str:
    """Extract string content from AIMessage content.

    Handles various content formats used by different LLM providers:
    - str: Direct string content
    - list: List of content parts (strings, dicts, or objects)
    - dict: Dictionary content (formatted as JSON)

    Args:
        content: Content from AIMessage (can be str, list, dict, or None)

    Returns:
        Extracted string representation of content

    Example:
        >>> extract_content_str("Hello")
        'Hello'
        >>> extract_content_str([{"type": "text", "text": "Hello"}])
        'Hello'
    """
    if content is None:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("content") or ""
                parts.append(str(text))
            elif hasattr(part, "text"):
                parts.append(str(part.text))
            else:
                parts.append(str(part) if part else "")
        return " ".join(parts) if parts else ""

    if isinstance(content, dict):
        import json

        return json.dumps(content, indent=2)

    return str(content)
