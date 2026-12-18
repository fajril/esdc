"""Bound model observations while retaining a larger, valid client view."""

import contextlib
import json
import re
from typing import Any

from langchain_core.messages import ToolMessage

MAX_TOOL_RESULT_CHARS = 10_000
_CLIENT_RESULT_CHARS = 40_000
_FAILURES = {"error", "failed", "timeout"}
_INCONCLUSIVE = {"ambiguous", "no_results", "not_found", "not_available"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _shorten(value: Any, chars: int, rows: int) -> Any:
    if isinstance(value, str) and len(value) > chars:
        return value[:chars] + "…"
    if isinstance(value, list):
        return [_shorten(item, chars, rows) for item in value[:rows]]
    if isinstance(value, dict):
        return {key: _shorten(item, chars, rows) for key, item in value.items()}
    return value


def _bounded_json(value: dict | list, limit: int) -> str:
    """Shorten fields before serialization; never slice a serialized object."""
    if isinstance(value, list):
        value = {"items": value, "total_items": len(value)}
    value = {**value, "truncated": True}
    doc = value.get("document")
    if isinstance(doc, dict) and isinstance(doc.get("markdown"), str):
        # Leave room for citation metadata and the tool's pagination fields.
        text = doc["markdown"]
        doc = {**doc, "markdown": "", "truncated": True}
        value["document"] = doc
        chars = min(len(text), limit - len(_json(value)) - 64)
        while chars > 0:
            doc["markdown"] = text[:chars]
            if "next_offset" in doc:
                doc["next_offset"] = (doc.get("offset") or 0) + chars
            result = _json(value)
            if len(result) <= limit:
                return result
            chars = min(chars - 1, chars * limit // len(result))
        doc["markdown"] = ""
    chars, rows = limit // 2, 64
    while chars >= 32:
        result = _json(_shorten(value, chars, rows))
        if len(result) <= limit:
            return result
        chars, rows = chars // 2, max(1, rows // 2)
    return _json({"truncated": True, "message": "Narrow the query for details."})


def _bounded(text: str, data: Any, limit: int) -> str:
    if len(text) <= limit:
        return text
    if isinstance(data, (dict, list)):
        return _bounded_json(data, limit)
    notice = "\n\n[Result truncated; narrow the query for details.]"
    # Wide SQL rows can exhaust either view before the exact total is shown.
    if footer := re.search(r"\n\n\(\d+ rows returned\)\Z", text[-80:]):
        notice += footer.group()
    return text[: limit - len(notice)] + notice


def tool_result(
    name: str, call_id: str, observation: Any, *, error: bool = False
) -> ToolMessage:
    """Preserve the tool call ID, error status and any richer display payload."""
    data = observation
    if isinstance(data, str) and data.lstrip().startswith(("{", "[")):
        with contextlib.suppress(ValueError, RecursionError):
            data = json.loads(data)
    text = _json(data) if isinstance(data, (dict, list)) else str(observation)
    status = str(data.get("status", "")) if isinstance(data, dict) else ""
    error = (
        error
        or status in _FAILURES
        or (isinstance(data, dict) and bool(data.get("error")))
        or text.startswith(("Error:", "SQL Error:", "Database file not found:"))
    )
    content = _bounded(text, data, MAX_TOOL_RESULT_CHARS)
    artifact = None
    if content != text:
        artifact = {"client_result": _bounded(text, data, _CLIENT_RESULT_CHARS)}
    # Semantic Search reports the primary project search and the optional
    # corpus separately. Missing documents alone do not invalidate remarks.
    remarks = data.get("remarks") if isinstance(data, dict) else None
    inconclusive = (
        status in _INCONCLUSIVE
        or (isinstance(data, dict) and data.get("results") == [])
        or (
            isinstance(remarks, dict)
            and (
                str(remarks.get("status")) in _INCONCLUSIVE | _FAILURES
                or remarks.get("results") == []
            )
        )
        or text.startswith(("Query executed successfully. No results", "No data found"))
    )
    return ToolMessage(
        content=content,
        tool_call_id=call_id,
        name=name,
        status="error" if error else "success",
        artifact=artifact,
        response_metadata={"inconclusive": True} if inconclusive else {},
    )
