"""Reserve a tool batch in order, then run independent reads concurrently."""

import asyncio
import contextlib
import json
import time
from typing import Any, cast
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.messages.tool import ToolCall

from esdc.chat.context_manager import AgentState
from esdc.chat.evidence import access_scope, sql_source
from esdc.chat.query_classifier import NAVIGATION_TOOLS
from esdc.chat.tool_output import tool_result
from esdc.chat.tool_registry import canonical_tool_name, display_tool_name
from esdc.configs import Config
from esdc.data_cache import data_revision
from esdc.metrics import observe, resource_slot

MAX_TOOL_CALLS = 50
MAX_PARALLEL_READS = 4
LIMIT_MESSAGE = (
    f"Tool call limit reached ({MAX_TOOL_CALLS}). "
    "Provide your final answer from the available evidence. Do not call more tools."
)
_REPEAT_LIMIT = 2
_BLOCKED_PREFIX = "REPEATED CALL BLOCKED"


def _tool_call_signature(tool_name: str, tool_args: Any) -> str:
    if isinstance(tool_args, str):
        with contextlib.suppress(json.JSONDecodeError, TypeError):
            tool_args = json.loads(tool_args)
    return (
        f"{canonical_tool_name(tool_name)}:"
        f"{json.dumps(tool_args, sort_keys=True, default=str)}"
    )


def _count_executed_tool_signatures(messages: list[AnyMessage]) -> dict[str, int]:
    """Seed repeat detection once when resuming a turn after client execution."""
    calls: dict[str, ToolCall] = {}
    counts: dict[str, int] = {}
    start = len(messages)
    while start and not isinstance(messages[start - 1], HumanMessage):
        start -= 1
    for msg in messages[start:]:
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                if call_id := call.get("id"):
                    calls[call_id] = call
        elif (
            isinstance(msg, ToolMessage)
            and not str(msg.content).startswith((_BLOCKED_PREFIX, LIMIT_MESSAGE))
            and (call := calls.pop(msg.tool_call_id, None))
        ):
            signature = _tool_call_signature(call["name"], call["args"])
            counts[signature] = counts.get(signature, 0) + 1
    return counts


def normalize_calls(
    reply: AIMessage, seen_ids: list[str]
) -> tuple[AIMessage, list[str]]:
    """Repair absent or reused provider IDs before either streaming or dispatch."""
    if not reply.tool_calls:
        return reply, seen_ids
    seen = set(seen_ids)
    ids = []
    calls = []
    for call in reply.tool_calls:
        call_id = call.get("id")
        if not call_id or call_id in seen:
            call_id = f"call_{uuid4().hex}"
        seen.add(call_id)
        ids.append(call_id)
        calls.append({**call, "id": call_id})

    if calls != reply.tool_calls:
        # Some providers also serialize the tool-use blocks in content.
        updates: dict[str, Any] = {"tool_calls": calls}
        if isinstance(reply.content, list):
            block_ids = iter(ids)
            blocks = []
            for block in reply.content:
                if isinstance(block, dict) and block.get("type") in {
                    "tool_use",
                    "tool_call",
                    "function_call",
                }:
                    key = "call_id" if block["type"] == "function_call" else "id"
                    block = {**block, key: next(block_ids, block.get(key))}
                blocks.append(block)
            updates["content"] = blocks
        raw = reply.additional_kwargs.get("tool_calls")
        if isinstance(raw, list) and len(raw) == len(ids):
            updates["additional_kwargs"] = {
                **reply.additional_kwargs,
                "tool_calls": [
                    {**item, "id": call_id} if isinstance(item, dict) else item
                    for item, call_id in zip(raw, ids, strict=True)
                ],
            }
        reply = reply.model_copy(update=updates)
    return reply, [*seen_ids, *ids]


async def _run_tool(call: ToolCall, tool: Any) -> ToolMessage:
    name, call_id = call["name"], cast(str, call["id"])
    try:
        args = call["args"]
        if isinstance(args, str):
            args = json.loads(args)
        canonical = canonical_tool_name(name)
        revision = None
        if (
            canonical
            in {
                "execute_sql",
                "simple_data_query",
                "aggregate_documents",
                "strategic_analysis_data",
            }
            and isinstance(args, dict)
            and not args.get("db_path")
        ):
            revision = await asyncio.to_thread(_chat_revision)
        async with resource_slot("tool"):
            start = time.perf_counter()
            observe("tool_execution_count")
            try:
                result = await tool.ainvoke(args)
            finally:
                observe("tool_execution_ms", (time.perf_counter() - start) * 1000)
        message = tool_result(name, call_id, result)
        if (
            canonical == "execute_sql"
            and message.status == "success"
            and not message.response_metadata.get("inconclusive")
            and not message.response_metadata.get("sources")
            and isinstance(args, dict)
            and isinstance(query := args.get("query"), str)
        ):
            message.response_metadata["sources"] = [
                await asyncio.to_thread(sql_source, query.strip())
            ]
        sources = message.response_metadata.get("sources")
        if sources and revision and revision == await asyncio.to_thread(_chat_revision):
            for ref in sources:
                ref.setdefault("revision", revision)
        return message
    except Exception as exc:
        return tool_result(name, call_id, f"Error: {exc}", error=True)


def _chat_revision() -> str | None:
    """Never resolve a model-provided path when sampling provenance."""
    path = Config.get_chat_db_path()
    return data_revision(path) if path.is_file() else None


async def dispatch(
    state: AgentState,
    tools: dict[str, Any],
    external: set[str],
    parallel_reads: set[str],
) -> dict[str, Any]:
    """Produce one ordered result per internal ID, including rejected calls."""
    calls = cast(AIMessage, state["messages"][-1]).tool_calls
    allowed = set(state["allowed_tools"])
    documents = set(state.get("candidate_ids", []))
    if selected := getattr(state.get("routing_decision"), "doc_id", None):
        documents.add(selected)
    attempts = state["tool_call_count"]
    accepted = min(MAX_TOOL_CALLS - attempts, len(calls))
    signatures = dict(state.get("tool_signature_counts", {}))
    results: list[ToolMessage | None] = [None] * len(calls)
    scheduled: list[tuple[int, Any, bool]] = []
    handoff = False
    observe("tool_attempt_count", accepted)
    observe("tool_over_limit_count", len(calls) - accepted)

    # Reserve repeat and batch quotas synchronously, including within a single
    # model reply. Blocked, failed, and external attempts consume a slot.
    for i, call in enumerate(calls):
        name, call_id = call["name"], cast(str, call["id"])
        target = name if name in tools else display_tool_name(name)
        if target not in tools:
            target = canonical_tool_name(name)
        if i >= accepted:
            reason = LIMIT_MESSAGE
        elif name in external and name in allowed:
            handoff = True
            observe("external_tool_count")
            continue
        elif target not in tools or target not in allowed:
            reason = f"Error: Tool '{name}' is not available for this query type."
        elif (
            canonical_tool_name(target) in NAVIGATION_TOOLS
            and "candidate_ids" in state
            and (
                not isinstance(call["args"], dict)
                or not isinstance(call["args"].get("doc_id"), str)
                or call["args"]["doc_id"] not in documents
            )
        ):
            reason = "Error: Select a document returned by this search first."
        else:
            signature = _tool_call_signature(target, call["args"])
            previous = signatures.get(signature, 0)
            if previous < _REPEAT_LIMIT:
                signatures[signature] = previous + 1
                scheduled.append((i, tools[target], target in parallel_reads))
                continue
            reason = (
                f"{_BLOCKED_PREFIX}: '{name}' already ran {previous} times with "
                "these arguments. Use a different tool or answer from the evidence."
            )
        results[i] = tool_result(name, call_id, reason, error=True)

    slots = asyncio.Semaphore(MAX_PARALLEL_READS)

    async def run(index: int, tool: Any) -> None:
        async with slots:
            token = access_scope.set(state.get("access_scope", access_scope.get()))
            try:
                call = calls[index]
                year = getattr(state.get("routing_decision"), "report_year", None)
                if (
                    year is not None
                    and canonical_tool_name(call["name"]) == "strategic_analysis_data"
                    and isinstance(call["args"], dict)
                    and call["args"].get("report_year") is None
                ):
                    call = call.copy()
                    call["args"] = {**call["args"], "report_year": year}
                results[index] = await _run_tool(call, tool)
            finally:
                access_scope.reset(token)

    # Read batches never cross a command, a shared mutable tool or an unknown
    # custom tool. Fill result slots by call index, regardless of finish order.
    pending = []
    for index, tool, read_only in scheduled:
        if read_only:
            pending.append((index, tool))
            continue
        if pending:
            await asyncio.gather(*(run(i, t) for i, t in pending))
            pending.clear()
        await run(index, tool)
    if pending:
        await asyncio.gather(*(run(i, t) for i, t in pending))

    messages = [message for message in results if message is not None]
    successes = sum(message.status == "success" for message in messages)
    observe("tool_success_count", successes)
    observe("tool_error_count", len(messages) - successes)
    return {
        "messages": messages,
        "tool_call_count": attempts + accepted,
        "tool_execution_count": state.get("tool_execution_count", 0) + len(scheduled),
        "tool_success_count": state.get("tool_success_count", 0) + successes,
        "tool_signature_counts": signatures,
        "external_handoff": handoff,
    }
