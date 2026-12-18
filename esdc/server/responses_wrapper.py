"""Adapt normalized agent events to the Open Responses API."""

import asyncio
import json
import logging
import re
import uuid
from collections.abc import AsyncGenerator, Iterator
from contextlib import aclosing
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from esdc.chat.agent import (
    create_agent,
    generate_conversation_tags,
    generate_conversation_title,
)
from esdc.chat.event_streamer import astream_agent_events
from esdc.chat.evidence import source_key, unique_sources
from esdc.chat.smart_query import ENTITY_LEVEL_TABLE
from esdc.chat.tool_registry import canonical_tool_name
from esdc.configs import Config as Config  # Re-export for provider overrides.
from esdc.data_cache import sql_metadata
from esdc.metrics import current_request, observe
from esdc.providers import create_llm_from_config
from esdc.server.execution import NoProviderConfigured, prepare_execution
from esdc.server.message_utils import append_response_items, get_field
from esdc.server.responses_events import (
    create_content_part_added_event,
    create_content_part_done_event,
    create_function_call_arguments_delta_event,
    create_function_call_arguments_done_event,
    create_function_call_output_item,
    create_non_streaming_response,
    create_output_item_added_event,
    create_output_item_done_event,
    create_output_text_delta_event,
    create_output_text_done_event,
    create_reasoning_summary_text_delta_event,
    create_reasoning_summary_text_done_event,
    create_response_created_event,
    create_response_failed_event,
    format_sse_event,
    slim_output_items,
)
from esdc.server.responses_models import ResponseInputItem
from esdc.server.stream_utils import chunk_json

logger = logging.getLogger("esdc.server.responses")

_TOOL_SOURCE_MAP: dict[str, dict[str, str]] = {
    "execute_sql": {"resource_type": "sql_query", "resource_id": "project_resources"},
    "semantic_search": {
        "resource_type": "semantic_search",
        "resource_id": "project_embeddings",
    },
    "get_schema": {
        "resource_type": "schema_lookup",
        "resource_id": "project_resources",
    },
    "list_tables": {
        "resource_type": "schema_lookup",
        "resource_id": "information_schema.tables",
    },
    "get_recommended_table": {
        "resource_type": "schema_lookup",
        "resource_id": "table_selector",
    },
    "resolve_spatial": {
        "resource_type": "spatial_query",
        "resource_id": "spatial_index",
    },
    "resolve_uncertainty_level": {
        "resource_type": "domain_lookup",
        "resource_id": "uncertainty_levels",
    },
    "search_problem_cluster": {
        "resource_type": "domain_lookup",
        "resource_id": "problem_clusters",
    },
    "get_timeseries_columns": {
        "resource_type": "schema_lookup",
        "resource_id": "project_timeseries",
    },
    "get_resources_columns": {
        "resource_type": "schema_lookup",
        "resource_id": "project_resources",
    },
}


def _build_source_metadata(
    tool_name: str, result: str = "", *, sql_table: str | None = None
) -> dict[str, str] | None:
    """Recognize both Python aliases and the registered LangChain tool names."""
    name = canonical_tool_name(tool_name)
    if name == "execute_sql" and result:
        return {
            "resource_type": "sql_query",
            "resource_id": sql_table or "chat_database",
        }
    if name == "get_schema" and result:
        match = re.match(r"Schema for '([a-zA-Z0-9_-]{1,128})':", result)
        return {
            "resource_type": "schema_lookup",
            "resource_id": match[1] if match else "information_schema.columns",
        }
    if name in {"simple_data_query", "get_recommended_table"} and result:
        # Cite the table actually queried, including when an earlier request
        # used the same tool for a different level of aggregation.
        try:
            data = json.loads(result)
        except (ValueError, TypeError, RecursionError):
            return None
        if not isinstance(data, dict):
            return None
        if name == "get_recommended_table":
            selected = data.get("table")
            if isinstance(selected, str) and re.fullmatch(r"[a-z_]{1,128}", selected):
                return {"resource_type": "schema_lookup", "resource_id": selected}
        elif data.get("results"):
            table = ENTITY_LEVEL_TABLE.get(str(data.get("entity_level")))
            if table and data.get("table") == table.value:
                return {"resource_type": "sql_query", "resource_id": table.value}
        return None
    source = _TOOL_SOURCE_MAP.get(name)
    return source.copy() if source else None


class SequenceCounter:
    """Assign one increasing sequence number per emitted event."""

    def __init__(self, start: int = 1):
        self._value = start

    def next(self) -> int:
        current = self._value
        self._value += 1
        return current


def generate_item_id(prefix: str = "msg") -> str:
    """Generate a unique response or output item ID."""
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def convert_responses_input_to_langchain(
    input_data: str | list[Any],
    instructions: str | None = None,
) -> list[Any]:
    """Convert string, JSON or Pydantic input, preserving call IDs and reasoning."""
    messages: list[Any] = []
    if instructions:
        messages.append(SystemMessage(content=instructions))
    if isinstance(input_data, str):
        messages.append(HumanMessage(content=input_data))
        return messages

    append_response_items(messages, input_data)
    return messages


class _ResponseOutput:
    """Build ordered items for both modes; only streaming builds delta events.

    At most one text or reasoning item is open. Its index is always the number
    of finished items, including when a token changes the type mid-turn.
    """

    def __init__(self, stream: bool):
        self.stream = stream
        self.seq = SequenceCounter()
        self.items: list[dict[str, Any]] = []
        self.sources: list[dict[str, Any]] = []
        self.source_keys: set[str] = set()
        self.call_ids: set[str] = set()
        self.sql_queries: dict[str, str] = {}
        self.result_ids: set[str] = set()
        self.item: dict[str, Any] | None = None
        self.chunks: list[str] = []

    def _finish_item(self, item: dict[str, Any]) -> Iterator[dict[str, Any]]:
        index = len(self.items)
        self.items.append(item)
        if self.stream:
            yield create_output_item_done_event(self.seq.next(), index, item)

    def _token(self, content: str, reasoning: bool) -> Iterator[dict[str, Any]]:
        if not content:
            return
        kind = "reasoning" if reasoning else "message"
        if self.item and self.item["type"] != kind:
            yield from self.close_text()
        index = len(self.items)
        if self.item is None:
            self.item = {
                "id": generate_item_id("rs" if reasoning else "msg"),
                "type": kind,
                "status": "in_progress",
            }
            if reasoning:
                self.item["summary"] = []
                part = {"type": "reasoning_summary_text", "text": ""}
            else:
                self.item.update(role="assistant", content=[])
                part = {"type": "output_text", "text": "", "annotations": []}
            if self.stream:
                yield create_output_item_added_event(self.seq.next(), index, self.item)
                yield create_content_part_added_event(
                    self.seq.next(), index, 0, self.item["id"], part
                )

        self.chunks.append(content)
        if self.stream:
            delta = (
                create_reasoning_summary_text_delta_event
                if reasoning
                else create_output_text_delta_event
            )
            for chunk in chunk_json(content):
                yield delta(self.seq.next(), index, 0, self.item["id"], chunk)

    def close_text(self, incomplete: bool = False) -> Iterator[dict[str, Any]]:
        """Flush the current part once, including on EOF and partial failures."""
        if self.item is None:
            return
        item, self.item = self.item.copy(), None
        item["status"] = "incomplete" if incomplete else "completed"
        text = "".join(self.chunks)
        self.chunks.clear()
        if item["type"] == "reasoning":
            done = create_reasoning_summary_text_done_event
            part = {"type": "reasoning_summary_text", "text": text}
            item["summary"] = [part]
        else:
            done = create_output_text_done_event
            part = {
                "type": "output_text",
                "text": text,
                # Future tool results must not change an already emitted item.
                "annotations": self.sources.copy(),
            }
            item["content"] = [part]
        if self.stream:
            index = len(self.items)
            yield done(self.seq.next(), index, 0, item["id"], text)
            yield create_content_part_done_event(
                self.seq.next(), index, 0, item["id"], part
            )
        yield from self._finish_item(item)

    def _call(self, call: dict[str, Any]) -> Iterator[dict[str, Any]]:
        call_id = call.get("id") or generate_item_id("call")
        if call_id in self.call_ids:
            return
        self.call_ids.add(call_id)
        item_id = generate_item_id("fc")
        args = call.get("args", {})
        if canonical_tool_name(call.get("name", "")) == "execute_sql" and isinstance(
            args, dict
        ):
            query = args.get("query")
            if isinstance(query, str):
                self.sql_queries[call_id] = query.strip()
        arguments = (
            args
            if isinstance(args, str)
            else json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        )
        item = {
            "id": item_id,
            "type": "function_call",
            "status": "completed",
            "name": call.get("name", ""),
            "call_id": call_id,
            "arguments": arguments,
        }
        if self.stream:
            index = len(self.items)
            yield create_output_item_added_event(
                self.seq.next(),
                index,
                {**item, "status": "in_progress", "arguments": ""},
            )
            for chunk in chunk_json(arguments):
                yield create_function_call_arguments_delta_event(
                    self.seq.next(), index, item_id, chunk
                )
            yield create_function_call_arguments_done_event(
                self.seq.next(), index, item_id, arguments
            )
        yield from self._finish_item(item)

    def _result(self, event: dict[str, Any]) -> Iterator[dict[str, Any]]:
        call_id = event.get("tool_call_id") or ""
        if call_id and call_id in self.result_ids:
            return
        self.result_ids.add(call_id)
        item = create_function_call_output_item(
            generate_item_id("fco"),
            call_id,
            event.get("result", ""),
        )
        for key in ("evidence_status", "complete", "truncated", "warnings", "cursor"):
            if key in event:
                item[key] = event[key]
        if event.get("status") == "error":
            item["status"] = "failed"
        elif event.get("status", "success") == "success" and event.get(
            "evidence_status", "success"
        ) in {"ok", "success", "partial"}:
            refs = unique_sources(event.get("sources", [event.get("source")]))
            if "sources" not in event and not refs:
                source = _build_source_metadata(
                    event.get("tool_name", ""),
                    event.get("result", ""),
                    sql_table=event.get("sql_table"),
                )
                if source:
                    refs = [source]
            # Existing simple lookup clients compare the two-field table
            # citation by value. Keep its period, filters and revision in
            # the full sources list alongside that legacy representation.
            name = canonical_tool_name(event.get("tool_name", ""))

            def citation(ref: dict[str, Any]) -> dict[str, Any]:
                if (
                    name == "simple_data_query"
                    and ref.get("resource_type") == "sql_query"
                ):
                    keys = ("resource_type", "resource_id")
                    return {k: ref[k] for k in keys if k in ref}
                return ref

            if refs:
                item.update(source=citation(refs[0]), sources=refs)
            for ref in unique_sources(event.get("model_sources", refs)):
                key = source_key(ref)
                if key not in self.source_keys:
                    self.source_keys.add(key)
                    self.sources.append({**citation(ref), "type": "source_citation"})
        if self.stream:
            yield create_output_item_added_event(
                self.seq.next(),
                len(self.items),
                {**item, "status": "in_progress", "output": []},
            )
        yield from self._finish_item(item)

    def consume(self, event: dict[str, Any], limited: bool) -> Iterator[dict[str, Any]]:
        kind = event["type"]
        if kind in ("token", "reasoning_token"):
            yield from self._token(event["content"], kind == "reasoning_token")
        elif kind == "message_complete":
            yield from self.close_text(incomplete=limited)
            for call in get_field(event["ai_message"], "tool_calls") or ():
                if isinstance(call, dict):
                    yield from self._call(call)
        elif kind == "tool_result":
            yield from self.close_text()
            yield from self._result(event)
        # external_tool_call is a handoff marker for a call already included in
        # message_complete. Emitting it again could execute a client tool twice.


async def _response_events(
    input_messages: str | list[ResponseInputItem],
    model: str,
    instructions: str | None,
    tools: list[dict[str, Any]] | None,
    temperature: float | None,
    reasoning_effort: str | None,
    max_output_tokens: int | None,
    request_id: str | None,
    *,
    stream: bool,
) -> AsyncGenerator[dict[str, Any], None]:
    """Yield lifecycle events, or only the unabridged terminal event for sync."""
    response_id = request_id or generate_item_id("resp")
    output = _ResponseOutput(stream)
    created = create_response_created_event(response_id, model, output.seq.next())
    if stream:
        yield created

    error = None
    run = None
    limited = False
    try:
        async with prepare_execution(
            input_messages,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            max_output_tokens=max_output_tokens,
            request_id=response_id,
            tools=tools,
            llm_factory=create_llm_from_config,
            agent_factory=create_agent,
            event_stream=astream_agent_events,
            title_generator=generate_conversation_title,
            tags_generator=generate_conversation_tags,
        ) as run:
            messages = (
                []
                if run.ancillary_json is not None
                else convert_responses_input_to_langchain(input_messages, instructions)
            )
            async for event in run.events(messages, stream=stream):
                if event["type"] == "recursion_error":
                    error = {"type": "recursion_limit", "message": event["message"]}
                    break
                if event["type"] == "message_complete":
                    limited = run.finish_reason == "length"
                elif event["type"] == "tool_result":
                    query = output.sql_queries.pop(event.get("tool_call_id", ""), None)
                    if (
                        query
                        and not event.get("sources")
                        and event.get("status") != "error"
                    ):
                        # The SQL worker normally cached this parse. Keep a
                        # miss (e.g. disabled result cache) off the event loop.
                        info = await asyncio.to_thread(sql_metadata, query)
                        event = {**event, "sql_table": info.source_table}
                for packet in output.consume(event, limited):
                    yield packet
    except NoProviderConfigured as exc:
        error = {"type": "server_error", "message": str(exc)}
    except asyncio.TimeoutError:
        if not stream and current_request.get() is not None:
            raise
        error = {"type": "timeout", "message": "Request timed out"}
    except Exception as exc:
        logger.warning(
            "[RESPONSES %s] generation failed: %s", response_id, type(exc).__name__
        )
        error = {"type": "server_error", "message": "Response generation failed"}

    if error:
        observe("generation_errors")
    for packet in output.close_text(incomplete=bool(error) or limited):
        yield packet
    response = create_non_streaming_response(
        response_id,
        model,
        output.items,
        usage=run.usage if run is not None else None,
        error=error,
    )
    if stream:
        response["output"] = slim_output_items(output.items)
    response["created_at"] = created["response"]["created_at"]
    if limited and not error:
        response["status"] = "incomplete"
        response["incomplete_details"] = {"reason": "max_output_tokens"}
    yield {
        "type": f"response.{response['status']}",
        "sequence_number": output.seq.next(),
        "response": response,
    }


async def generate_responses_stream(
    input_messages: str | list[ResponseInputItem],
    model: str = "iris",
    instructions: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    max_output_tokens: int | None = None,
    request_id: str | None = None,
) -> AsyncGenerator[str, None]:
    """Stream Responses events. The HTTP route owns the final [DONE] frame."""
    async with aclosing(
        _response_events(
            input_messages,
            model,
            instructions,
            tools,
            temperature,
            reasoning_effort,
            max_output_tokens,
            request_id,
            stream=True,
        )
    ) as events:
        first = await anext(events)
        created = first["response"]
        yield format_sse_event(first)
        async for event in events:
            try:
                frame = format_sse_event(event)
            except ValueError:
                # A provider-supplied tool name or call ID cannot be split or
                # shortened safely. End the stream before dispatching the call.
                failed = create_response_failed_event(
                    event["sequence_number"],
                    created["id"],
                    model,
                    {"type": "server_error", "message": "Invalid response item"},
                )
                failed["response"]["created_at"] = created["created_at"]
                yield format_sse_event(failed)
                return
            yield frame


async def generate_responses_sync(
    input_messages: str | list[ResponseInputItem],
    model: str = "iris",
    instructions: str | None = None,
    tools: list[dict[str, Any]] | None = None,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    max_output_tokens: int | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Collect the same ordered output without delta serialization or SSE limits."""
    async with aclosing(
        _response_events(
            input_messages,
            model,
            instructions,
            tools,
            temperature,
            reasoning_effort,
            max_output_tokens,
            request_id,
            stream=False,
        )
    ) as events:
        terminal = await anext(events)
        return terminal["response"]
