"""Session context assembly and summarization for the chat agent."""
# esdc/chat/context_manager.py

# Standard library
import json
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import Annotated, Any, TypedDict

# Third-party
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langgraph.graph.message import add_messages
from typing_extensions import NotRequired

from esdc.chat.query_classifier import RoutePlan, RoutingDecision, route_query
from esdc.chat.reporting import measured_actuals

# Local
from esdc.chat.token_counter import (
    estimate_messages_tokens,
    estimate_request_message_tokens,
)
from esdc.chat.tool_registry import canonical_tool_name

logger = logging.getLogger(__name__)


class _ConversationState(TypedDict):
    """LangGraph agent state with separate system_prompt field.

    Stores the system prompt separately from messages to prevent
    duplication across agent iterations via the add_messages reducer.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    system_prompt: str
    context_metadata: dict
    allowed_tools: list[str]
    tool_call_count: int
    routing_decision: NotRequired[RoutingDecision]
    selected_skill_names: NotRequired[tuple[str, ...]]


def build_routing_context(
    messages: Sequence[AnyMessage], *, max_chars: int = 2000
) -> str:
    """Return the nearest bounded prior-human context for per-invocation routing.

    The newest human request is intentionally excluded: callers pass it as the
    primary query. Only the single most recent prior human request is returned
    so an older topic or a compacted tool result cannot direct a follow-up.
    """
    skipped_newest_human = False
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            if not skipped_newest_human:
                skipped_newest_human = True
                continue
            text = _get_content_str(message.content).strip()
            if text:
                return text[-max_chars:]
    return ""


IDENTITY_PROMPT = "Identitas belum unik. Sebutkan nomor POD atau ID proyek."


def prior_identity_choice(
    messages: Sequence[AnyMessage], selected: str
) -> RoutePlan | None:
    """Recover the question after a stateless client replays a clarification.

    The choice is a lookup hint. Neither the replayed reply nor any previous
    tool result can meet the new turn's evidence requirements.
    """
    if not messages or not isinstance(messages[-1], HumanMessage):
        return None
    if not _identifier(selected) or len(messages) < 3:
        return None
    reply = messages[-2]
    if not isinstance(reply, AIMessage) or reply.tool_calls:
        return None
    prefix = IDENTITY_PROMPT + " Pilihan ID: "
    text = reply.text.strip()
    if not text.startswith(prefix) or not text.endswith("."):
        return None
    choices = text[len(prefix) : -1].split(", ")
    if not 1 <= len(choices) <= 5 or selected not in choices:
        return None
    plan = route_query(build_routing_context(messages))
    if isinstance(plan, RoutePlan) and "identity" in plan.required_evidence:
        return replace(plan, selected_identity=selected, follow_up=True)
    return None


def prior_document_read(messages: Sequence[AnyMessage]) -> RoutePlan | None:
    """Recover the last read from a caller-supplied, paired conversation history."""
    humans = 0
    results = {}
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            humans += 1
            if humans == 2:
                break
        elif humans == 1 and isinstance(message, ToolMessage):
            if message.tool_call_id and message.status == "success":
                results[message.tool_call_id] = message
        elif humans == 1 and isinstance(message, AIMessage):
            for call in reversed(message.tool_calls):
                result = results.get(call.get("id"))
                name = canonical_tool_name(call["name"])
                if (
                    not result
                    or name
                    not in {
                        "read_document",
                        "read_document_pages",
                        "read_document_section",
                    }
                    or (result.name and name != canonical_tool_name(result.name))
                    or not _identifier(call["args"].get("doc_id"))
                ):
                    continue
                plan = route_query(build_routing_context(messages))
                if isinstance(plan, RoutePlan):
                    # Chat and Responses replay only a call ID on tool results.
                    paired = result.model_copy(update={"name": name})
                    prior = observe_evidence({"messages": [message]}, plan, [paired])
                    if prior["routing_decision"].doc_id:
                        return prior["routing_decision"]
    return None


class AgentState(_ConversationState, total=False):
    """Turn state initialized by the agent, independent of retained history."""

    tool_signature_counts: dict[str, int]
    tool_execution_count: int
    tool_success_count: int
    seen_call_ids: list[str]
    external_handoff: bool
    can_expand_tools: bool
    access_scope: str
    candidate_ids: list[str]
    missing_evidence: list[str]
    ambiguous_identity: bool
    identity_choices: list[str]
    revision_pairs: list[tuple[str, str]]
    document_links: list[tuple[str, str]]
    read_pages: list[str]


def _identifier(value: Any) -> str | None:
    """Keep only opaque identifiers; never promote document prose into instructions."""
    if isinstance(value, (str, int)) and re.fullmatch(r"[\w.:-]{1,160}", str(value)):
        return str(value)
    return None


def observe_evidence(
    state: Mapping[str, Any], plan: RoutePlan, messages: Sequence[ToolMessage]
) -> dict[str, Any]:
    """Only dispatched, successful results can satisfy this turn's obligations."""
    missing = set(state.get("missing_evidence", plan.required_evidence))
    candidates = list(state.get("candidate_ids", []))
    ambiguous = state.get("ambiguous_identity", False)
    choices = list(state.get("identity_choices", []))
    revisions = list(state.get("revision_pairs", []))
    links = list(state.get("document_links", []))
    pages = list(state.get("read_pages", []))
    calls = getattr(state["messages"][-1], "tool_calls", ())
    arguments = {c["id"]: c["args"] for c in calls}
    for message in messages:
        if ambiguous:
            # Another call in the same batch cannot choose on the user's behalf.
            break
        name = canonical_tool_name(message.name or "")
        args = arguments.get(message.tool_call_id, {})
        text = message.text.strip()
        try:
            raw = json.loads(text)
        except (ValueError, RecursionError):
            raw = None
        data = raw if isinstance(raw, dict) else {}
        if (
            name == "aggregate_documents"
            and message.status == "success"
            and data.get("status") in ("success", "no_results", "ok", None)
            and not data.get("error")
            and type(data.get("count")) is int
            and data["count"] >= 0
        ):
            missing.discard("document_count")
            continue
        if name == "explore_entity" and (
            data.get("other_matches")
            or data.get("status") == "ambiguous"
            or data.get("evidence_status") == "ambiguous"
        ):
            ambiguous = True
            choices = [
                identifier
                for item in (data.get("candidates") or [])[:5]
                if isinstance(item, dict)
                and (identifier := _identifier(item.get("entity_id")))
            ]
            revisions, links, pages, candidates = [], [], [], []
            plan = replace(
                plan,
                selected_identity=None,
                doc_id=None,
                document_version=None,
                location=None,
            )
            missing.update(plan.required_evidence)
            continue
        if (
            message.status != "success"
            or message.response_metadata.get("inconclusive")
            or not text
            or text in ("{}", "[]", "null")
            or data.get("status") not in (None, "success", "ok")
            or data.get("error")
            or data.get("results") == []
        ):
            continue
        if name == "knowledge_traversal":
            if all(
                args.get("topic") == req.topic
                and (
                    not req.entity
                    or re.search(rf"(?<!\w){re.escape(req.entity)}(?!\w)", text, re.I)
                )
                for req in plan.required_knowledge
            ):
                missing.discard("rule")
        elif name == "explore_entity":
            if plan.as_of and args.get("as_of") != plan.as_of:
                continue
            entity = data.get("entity")
            if isinstance(entity, dict) and (
                key := _identifier(entity.get("entity_id"))
            ):
                if plan.selected_identity and plan.selected_identity != key:
                    if plan.follow_up:
                        continue
                    missing.update(set(plan.required_evidence) - {"identity"})
                    candidates.clear()
                    revisions, links, pages = [], [], []
                    plan = replace(
                        plan, doc_id=None, document_version=None, location=None
                    )
                plan = replace(plan, selected_identity=key)
                ambiguous = False
                choices = []
                missing.discard("identity")
                related = data.get("related", {})
                for ref in message.response_metadata.get("sources") or []:
                    if not isinstance(ref, dict):
                        continue
                    source = _identifier(ref.get("src_id"))
                    target = _identifier(ref.get("dst_id"))
                    if not source or not target or ref.get("method") == "llm_extracted":
                        continue
                    pair = (source, target)
                    if (
                        ref.get("rel") == "REVISES"
                        and key in pair
                        and not ref.get("order_unknown")
                        and ref.get("time_status") != "unknown"
                        and pair not in revisions
                    ):
                        revisions.append(pair)
                    if (
                        ref.get("rel") == "ABOUT_POD"
                        and ref.get("method")
                        in {"pod_document_explicit", "letter_num_exact", "manual"}
                        and pair not in links
                    ):
                        links.append(pair)
                    if (
                        ref.get("src_type") == "document"
                        and ref.get("rel") in {"ABOUT_POD", "ABOUT_PROJECT"}
                        and source not in candidates
                        and len(candidates) < 32
                    ):
                        candidates.append(source)
                if (
                    isinstance(related, dict)
                    and any(
                        "revis" in k.lower()
                        and isinstance(edges, list)
                        and any(
                            isinstance(e, dict)
                            and e.get("direction")
                            and (e.get("entity_id") or e.get("target"))
                            for e in edges
                        )
                        for k, edges in related.items()
                    )
                    and not data.get("time_unknown")
                    and (revisions or not message.response_metadata.get("sources"))
                ):
                    missing.discard("revision")
        elif name in {"execute_sql", "simple_data_query", "strategic_analysis_data"}:
            if "identity" in missing:
                continue
            result = data.get("result")
            period = data.get("report_year")
            if isinstance(result, dict):
                period = result.get("report_year", period)
            if (
                plan.report_year
                and period is not None
                and str(plan.report_year) != str(period)
            ):
                continue
            if name == "execute_sql" and "identity" in plan.required_evidence:
                sql = str(args.get("query", ""))
                if plan.report_year and not re.search(rf"\b{plan.report_year}\b", sql):
                    continue
                if not re.search(
                    r"\b(?:project_id|pod_id|project_name|pod_name)\b", sql, re.I
                ):
                    continue
            if not data or any(
                data.get(k) for k in ("rows", "results", "data", "result", "answer")
            ):
                missing.discard("records")
                if (
                    "actuals" in missing
                    and name == "execute_sql"
                    and measured_actuals(
                        data,
                        text,
                        str(args.get("query", "")),
                        plan.selected_identity,
                        plan.report_year,
                        wells=plan.well_count,
                    )
                ):
                    missing.discard("actuals")
        elif name == "resolve_spatial":
            missing.discard("geometry")
        elif name == "semantic_search":
            missing.discard("narrative")
        elif name in {
            "search_documents",
            "read_document",
            "read_document_pages",
            "read_document_section",
        }:
            sources = (
                message.response_metadata.get("sources") or data.get("sources") or []
            )
            if not isinstance(sources, list):
                sources = []
            if name == "search_documents":
                rows = data.get("results", [])
                for row in [*sources, *(rows if isinstance(rows, list) else [])]:
                    if (
                        isinstance(row, dict)
                        and (doc_id := _identifier(row.get("doc_id")))
                        and doc_id not in candidates
                        and len(candidates) < 32
                    ):
                        candidates.append(doc_id)
                continue
            doc = data.get("document", data.get("result", data))
            if not isinstance(doc, dict):
                continue
            ref = next(
                (s for s in sources if isinstance(s, dict) and s.get("doc_id")), {}
            )
            doc_id = _identifier(doc.get("doc_id") or ref.get("doc_id"))
            if not doc_id or args.get("doc_id", doc_id) != doc_id:
                continue
            if ref and doc_id != ref["doc_id"]:
                continue
            if not any(doc.get(k) for k in ("markdown", "text", "pages", "content")):
                continue
            version = _identifier(
                ref.get("markdown_sha256") or doc.get("markdown_sha256")
            )
            if (
                plan.follow_up
                and plan.doc_id
                and "revision_pages" not in plan.required_evidence
                and (
                    doc_id != plan.doc_id
                    or (plan.document_version and version != plan.document_version)
                )
            ):
                continue
            location = next(
                (
                    f"{k}={v}"
                    for k in ("section_id", "start_page", "start_char", "offset")
                    if (v := _identifier(ref.get(k, doc.get(k))))
                ),
                None,
            )
            plan = replace(
                plan, doc_id=doc_id, document_version=version, location=location
            )
            if (
                version
                and type(ref.get("start_page")) is int
                and ref["start_page"] > 0
                and ref.get("quote_sha256")
                and doc_id not in pages
            ):
                pages.append(doc_id)
            missing.discard("document_read")
    if "revision_pages" in missing:
        # A document linked to both PODs is insufficient for a comparison.
        by_pod: dict[str, set[str]] = {}
        for doc_id, pod_id in links:
            if doc_id in pages:
                by_pod.setdefault(pod_id, set()).add(doc_id)
        if any(
            by_pod.get(new) and by_pod.get(old) and len(by_pod[new] | by_pod[old]) > 1
            for new, old in revisions
        ):
            missing.discard("revision_pages")
    return {
        "routing_decision": plan,
        "missing_evidence": sorted(missing),
        "candidate_ids": candidates,
        "ambiguous_identity": ambiguous,
        "identity_choices": choices,
        "revision_pairs": revisions,
        "document_links": links,
        "read_pages": pages,
    }


class ContextBudgetError(ValueError):
    """The required prompt, question, schemas and reserve exceed the window."""


def _message_groups(messages: Sequence[AnyMessage]) -> list[list[AnyMessage]]:
    """Keep each assistant call batch and all its results as one unit."""
    groups: list[list[AnyMessage]] = []
    i = 0
    while i < len(messages):
        message = messages[i]
        if not isinstance(message, AIMessage) or not message.tool_calls:
            i += 1
            if isinstance(message, ToolMessage):
                continue  # Orphan result from incomplete client history.
            if isinstance(message, AIMessage) and (
                not message.content or message.invalid_tool_calls
            ):
                continue
            groups.append([message])
            continue

        # Responses clients may supply several adjacent function_call items
        # followed by their outputs. Match by ID, even for reordered results.
        pending: list[AIMessage] = []
        while i < len(messages):
            call = messages[i]
            if not isinstance(call, AIMessage) or not call.tool_calls:
                break
            pending.append(call)
            i += 1
        results: dict[str, ToolMessage] = {}
        while i < len(messages):
            result = messages[i]
            if not isinstance(result, ToolMessage):
                break
            results[result.tool_call_id] = result
            i += 1
        for call in pending:
            ids = [tc.get("id") or "" for tc in call.tool_calls]
            if call.invalid_tool_calls or len(set(ids)) != len(ids):
                continue
            if all(key and key in results for key in ids):
                groups.append([call, *(results.pop(key) for key in ids)])
    return groups


def _fit_tool_results(
    group: list[AnyMessage],
    costs: list[int],
    budget: int,
    count: Callable[[AnyMessage], int],
) -> list[AnyMessage]:
    """Make bounded, valid JSON previews while preserving all call IDs and args."""
    budget -= costs[0]  # The complete AIMessage is mandatory for this batch.
    fitted = group.copy()
    # Keep small results intact and share the rest among the larger results.
    indices = sorted(range(1, len(group)), key=costs.__getitem__)
    for n, index in enumerate(indices):
        allowance = budget // (len(indices) - n)
        cost = costs[index]
        if cost > allowance:
            tool = group[index]
            text = _get_content_str(tool.content)
            size = min(len(text), max(0, allowance * 4))
            while True:
                preview: dict[str, bool | str] = {"truncated": True}
                if size:
                    preview["preview"] = text[:size]
                candidate = tool.model_copy(
                    update={"content": json.dumps(preview, ensure_ascii=False)}
                )
                cost = count(candidate)
                if cost <= allowance:
                    fitted[index] = candidate
                    break
                if not size:
                    return []  # Even the call and markers cannot fit together.
                size //= 2
        budget -= cost
    return fitted


def fit_model_context(
    messages: Sequence[AnyMessage],
    *,
    context_length: int,
    schema_tokens: int = 0,
    output_reserve: int = 0,
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    token_cache: dict[str, int] | None = None,
) -> list[AnyMessage]:
    """Fit a transient request after assembling all dynamic system instructions.

    Keep every system message and the latest human question verbatim. Prefer
    recent complete turns and tool batches. Never overwrite LangGraph history,
    usage, or loop counters. Reuse ``token_cache`` only within one request.

    Raises:
        ContextBudgetError: The invariant part of the request cannot fit.
    """
    if context_length <= 0 or schema_tokens < 0 or output_reserve < 0:
        raise ContextBudgetError(
            "Invalid context length, schema cost or output reserve"
        )
    remaining = context_length - schema_tokens - output_reserve
    if remaining <= 0:
        raise ContextBudgetError(
            f"Tool schemas ({schema_tokens}) and output reserve ({output_reserve}) "
            f"leave no space in the context window ({context_length} tokens)."
        )
    count = partial(
        estimate_request_message_tokens,
        provider_type=provider_type,
        model=model,
        base_url=base_url,
        token_cache=token_cache,
    )
    groups = _message_groups(messages)
    question = next(
        (
            i
            for i in reversed(range(len(groups)))
            if isinstance(groups[i][0], HumanMessage)
        ),
        -1,
    )
    kept = {
        i: group
        for i, group in enumerate(groups)
        if i == question or isinstance(group[0], SystemMessage)
    }
    required = sum(count(group[0]) for group in kept.values()) + 3  # reply framing
    remaining -= required
    if remaining < 0:
        raise ContextBudgetError(
            f"Context window ({context_length} tokens) cannot fit system instructions "
            f"and current question ({required}), tool schemas ({schema_tokens}) "
            f"and output reserve ({output_reserve})."
        )

    for i in reversed(range(len(groups))):
        if i in kept:
            continue
        group = groups[i]
        costs = [count(message) for message in group]
        total = sum(costs)
        if total <= remaining:
            kept[i] = group
            remaining -= total
            continue

        if i > question and len(group) > 1:
            kept[i] = _fit_tool_results(group, costs, remaining, count)
        # Do not start a retained past turn with an answer to an omitted question.
        for j in range(i + 1, question):
            if isinstance(groups[j][0], HumanMessage):
                break
            if not isinstance(groups[j][0], SystemMessage):
                kept.pop(j, None)
        break

    return [message for i in range(len(groups)) for message in kept.get(i, ())]


def _get_content_str(content: str | list[str | dict[str, Any]] | None) -> str:
    """Extract string from content that can be str or list."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return " ".join(parts)
    return str(content)


class ContextManager:
    """Manages conversation context using hybrid strategy with proactive compaction.

    Strategy:
    - Monitor token usage proactively (trigger at 75% threshold)
    - Keep last N messages verbatim (exact context)
    - Summarize older messages into condensed form
    - Preserve key facts, queries, and user intent
    """

    def __init__(
        self,
        max_tokens: int = 6000,
        compaction_threshold: float = 0.75,
        recent_messages: int = 6,
        provider_type: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
    ):
        """Initialize context manager with token budget and compaction settings."""
        self.max_tokens = max_tokens
        self.compaction_threshold = int(max_tokens * compaction_threshold)
        self.recent_messages = recent_messages
        self.compaction_count = 0
        self.provider_type = provider_type
        self.model = model
        self.base_url = base_url

    def should_compact(
        self,
        messages: Sequence[AnyMessage],
        system_prompt: str = "",
    ) -> bool:
        """Check if compaction is needed (proactive at 75%)."""
        if not messages:
            return False
        token_count = self._estimate_tokens(messages, system_prompt)
        return token_count >= self.compaction_threshold

    def manage_context(
        self,
        messages: Sequence[AnyMessage],
        force: bool = False,
        system_prompt: str = "",
    ) -> tuple[list[AnyMessage], dict]:
        """Apply hybrid compaction if needed.

        Args:
            messages: Conversation messages
            force: Always compact regardless of threshold
            system_prompt: System prompt content (included in token budget)

        Returns:
            Tuple of (managed_messages, metadata)
            metadata includes: was_compacted, original_count, summary_info
        """
        if not messages:
            return list(messages), {"was_compacted": False}

        # Proactive check: include system prompt in token budget
        if not force and not self.should_compact(messages, system_prompt):
            return list(messages), {"was_compacted": False}

        self.compaction_count += 1
        return self._hybrid(messages, system_prompt)

    def _hybrid(
        self,
        messages: Sequence[AnyMessage],
        system_prompt: str = "",
    ) -> tuple[list[AnyMessage], dict]:
        """Hybrid: Keep recent exact + summarized older."""
        # Retain instructions, replacing the previous automatic summary so it
        # cannot grow into an unbounded set of mandatory system messages.
        system_messages = [
            m
            for m in messages
            if isinstance(m, SystemMessage)
            and not m.response_metadata.get("esdc_context_summary")
        ]
        other_messages = [m for m in messages if not isinstance(m, SystemMessage)]

        # A checkpoint boundary can land between two answers to the same
        # assistant batch. Keep the full batch and the current question.
        split = max(0, len(other_messages) - max(1, self.recent_messages))
        for i in reversed(range(len(other_messages))):
            if isinstance(other_messages[i], HumanMessage):
                split = min(split, i)
                break
        while split and isinstance(other_messages[split], ToolMessage):
            split -= 1
        recent = other_messages[split:]
        older = other_messages[:split]

        if not older:
            return list(messages), {"was_compacted": False}

        # Create summary of older messages
        summary = self._create_summary(older)

        managed = [
            *system_messages,
            SystemMessage(
                response_metadata={"esdc_context_summary": True},
                content=(
                    "[Context automatically compacted to manage token usage. "
                    f"Previous conversation summary below:]\n\n{summary}\n\n"
                    f"[End of summary. Recent {len(recent)} messages follow verbatim:]"
                ),
            ),
            *recent,
        ]

        metadata = {
            "was_compacted": True,
            "original_count": len(messages),
            "new_count": len(managed),
            "summarized_count": len(older),
            "recent_kept": len(recent),
            "summary_preview": summary[:200] + "..." if len(summary) > 200 else summary,
        }

        return managed, metadata

    def _create_summary(self, messages: Sequence[AnyMessage]) -> str:
        """Create intelligent summary of older messages."""
        summary_parts = []

        for msg in messages:
            if isinstance(msg, HumanMessage):
                content_str = _get_content_str(msg.content)
                content = (
                    content_str[:80] + "..." if len(content_str) > 80 else content_str
                )
                summary_parts.append(f"User asked: {content}")

            elif isinstance(msg, ToolMessage):
                summary_parts.append(f"Tool status: {msg.status}")

            elif isinstance(msg, AIMessage):
                if msg.tool_calls:
                    tool_names = [tc.get("name", "unknown") for tc in msg.tool_calls]
                    summary_parts.append(f"AI used tools: {', '.join(tool_names)}")
                elif msg.content:
                    content_str = _get_content_str(msg.content)
                    content = (
                        content_str[:60] + "..."
                        if len(content_str) > 60
                        else content_str
                    )
                    summary_parts.append(f"AI responded: {content}")

        return "\n".join(summary_parts[-10:])  # Keep last 10 significant actions

    def _estimate_tokens(
        self,
        messages: Sequence[AnyMessage],
        system_prompt: str = "",
    ) -> int:
        """Estimate token count with the configured provider strategy.

        Counts tokens from all message types including:
        - System prompt (passed separately, not duplicated in messages)
        - HumanMessage/AIMessage/SystemMessage content in messages
        - ToolMessage content (can be very large, 100K+ chars)
        - AIMessage tool_calls arguments
        """
        return estimate_messages_tokens(
            messages,
            system_prompt=system_prompt,
            provider_type=self.provider_type,
            model=self.model,
            base_url=self.base_url,
        )


def estimate_tokens(
    messages: Sequence[AnyMessage],
    system_prompt: str = "",
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> int:
    """Estimate token count from messages list.

    Public API for calculating tokens from messages in state.
    Uses the same provider-aware algorithm as ContextManager._estimate_tokens.
    Includes system prompt in the token budget.

    Args:
        messages: List of messages to estimate tokens for
        system_prompt: Optional system prompt content
        provider_type: Optional provider type for tokenizer selection
        model: Optional model name for tokenizer selection
        base_url: Optional provider URL for future tokenizer endpoints

    Returns:
        Estimated token count (system + messages)
    """
    return estimate_messages_tokens(
        messages,
        system_prompt=system_prompt,
        provider_type=provider_type,
        model=model,
        base_url=base_url,
    )


def manage_context_node(
    state: AgentState,
    context_length: int = 6000,
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> dict[str, Any]:
    """LangGraph node wrapper for context management.

    This node is called before the agent to proactively manage context.
    It includes the system prompt in the token budget.

    Args:
        state: LangGraph state with 'messages' key (and 'system_prompt')
        context_length: Maximum context length in tokens (default: 6000)
        provider_type: Optional provider type for tokenizer selection
        model: Optional model name for tokenizer selection
        base_url: Optional provider URL for future tokenizer endpoints

    Returns:
        State dict with managed messages and context metadata
    """
    messages = state.get("messages", [])
    system_prompt = state.get("system_prompt", "")

    # Strip empty assistant messages that cause death spiral
    filtered = []
    removals: list[RemoveMessage] = []
    for m in messages:
        if isinstance(m, AIMessage) and not m.content and not m.tool_calls:
            logger.warning("[CONTEXT] Removing empty AIMessage from history")
            message_id = m.id
            if message_id is not None:
                removals.append(RemoveMessage(id=message_id))
            continue
        filtered.append(m)
    messages = filtered

    if not messages:
        return {"messages": removals, "context_metadata": {"was_compacted": False}}

    manager = ContextManager(
        max_tokens=context_length,
        compaction_threshold=0.75,
        recent_messages=6,
        provider_type=provider_type,
        model=model,
        base_url=base_url,
    )

    managed_messages, metadata = manager.manage_context(
        messages, system_prompt=system_prompt
    )

    # add_messages merges by id and never deletes, so emit RemoveMessage
    # for every original state message that compaction dropped.
    kept_ids = {m.id for m in managed_messages if getattr(m, "id", None)}
    for m in messages:
        if getattr(m, "id", None) and m.id not in kept_ids:
            removals.append(RemoveMessage(id=m.id))

    return {
        "messages": removals + list(managed_messages),
        "context_metadata": metadata,
    }
