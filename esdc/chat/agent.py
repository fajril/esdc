"""LangGraph chat agent: graph state, model requests and tool dispatch."""

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph

from esdc.chat.context_manager import (
    IDENTITY_PROMPT,
    AgentState,
    ContextBudgetError,
    build_routing_context,
    fit_model_context,
    manage_context_node,
    observe_evidence,
    prior_document_read,
    prior_identity_choice,
)
from esdc.chat.evidence import access_scope
from esdc.chat.openterminal import get_openterminal_tools
from esdc.chat.prompts import get_system_prompt
from esdc.chat.query_classifier import (
    NAVIGATION_TOOLS,
    QueryType,
    RoutePlan,
    format_classification_for_prompt,
    route_query,
)
from esdc.chat.skills import (
    discover_skills,
    inject_skills_into_prompt,
    select_skills_for_route,
)
from esdc.chat.skills.strategic import strategic_analysis_data
from esdc.chat.smart_query import simple_data_query
from esdc.chat.tool_binding import ToolBindings, model_options, output_reserve
from esdc.chat.tool_dispatch import (
    LIMIT_MESSAGE,
    MAX_TOOL_CALLS,
    _count_executed_tool_signatures,
    dispatch,
    normalize_calls,
)
from esdc.chat.tool_dispatch import _tool_call_signature as _tool_call_signature
from esdc.chat.tool_names import ToolNameMap
from esdc.chat.tool_output import MAX_TOOL_RESULT_CHARS as MAX_TOOL_RESULT_CHARS
from esdc.chat.tool_registry import INTERNAL_TOOL_NAMES, canonical_tool_name
from esdc.chat.tools import (
    aggregate_documents,
    entity_resolver,
    execute_sql,
    explore_entity,
    get_document_structure,
    get_recommended_table,
    get_resources_columns,
    get_schema,
    get_timeseries_columns,
    knowledge_traversal,
    list_tables,
    read_document,
    read_document_pages,
    read_document_section,
    resolve_spatial,
    resolve_uncertainty_level,
    search_documents,
    search_problem_cluster,
    search_within_document,
    semantic_search,
)
from esdc.llm_text import strip_thinking_tags
from esdc.metrics import current_request, observe, resource_slot

logger = logging.getLogger(__name__)

_EVIDENCE_LABELS = {
    "identity": "identitas POD/proyek",
    "revision": "arah dan sumber revisi",
    "revision_pages": "halaman surat yang terkait dengan masing-masing revisi",
    "document_read": "isi surat atau dokumen pada revisi yang dimaksud",
    "document_count": "jumlah dokumen unik",
    "records": "data laporan untuk periode yang diminta",
    "actuals": "realisasi proyek (target atau NULL tidak membuktikan realisasi)",
    "rule": "aturan KSMI untuk kode yang diminta",
    "narrative": "narasi proyek",
    "geometry": "geometri lokasi",
}


class _GraphState(AgentState, total=False):
    """Additional per-run data; all fields are reset on a new invocation."""

    strategy: str
    query_type: str
    initial_tools: list[str]
    compact_prompt: str
    synthesizing: bool
    tool_rounds: int
    token_cache: dict[str, int]


def _detect_context_length(llm: BaseChatModel) -> int:
    """Use provider metadata or local defaults; never repeat provider discovery."""
    models = model_options(llm)
    if models[0] is not llm:
        return min(_detect_context_length(model) for model in models)
    length = getattr(llm, "_esdc_context_length", None)
    if isinstance(length, int) and length > 0:
        return length

    from esdc.providers import get_provider
    from esdc.providers.base import DEFAULT_CONTEXT_LENGTH

    provider_name = getattr(llm, "_esdc_provider_type", None)
    if not provider_name:
        # Legacy callers can pass an SDK model directly.
        provider_name = {
            "ChatOllama": "ollama",
            "ChatOpenAI": "openai",
            "AzureChatOpenAI": "azure_openai",
            "ChatAnthropic": "anthropic",
            "ChatGoogleGenerativeAI": "google",
            "ChatGroq": "groq",
        }.get(type(llm).__name__)
    provider = get_provider(provider_name) if provider_name else None
    if provider:
        model = (
            getattr(llm, "_esdc_model_name", None)
            or getattr(llm, "model_name", None)
            or getattr(llm, "model", None)
            or getattr(llm, "azure_deployment", "")
        )
        return provider.get_context_length(model) or DEFAULT_CONTEXT_LENGTH
    return DEFAULT_CONTEXT_LENGTH


def _merge_allowed_tools(
    classifier_tools: list[str], conditional_tool_names: set[str]
) -> list[str]:
    """Keep graph-specific tools that the classifier cannot know about."""
    return sorted(set(classifier_tools) | conditional_tool_names)


async def _invoke(model: Runnable, messages: list[AnyMessage]) -> AIMessage:
    async with resource_slot("llm"):
        observe("model_invocation_count")
        start = time.perf_counter()
        try:
            return await asyncio.wait_for(model.ainvoke(messages), timeout=120)
        finally:
            observe("model_invocation_ms", (time.perf_counter() - start) * 1000)


async def _generate_label(
    llm: BaseChatModel, user_query: str, field: str, instruction: str, limit: int
) -> str:
    try:
        response = await _invoke(
            llm,
            [
                SystemMessage(
                    content=(
                        f"{instruction} Respond in the same language as the query. "
                        f'Only JSON, no Markdown: {{"{field}": "..."}}.'
                    )
                ),
                HumanMessage(content=user_query[:4096]),
            ],
        )
        raw = getattr(response, "text", response.content)
        text = strip_thinking_tags(str(raw).strip())
        value = text.strip().strip("\"'")
        start, end = text.find("{"), text.rfind("}")
        if 0 <= start < end:
            try:
                parsed = json.loads(text[start : end + 1])
                label = parsed.get(field)
                if isinstance(label, list) and field == "tags":
                    label = ", ".join(str(item) for item in label[:3])
                if isinstance(label, str):
                    value = label
            except ValueError:
                pass
    except Exception as exc:
        logger.warning(
            "Conversation %s generation failed: %s", field, type(exc).__name__
        )
        if isinstance(exc, asyncio.TimeoutError) and current_request.get() is not None:
            raise
        value = user_query.strip()
    return value if len(value) <= limit else value[: limit - 3] + "..."


async def generate_conversation_title(llm: BaseChatModel, user_query: str) -> str:
    """Generate a title in the query's language, bounded to 50 characters."""
    return await _generate_label(
        llm, user_query, "title", "Write a short conversation title (max 50 chars).", 50
    )


async def generate_conversation_tags(llm: BaseChatModel, user_query: str) -> str:
    """Generate one to three comma-separated tags, bounded to 100 characters."""
    return await _generate_label(
        llm, user_query, "tags", "Give 1-3 broad comma-separated topic tags.", 100
    )


def _latest_human_text(messages: list[AnyMessage]) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.text)
    return ""


def _single_system(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Qwen templates require all text instructions in a single leading turn."""
    instructions = []
    others = []
    for msg in messages:
        if isinstance(msg, SystemMessage) and isinstance(msg.content, str):
            if msg.content:
                instructions.append(msg.content)
        else:
            others.append(msg)
    return [SystemMessage(content="\n\n".join(instructions)), *others]


def _model_messages(
    state: _GraphState, prompt: str, single_system: bool
) -> list[AnyMessage]:
    now = datetime.now(timezone(timedelta(hours=7))).strftime("%Y-%m-%d %H:%M WIB")
    messages: list[AnyMessage] = [
        SystemMessage(content=f"{prompt}\n\nCurrent datetime: {now}")
    ]
    messages.extend(
        msg
        for msg in state["messages"]
        if not (isinstance(msg, AIMessage) and not msg.content and not msg.tool_calls)
    )
    if strategy := state.get("strategy"):
        messages.append(SystemMessage(content=strategy))
    if missing := state.get("missing_evidence"):
        messages.append(
            SystemMessage(
                content="Still required: "
                + ", ".join(missing)
                + ". Retrieve missing evidence or explain the limitation."
            )
        )
    attempts = state.get("tool_call_count", 0)
    if attempts >= MAX_TOOL_CALLS:
        messages.append(SystemMessage(content=LIMIT_MESSAGE))
    elif attempts >= 20:
        hint = (
            "Synthesize now unless another tool is essential."
            if attempts >= 35
            else "If there is enough evidence, give your answer now."
        )
        messages.append(
            SystemMessage(content=f"Used {attempts}/{MAX_TOOL_CALLS} tools. {hint}")
        )
    return _single_system(messages) if single_system else messages


def _default_tools() -> list[Any]:
    return [
        simple_data_query,
        strategic_analysis_data,
        entity_resolver,
        knowledge_traversal,
        explore_entity,
        resolve_spatial,
        semantic_search,
        search_documents,
        read_document,
        get_document_structure,
        search_within_document,
        read_document_section,
        read_document_pages,
        aggregate_documents,
        execute_sql,
        get_schema,
        list_tables,
        get_recommended_table,
        resolve_uncertainty_level,
        search_problem_cluster,
        get_timeseries_columns,
        get_resources_columns,
    ]


def _parallel_reads(tools: dict[str, Any]) -> set[str]:
    # Each of these owns a separate DB connection or is a pure lookup.
    # Shared knowledge graphs, embedders and sandbox commands stay serial.
    names = {
        tool.name
        for tool in (
            execute_sql,
            simple_data_query,
            entity_resolver,
            get_schema,
            list_tables,
            get_recommended_table,
            resolve_uncertainty_level,
            get_timeseries_columns,
            get_resources_columns,
            search_problem_cluster,
        )
    }
    return {
        name
        for name, tool in tools.items()
        if (getattr(tool, "metadata", None) or {}).get("read_only", name in names)
        is True
    }


def _essential_tools(query_type: str) -> set[str]:
    """Last resort for a window too small to fit the normal schema set."""
    if query_type == "DOCUMENT":
        return {"Document Search", "Document Reader", "Document Aggregator"}
    if query_type == "CONCEPTUAL":
        return {"SQL Executor", "Semantic Search", "Problem Cluster Search"}
    if query_type == "SPATIAL":
        return {"SQL Executor", "Spatial Resolver"}
    if query_type == "COMPLEX_FACTUAL":
        return {"SQL Executor", "Knowledge Traversal", "Entity Knowledge Explorer"}
    if query_type == "YEAR_TRANSITION":
        return {"SQL Executor", "Schema Inspector", "Timeseries Column Guide"}
    return {"SQL Executor", "Schema Inspector", "Entity Resolver", "Simple Data Query"}


def _smaller_tool_set(
    state: _GraphState, names: tuple[str, ...], conditional: set[str]
) -> tuple[str, ...]:
    """Keep a route to alternative evidence when a full retry exceeds the window."""
    kind = state.get("query_type", "")
    initial = set(state.get("initial_tools", names))
    verification = (
        {"Document Search", "Document Aggregator"}
        if kind == "DOCUMENT"
        else {"Entity Resolver", "Entity Knowledge Explorer", "Table Selector"}
    )
    for subset in (
        initial | verification,
        initial,
        _essential_tools(kind) | conditional,
    ):
        smaller = tuple(name for name in names if name in subset)
        if smaller and smaller != names:
            return smaller
    return ()


def create_agent(
    llm: BaseChatModel,
    tools: list | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    context_length: int | None = None,
    external_tool_names: set[str] | None = None,
    external_tools: list | None = None,
) -> Runnable:
    """Compile an agent with graph-local bindings and invocation-local counters.

    External calls are returned to the client. The graph completes the internal
    portion of that batch and stops until client results arrive on a new run.
    """
    window = (
        context_length if context_length is not None else _detect_context_length(llm)
    )
    reserve = output_reserve(llm, window)
    models = model_options(llm)
    primary = models[0]
    provider_type = getattr(primary, "_esdc_provider_type", None)
    model_name = getattr(primary, "_esdc_model_name", None)
    base_url = getattr(primary, "_esdc_base_url", None)
    single_system = any(
        not (name := getattr(model, "_esdc_model_name", None))
        or "qwen" in str(name).lower()
        for model in models
    )

    builtins = _default_tools()
    selected = builtins if tools is None else tools
    terminal = get_openterminal_tools() or []
    # Direct library callers may not have gone through categorize_tools.
    # Reserve both Python and display names for the server's implementations.
    reserved = INTERNAL_TOOL_NAMES
    client_tools = [tool for tool in external_tools or () if tool.name not in reserved]
    external = set(external_tool_names or ()) - reserved
    external.update(tool.name for tool in client_tools)
    renderers = {tool.name for tool in terminal}
    # Custom tools supplied explicitly by library callers have no classifier rule.
    conditional = {tool.name for tool in selected} - reserved
    all_tools = {tool.name: tool for tool in [*selected, *terminal, *client_tools]}
    parallel_reads = _parallel_reads(all_tools)
    # Providers such as OpenAI reject spaces in function names. Keep the
    # original objects for dispatch, classification and custom library agents.
    wire = ToolNameMap([*all_tools, *sorted(external)])
    schemas = dict(zip(all_tools, wire.wire_tools(all_tools.values()), strict=True))
    bindings = ToolBindings(llm, schemas)
    skills = discover_skills()
    full_prompt = get_system_prompt()
    short_prompt = get_system_prompt(simple=True)
    all_names = sorted(all_tools)
    registered = {canonical_tool_name(n): n for n in all_tools}

    def available(name: str) -> str:
        return registered.get(canonical_tool_name(name), name)

    def init_node(state: _GraphState, config: RunnableConfig) -> dict[str, Any]:
        messages = state["messages"]
        scope = hashlib.sha256(
            repr(
                (
                    access_scope.get(),
                    config.get("configurable", {}).get("access_scope"),
                    all_names,
                )
            ).encode()
        ).hexdigest()
        changed = state.get("access_scope", scope) != scope
        previous = state.get("routing_decision")
        removals = []
        if changed:
            last = next(
                (
                    i
                    for i in reversed(range(len(messages)))
                    if isinstance(messages[i], HumanMessage)
                ),
                len(messages),
            )
            removals = [RemoveMessage(id=m.id) for m in messages[:last] if m.id]
            messages = messages[last:]
            previous = None
        elif previous is None:
            previous = prior_document_read(messages)
        query = _latest_human_text(messages)
        decision = route_query(
            query,
            conversation_context=build_routing_context(messages),
            previous=previous if isinstance(previous, RoutePlan) else None,
        )
        if (
            isinstance(previous, RoutePlan)
            and isinstance(decision, RoutePlan)
            and state.get("ambiguous_identity")
            and query.strip() in state.get("identity_choices", [])
        ):
            # A bare ID answers the previous clarification. Require a fresh
            # lookup and all the supporting evidence for the original question.
            decision = replace(
                previous, selected_identity=query.strip(), follow_up=True
            )
        elif previous is None and not changed and isinstance(decision, RoutePlan):
            decision = prior_identity_choice(messages, query.strip()) or decision
        classification = decision.classification
        query_type = classification.query_type.name
        selected_skills = select_skills_for_route(decision, skills)
        compact = inject_skills_into_prompt(short_prompt, selected_skills)
        prompt = inject_skills_into_prompt(full_prompt, selected_skills)
        strategy = format_classification_for_prompt(classification)
        if decision.required_knowledge:
            requests = "; ".join(
                'topic="transition" without an entity; check the source row for '
                + str(item.entity)
                if item.topic == "transition"
                else f"topic={item.topic}, entity={item.entity}"
                for item in decision.required_knowledge
            )
            strategy += (
                f"\nMandatory first action: call Knowledge Traversal with {requests}."
            )
        if isinstance(decision, RoutePlan):
            if "revision_pages" in decision.required_evidence:
                strategy += (
                    "\nUse REVISES and ABOUT_POD at depth 2 on the resolved ID. "
                    "Read the supporting pages in both linked letters."
                )
            if "actuals" in decision.required_evidence:
                strategy += (
                    "\nSelect the raw measurement, resolved pod_id or project_id "
                    "and reporting date. For wells use pod_monitoring.well_total_real "
                    "and year(reported_date) AS report_year. Join pod_project via "
                    "pod_id_seq. Filter the resolved ID and WAP by equality. Never "
                    "coalesce missing values to targets or zero."
                )
            if decision.doc_id:
                strategy += (
                    f"\nRe-read doc_id={decision.doc_id}, "
                    f"version={decision.document_version}, "
                    f"last location={decision.location}; check exceptions and annexes."
                )
            if decision.selected_identity:
                strategy += f"\nPreviously resolved ID: {decision.selected_identity}."
            if decision.as_of:
                strategy += f"\nEffective as_of={decision.as_of}."
            if decision.report_year:
                strategy += f"\nReporting filter: report_year={decision.report_year}."
        names = [available(n) for n in decision.allowed_tools]
        # A custom graph may implement the simple lookup with SQL alone.
        if query_type == "SIMPLE_FACTUAL" and "simple_data_query" not in registered:
            names.append(available("SQL Executor"))
        extras = conditional.copy()
        if decision.visualization:
            extras.update(renderers)
        if classification.query_type == QueryType.AMBIGUOUS:
            extras.update(external)
        if tools is not None and not any(n in all_tools for n in names):
            # Preserve library discovery for custom graphs, without granting
            # navigation or sandbox capabilities outside their route.
            if query_type == "AMBIGUOUS":
                names = [
                    t.name
                    for t in selected
                    if canonical_tool_name(t.name)
                    not in (
                        *NAVIGATION_TOOLS,
                        "esdc_shell_executor",
                        "esdc_code_interpreter",
                    )
                ]
            elif isinstance(decision, RoutePlan):
                names = [
                    available(n)
                    for n in decision.deferred_tools
                    if canonical_tool_name(n) not in NAVIGATION_TOOLS
                ]
        allowed = [
            n
            for n in dict.fromkeys([*names, *sorted(extras)])
            if n in all_tools or n in external
        ]
        logger.debug(
            "route=%s skills=%s tools=%s",
            query_type,
            [(s.name, s.version) for s in selected_skills],
            [canonical_tool_name(n) for n in allowed if n in reserved],
        )

        updates: dict[str, Any] = {
            "system_prompt": prompt,
            "compact_prompt": compact,
            "strategy": strategy,
            "query_type": query_type,
            "routing_decision": decision,
            "access_scope": scope,
            "missing_evidence": list(decision.required_evidence)
            if isinstance(decision, RoutePlan)
            else [],
            "candidate_ids": [],
            "ambiguous_identity": False,
            "identity_choices": [],
            "document_links": [],
            "revision_pairs": [],
            "read_pages": [],
            "selected_skill_names": tuple(skill.name for skill in selected_skills),
            "can_expand_tools": not decision.required_knowledge,
            "initial_tools": allowed,
            "allowed_tools": allowed,
            "tool_call_count": 0,
            "tool_execution_count": 0,
            "tool_success_count": 0,
            "tool_rounds": 0,
            "tool_signature_counts": _count_executed_tool_signatures(messages),
            "seen_call_ids": [
                call["id"]
                for msg in messages
                if isinstance(msg, AIMessage)
                for call in msg.tool_calls
                if call.get("id")
            ],
            "external_handoff": False,
            "synthesizing": False,
            "token_cache": {},
        }
        # A persistent TUI thread also needs to discard old checkpoint history.
        # Never compact a pending client handoff, or store transient strategies
        # and nudges as part of the user's conversation.
        if (
            checkpointer is not None
            and messages
            and isinstance(messages[-1], HumanMessage)
        ):
            updates.update(
                manage_context_node(
                    {**state, "messages": messages, "system_prompt": prompt},
                    context_length=window,
                    provider_type=provider_type,
                    model=model_name,
                    base_url=base_url,
                )
            )
        if removals:
            updates["messages"] = [*removals, *updates.get("messages", [])]
        return updates

    async def agent_node(state: _GraphState) -> dict[str, Any]:
        if state.get("ambiguous_identity"):
            reason = IDENTITY_PROMPT
            if choices := state.get("identity_choices"):
                reason += " Pilihan ID: " + ", ".join(choices) + "."
            return {"messages": [AIMessage(content=reason)]}
        synthesizing = state.get("tool_call_count", 0) >= MAX_TOOL_CALLS
        allowed = state.get("allowed_tools", all_names)
        names = tuple(name for name in allowed if name in all_tools)
        if synthesizing:
            names = ()
        prompt = state.get("system_prompt") or full_prompt
        compact = state.get("compact_prompt") or short_prompt
        cache = dict(state.get("token_cache", {}))
        model, schema_tokens = await bindings.get(names)
        while True:
            messages = cast(
                list[AnyMessage],
                wire.messages_to_wire(_model_messages(state, prompt, single_system)),
            )
            try:
                fitted = await asyncio.to_thread(
                    fit_model_context,
                    messages,
                    context_length=window,
                    schema_tokens=schema_tokens,
                    output_reserve=reserve,
                    provider_type=provider_type,
                    model=model_name,
                    base_url=base_url,
                    token_cache=cache,
                )
                if state.get("tool_rounds") and not any(
                    isinstance(msg, ToolMessage) for msg in fitted
                ):
                    # Retrying a lookup with its entire result batch missing
                    # would just ask the same question again.
                    raise ContextBudgetError("Latest tool batch cannot fit")
                break
            except ContextBudgetError:
                logger.debug(
                    "route=%s fallback=context_budget", state.get("query_type")
                )
                if prompt != compact:
                    prompt = compact
                    continue
                if smaller := _smaller_tool_set(state, names, conditional):
                    names = smaller
                    model, schema_tokens = await bindings.get(names)
                    continue
                return {
                    "messages": [
                        AIMessage(
                            content="Konteks terlalu panjang. Persingkat pertanyaan "
                            "atau gunakan model dengan jendela konteks lebih besar."
                        )
                    ]
                }

        metadata = {
            "was_compacted": fitted != messages
            or bool(state.get("context_metadata", {}).get("was_compacted")),
            "original_count": len(messages),
            "new_count": len(fitted),
            "schema_tokens": schema_tokens,
            "output_reserve": reserve,
        }
        missing = state.get("missing_evidence", [])
        try:
            reply = await _invoke(model, fitted)
            if missing and reply.tool_calls:
                # Providers can include an unverified answer alongside a call.
                # Keep the call, including any provider-specific signatures.
                extra = dict(reply.additional_kwargs)
                extra.pop("reasoning_content", None)
                reply = reply.model_copy(
                    update={"content": "", "additional_kwargs": extra}
                )
            # A custom simple lookup can have a caller-defined result contract.
            custom_lookup = (
                state.get("query_type") == "SIMPLE_FACTUAL"
                and "simple_data_query" not in registered
            )
            if missing and not reply.tool_calls and not custom_lookup:
                logger.info(
                    "route=%s fallback=missing_evidence kinds=%s",
                    state.get("query_type"),
                    missing,
                )
                reply = AIMessage(
                    content="Belum dapat dipastikan. Bukti yang belum terverifikasi: "
                    + ", ".join(_EVIDENCE_LABELS.get(k, k) for k in missing)
                    + "."
                )
        except asyncio.TimeoutError:
            # Let the HTTP adapter mark an interrupted answer incomplete.
            if current_request.get() is not None:
                raise
            reply = AIMessage(
                content="Maaf, permintaan Anda memakan waktu terlalu lama untuk "
                "diproses. Silakan coba lagi atau sederhanakan pertanyaan Anda."
            )
        if not reply.content and not reply.tool_calls:
            reply = reply.model_copy(
                update={
                    "content": "Maaf, saya tidak dapat memproses permintaan Anda. "
                    "Silakan coba lagi."
                }
            )
        # add_messages replaces any message with the same ID. A provider that
        # recycles response IDs must not overwrite a previous tool-call batch.
        if reply.id and any(msg.id == reply.id for msg in state["messages"]):
            reply = reply.model_copy(update={"id": None})
        reply = cast(AIMessage, wire.message_from_wire(reply))
        reply, seen = normalize_calls(reply, state.get("seen_call_ids", []))
        return {
            "messages": [reply],
            "seen_call_ids": seen,
            "synthesizing": synthesizing,
            "allowed_tools": [
                *names,
                *(
                    n
                    for n in allowed
                    if n in external and n not in all_tools and not synthesizing
                ),
            ],
            "system_prompt": prompt,
            "context_metadata": metadata,
            "token_cache": cache,
        }

    def after_model(state: _GraphState) -> str:
        reply = state["messages"][-1]
        return "tools" if isinstance(reply, AIMessage) and reply.tool_calls else END

    async def tool_node(state: _GraphState) -> dict[str, Any]:
        start = time.perf_counter()
        plan = state.get("routing_decision")
        dispatch_state: AgentState = state
        if isinstance(plan, RoutePlan):
            known = set(state.get("candidate_ids", []))
            if plan.doc_id:
                known.add(plan.doc_id)
            # Reject an entire navigation operation in a mixed batch if one
            # call attempts to use a document outside this turn's candidates.
            blocked = {
                available(call["name"])
                for call in cast(AIMessage, state["messages"][-1]).tool_calls
                if canonical_tool_name(call["name"]) in NAVIGATION_TOOLS
                and str(call["args"].get("doc_id", "")) not in known
            }
            if blocked:
                dispatch_state = state.copy()
                dispatch_state["allowed_tools"] = [
                    n for n in state["allowed_tools"] if n not in blocked
                ]
        result = await dispatch(dispatch_state, all_tools, external, parallel_reads)
        logger.debug(
            "route=%s tools=%s latency_ms=%.1f",
            state.get("query_type"),
            [
                canonical_tool_name(m.name)
                for m in result["messages"]
                if m.name in reserved
            ],
            (time.perf_counter() - start) * 1000,
        )
        rounds = state.get("tool_rounds", 0) + 1
        result["tool_rounds"] = rounds
        if isinstance(plan, RoutePlan):
            if "actuals" in plan.required_evidence:
                observed = await asyncio.to_thread(
                    observe_evidence, state, plan, result["messages"]
                )
            else:
                observed = observe_evidence(state, plan, result["messages"])
            result.update(observed)
            plan = result["routing_decision"]
            navigation = {
                available(n)
                for n in plan.deferred_tools
                if canonical_tool_name(n) in NAVIGATION_TOOLS
            }
            if navigation and (plan.doc_id or result["candidate_ids"]):
                result["allowed_tools"] = sorted(
                    set(state["allowed_tools"]) | (navigation & all_tools.keys())
                )
        if state.get("can_expand_tools") and (
            rounds >= 2
            or any(
                msg.status == "error" or msg.response_metadata.get("inconclusive")
                for msg in result["messages"]
            )
        ):
            verification = {"Entity Resolver", "Schema Inspector", "Table Lister"}
            if state.get("query_type") in {"SIMPLE_FACTUAL", "COMPLEX_FACTUAL"}:
                verification.update(
                    {"SQL Executor", "Entity Knowledge Explorer", "Semantic Search"}
                )
            if isinstance(plan, RoutePlan):
                verification = {
                    available(n)
                    for n in plan.deferred_tools
                    if canonical_tool_name(n) not in NAVIGATION_TOOLS
                }
            logger.debug("route=%s fallback=verification", state.get("query_type"))
            result.update(
                can_expand_tools=False,
                allowed_tools=sorted(
                    set(state.get("initial_tools", state["allowed_tools"]))
                    | set(result.get("allowed_tools", state["allowed_tools"]))
                    | (verification & all_tools.keys())
                ),
                strategy=state.get("strategy", "")
                + "\nAnswer from the evidence if sufficient. "
                "Otherwise use the available tools to verify missing details.",
            )
        return result

    def after_tools(state: _GraphState) -> str:
        if state.get("external_handoff") or state.get("synthesizing"):
            return END
        return "agent"

    graph = (
        StateGraph(_GraphState)
        .add_node("init", init_node)
        .add_node("agent", agent_node)
        .add_node("tools", tool_node)
        .add_edge(START, "init")
        .add_edge("init", "agent")
        .add_conditional_edges("agent", after_model, ["tools", END])
        .add_conditional_edges("tools", after_tools, ["agent", END])
    )
    compiled = graph.compile(checkpointer=checkpointer)
    compiled._esdc_tool_name_map = wire  # type: ignore[attr-defined]
    return compiled
