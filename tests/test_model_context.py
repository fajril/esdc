"""Per-invocation budget and message integrity tests."""

import json

import pytest
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

from esdc.chat import token_counter
from esdc.chat.context_manager import (
    ContextBudgetError,
    ContextManager,
    fit_model_context,
)
from esdc.chat.token_counter import (
    estimate_request_message_tokens,
    estimate_schema_tokens,
    extract_usage_from_message,
)


def _cost(messages: list[AnyMessage]) -> int:
    return 3 + sum(map(estimate_request_message_tokens, messages))


def _call(*ids: str) -> AIMessage:
    return AIMessage(
        content="",
        tool_calls=[
            {"id": key, "name": "SQL Executor", "args": {"query": f"SELECT {i}"}}
            for i, key in enumerate(ids)
        ],
        usage_metadata={"input_tokens": 20, "output_tokens": 4, "total_tokens": 24},
    )


def test_budget_includes_dynamic_instructions_schemas_and_output_each_round():
    system = SystemMessage(content="system + current date")
    question = HumanMessage(content=[{"type": "text", "text": "current question"}])
    strategy = SystemMessage(content="classification")
    nudge = SystemMessage(content="now synthesize the results")
    old = [HumanMessage(content="earlier"), AIMessage(content="answer")]
    messages = [system, *old, question, strategy]
    schema = estimate_schema_tokens([{"name": "execute", "args": {"query": "SQL"}}])
    reserve = 64
    window = _cost(messages) + schema + reserve
    fitted = fit_model_context(
        messages, context_length=window, schema_tokens=schema, output_reserve=reserve
    )
    assert fitted == messages

    for extra_schema, extra_output in [(1, 0), (0, 1)]:
        assert fit_model_context(
            messages,
            context_length=window,
            schema_tokens=schema + extra_schema,
            output_reserve=reserve + extra_output,
        ) == [system, question, strategy]

    assert fit_model_context(
        [*messages, nudge],
        context_length=window,
        schema_tokens=schema,
        output_reserve=reserve,
    ) == [system, question, strategy, nudge]


def test_latest_batch_keeps_all_results_with_valid_previews_and_original_usage():
    question = HumanMessage(content="current")
    call = _call("large", "small")
    small = ToolMessage(content="23 MSTB", tool_call_id="small")
    large = ToolMessage(
        content=json.dumps({"data": '油"\n' * 100_000}, ensure_ascii=False),
        name="SQL Executor",
        tool_call_id="large",
        id="result",
        status="error",
    )
    history = [
        HumanMessage(content="earlier question"),
        _call("old"),
        ToolMessage(content="old data", tool_call_id="old"),
        AIMessage(content="old answer"),
        question,
        call,
        large,
        small,
    ]
    before = [m.model_copy(deep=True) for m in history]
    fitted = fit_model_context(
        history, context_length=410, schema_tokens=80, output_reserve=50
    )
    assert _cost(fitted) <= 280
    assert fitted[:2] == [question, call]
    assert fitted[3:] == [small]
    preview = fitted[2]
    assert isinstance(preview, ToolMessage)
    assert (preview.tool_call_id, preview.id, preview.status) == (
        "large",
        "result",
        "error",
    )
    data = json.loads(str(preview.content))
    assert data["truncated"] and str(large.content).startswith(data["preview"])
    assert history == before
    usage = extract_usage_from_message(fitted[1])
    assert usage and usage.total_tokens == 24


def test_no_half_batch_when_even_call_arguments_exceed_remaining_space():
    question = HumanMessage(content="latest question")
    call = _call("a", "b")
    call.tool_calls[0]["args"] = {"query": "x" * 100_000}
    messages = [
        question,
        call,
        ToolMessage(content="a", tool_call_id="a"),
        ToolMessage(content="b", tool_call_id="b"),
    ]
    assert fit_model_context(messages, context_length=100) == [question]


def test_checkpoint_compaction_preserves_batch_and_replaces_old_summary():
    question = HumanMessage(content="old")
    batch = [
        _call("a", "b"),
        ToolMessage(content="a", tool_call_id="a"),
        ToolMessage(content="b", tool_call_id="b"),
    ]
    new = HumanMessage(content="follow-up")
    manager = ContextManager(recent_messages=2)
    first, _ = manager.manage_context([question, *batch, new], force=True)
    assert first[1:] == [*batch, new]
    second, _ = manager.manage_context(
        [*first, AIMessage(content="answer"), HumanMessage(content="next")], force=True
    )
    assert sum(isinstance(msg, SystemMessage) for msg in second) == 1


@pytest.mark.parametrize(
    "raw",
    [
        {"token_usage": {"prompt_tokens": 10, "completion_tokens": 5}},
        {
            "usageMetadata": {
                "promptTokenCount": 10,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 2,
                "totalTokenCount": 15,
            }
        },
        {"usage_metadata": {"prompt_token_count": 10, "candidates_token_count": 5}},
    ],
)
def test_provider_specific_usage_metadata(raw):
    usage = extract_usage_from_message(AIMessage(content="ok", response_metadata=raw))
    assert usage and (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (
        10,
        5,
        15,
    )


def test_client_history_matches_adjacent_calls_by_id_and_omits_incomplete_batches():
    question = HumanMessage(content="resume")
    a, b = _call("a"), _call("b")
    ra = ToolMessage(content="result a", tool_call_id="a")
    rb = ToolMessage(content="result b", tool_call_id="b")
    messages = [
        question,
        AIMessage(content=""),
        ToolMessage(content="orphan", tool_call_id="orphan"),
        _call("incomplete", "missing"),
        ToolMessage(content="partial", tool_call_id="incomplete"),
        a,
        b,
        rb,
        ra,
        _call("dangling"),
    ]
    assert fit_model_context(messages, context_length=1024) == [question, a, ra, b, rb]


def test_many_tiny_turns_have_framing_cost_and_current_question_survives():
    messages: list[AnyMessage] = []
    for _ in range(500):
        messages.extend([HumanMessage(content="?"), AIMessage(content="!")])
    messages.append(HumanMessage(content="current question"))
    fitted = fit_model_context(messages, context_length=128)
    assert 1 < len(fitted) < 40
    assert fitted == messages[-len(fitted) :]
    assert isinstance(fitted[0], HumanMessage)
    assert _cost(fitted) <= 128


def test_schema_and_output_can_exhaust_window_before_counting_the_prompt():
    with pytest.raises(ContextBudgetError, match="leave no space"):
        fit_model_context(
            [HumanMessage(content="question")],
            context_length=512,
            output_reserve=128,
            schema_tokens=384,
        )


@pytest.mark.parametrize("role", [HumanMessage, SystemMessage])
def test_oversize_required_messages_fail_without_silently_truncating_or_leaking(role):
    messages = [SystemMessage(content="system"), HumanMessage(content="question")]
    messages.append(role(content="secret" * 100_000))
    with pytest.raises(ContextBudgetError, match="current question") as exc:
        fit_model_context(messages, context_length=4096)
    assert "secret" not in str(exc.value)


def test_request_cache_reuses_unchanged_text_across_rounds_only(monkeypatch):
    encoded: list[str] = []

    def count(text, model):
        encoded.append(text)
        return len(text)

    monkeypatch.setattr(token_counter, "_tiktoken_count", count)
    cache: dict[str, int] = {}
    schemas = [{"name": "tool", "description": "油"}]
    serialized = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
    schema = estimate_schema_tokens(schemas, "openai", "gpt-4o", token_cache=cache)
    assert schema == estimate_schema_tokens(
        serialized, "openai", "gpt-4o", token_cache=cache
    )
    assert encoded == [serialized]

    def fit(messages, model="gpt-4o"):
        return fit_model_context(
            messages,
            context_length=2048,
            schema_tokens=schema,
            provider_type="openai",
            model=model,
            token_cache=cache,
        )

    question = HumanMessage(content="private question", id="question")
    prompt = SystemMessage(content="prompt")
    fit([prompt, question])
    encoded.clear()
    call = _call("x")
    result = ToolMessage(content="result", tool_call_id="x")
    fit([prompt, question, call, result])
    assert "prompt" not in encoded and question.content not in encoded
    assert "result" in encoded and any("SELECT 0" in text for text in encoded)

    encoded.clear()
    question.content = "changed"
    fit([prompt, question, call, result])
    assert encoded == ["changed"]
    fit([prompt, question], model="different-model")
    assert "prompt" in encoded
    assert "private question" not in json.dumps(cache)


def test_repetitive_text_is_encoded_in_bounded_ordinary_chunks(monkeypatch):
    sizes = []

    class Encoding:
        def encode_ordinary(self, text):
            sizes.append(len(text))
            return range(len(text))

    monkeypatch.setattr(token_counter, "_get_tiktoken_encoding", lambda _: Encoding())
    content = "油" * 1_000_000 + "<|endoftext|>"
    assert token_counter.estimate_text_tokens(content, "openai") == len(content)
    assert max(sizes) <= 4096
    assert len(sizes) < 10
