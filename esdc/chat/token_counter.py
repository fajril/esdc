"""Token counting helpers for context window management."""
# esdc/chat/token_counter.py

# Standard library
import hashlib
import json
import os
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

# Third-party
from langchain_core.messages import AIMessage, AnyMessage, ToolMessage

TOKEN_CHARS_PER_TOKEN = 4
_TOKEN_CACHE_LIMIT = 2048
_TOKEN_CHUNK_CHARS = 512

TokenCountSource = Literal[
    "provider_usage",
    "tiktoken",
    "heuristic",
]
TokenCountConfidence = Literal["exact", "estimated"]

_OPENAI_FAMILY_PREFIXES = ("gpt-", "o1", "o3", "o4")
_OPENAI_FAMILY_MARKERS = ("openai/", "chatgpt")

# tiktoken_ext.openai_public verifies these SHA-256s and re-downloads missing
# or damaged files synchronously. Check before asking it to load a vocabulary.
_VOCAB_HASHES = {
    "o200k_base": "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d",
    "cl100k_base": "223921b76ee99bde995b7ff738513eef100fb51d18c93597a113bcffe865b2a7",
}


@dataclass(frozen=True)
class TokenUsage:
    """Normalized token usage across providers."""

    input_tokens: int
    output_tokens: int
    total_tokens: int
    source: TokenCountSource
    confidence: TokenCountConfidence

    def to_dict(self) -> dict[str, int | str]:
        """Return a serializable normalized usage payload."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "source": self.source,
            "confidence": self.confidence,
        }


def _as_int(value: Any) -> int | None:
    """Best-effort integer conversion for provider usage fields."""
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _first_non_none(*values: Any) -> Any:
    """Return first value that is not None."""
    for v in values:
        if v is not None:
            return v
    return None


def _content_to_text(content: Any) -> str:
    """Extract countable text from LangChain/OpenAI-style content."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif item.get("type") in {"image_url", "image", "input_image"}:
                    # Image token costs are provider-specific; v1 only counts text.
                    continue
                else:
                    parts.append(str(item))
            else:
                parts.append(str(item))
        return " ".join(parts)
    return str(content)


def _is_openai_tokenizer_candidate(
    provider_type: str | None,
    model: str | None,
) -> bool:
    """Return true when tiktoken is appropriate for preflight counting."""
    provider = (provider_type or "").lower()
    model_lower = (model or "").lower()

    if provider in {"openai", "azure_openai"}:
        return True

    if provider == "openai_compatible":
        return model_lower.startswith(_OPENAI_FAMILY_PREFIXES) or any(
            marker in model_lower for marker in _OPENAI_FAMILY_MARKERS
        )

    return False


def _cached_vocabulary(name: str) -> bool:
    """Match tiktoken.load's cache layout, including disabled caching."""
    directory = os.getenv("TIKTOKEN_CACHE_DIR", os.getenv("DATA_GYM_CACHE_DIR"))
    if directory is None:
        directory = os.path.join(tempfile.gettempdir(), "data-gym-cache")
    if not directory or name not in _VOCAB_HASHES:
        return False
    url = f"https://openaipublic.blob.core.windows.net/encodings/{name}.tiktoken"
    key = hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
    try:
        with (Path(directory) / key).open("rb") as f:
            data = f.read(4 * 1024 * 1024)
    except OSError:
        return False
    return hashlib.sha256(data).hexdigest() == _VOCAB_HASHES[name]


@lru_cache(maxsize=8)
def _get_tiktoken_encoding(model: str):
    """Use only loaded or locally provisioned encodings during preflight."""
    import tiktoken
    from tiktoken.registry import ENCODINGS

    try:
        name = tiktoken.encoding_name_for_model(model)
    except KeyError:
        name = "o200k_base"
    for candidate in dict.fromkeys((name, "o200k_base", "cl100k_base")):
        if candidate in ENCODINGS:
            return ENCODINGS[candidate]
        if _cached_vocabulary(candidate):
            try:
                return tiktoken.get_encoding(candidate)
            except (LookupError, OSError, ValueError):
                continue
    return None


def _tiktoken_count(text: str, model: str | None) -> int | None:
    """Count text with tiktoken, returning None if it cannot be used."""
    try:
        encoding = _get_tiktoken_encoding(model or "")
    except (ImportError, OSError, ValueError):
        return None
    if encoding is None:
        return None
    # Bound BPE work on long unbroken strings. Treat special token literals in
    # documents and user input as ordinary text, even for OpenAI models.
    if len(text) <= _TOKEN_CHUNK_CHARS:
        return len(encoding.encode_ordinary(text))

    @lru_cache(maxsize=16)
    def count_chunk(chunk: str) -> int:
        return len(encoding.encode_ordinary(chunk))

    return sum(
        count_chunk(text[i : i + _TOKEN_CHUNK_CHARS])
        for i in range(0, len(text), _TOKEN_CHUNK_CHARS)
    )


def _heuristic_count(text: str) -> int:
    """Estimate ASCII text at four characters/token, allowing for multibyte text."""
    count = len(text) // TOKEN_CHARS_PER_TOKEN
    if not text.isascii():
        count += len(text.encode("utf-8", errors="replace")) - len(text)
    return count


def estimate_text_tokens(
    text: str,
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    *,
    token_cache: dict[str, int] | None = None,
) -> int:
    """Estimate tokens for a text string using the best safe local strategy.

    ``base_url`` is accepted as an extension point for future Ollama HTTP
    ``/tokenize`` support. v1 avoids network calls during preflight counting.
    Pass the same request-local ``token_cache`` across rounds to encode only
    changed text. Keys are digests so graph metadata never contains prompt text.
    """
    del base_url
    if not text:
        return 0
    digest = None
    if token_cache is not None:
        key = hashlib.sha256(repr((provider_type, model)).encode())
        key.update(text.encode("utf-8", errors="surrogatepass"))
        digest = key.hexdigest()
        if digest in token_cache:
            return token_cache[digest]

    count = None
    if _is_openai_tokenizer_candidate(provider_type, model):
        count = _tiktoken_count(text, model)
    if count is None:
        count = _heuristic_count(text)
    if token_cache is not None and digest is not None:
        if len(token_cache) >= _TOKEN_CACHE_LIMIT:
            token_cache.pop(next(iter(token_cache)))
        token_cache[digest] = count
    return count


def estimate_schema_tokens(
    schemas: Sequence[dict[str, Any]] | str,
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    *,
    token_cache: dict[str, int] | None = None,
) -> int:
    """Estimate the bound schemas, accepting pre-serialized JSON for reuse."""
    if not schemas or schemas == "[]":
        return 0
    text = (
        schemas
        if isinstance(schemas, str)
        else json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
    )
    return estimate_text_tokens(
        text, provider_type, model, base_url, token_cache=token_cache
    )


def estimate_request_message_tokens(
    message: AnyMessage,
    *,
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
    token_cache: dict[str, int] | None = None,
) -> int:
    """Count a model-bound message including framing and tool metadata.

    Keep this separate from the content-only estimator used by the TUI.
    Provider usage describes a previous invocation and cannot account for
    changed tools, system instructions or results added since then.
    """
    content = message.content
    if not isinstance(content, str):
        content = json.dumps(content, ensure_ascii=False, default=str)
    fields = dict(message.additional_kwargs)
    if message.name:
        fields["name"] = message.name
    if isinstance(message, AIMessage) and message.tool_calls:
        # LangChain also stores the same calls in raw provider format.
        fields["tool_calls"] = message.tool_calls
    if isinstance(message, ToolMessage):
        fields["tool_call_id"] = message.tool_call_id

    tokens = 4 + estimate_text_tokens(
        content, provider_type, model, base_url, token_cache=token_cache
    )
    if fields:
        tokens += estimate_text_tokens(
            json.dumps(fields, ensure_ascii=False, default=str),
            provider_type,
            model,
            base_url,
            token_cache=token_cache,
        )
    return tokens


def estimate_messages_tokens(
    messages: Sequence[AnyMessage],
    system_prompt: str = "",
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> int:
    """Estimate token count for a LangChain message sequence."""
    text_parts: list[str] = []
    if system_prompt:
        text_parts.append(system_prompt)

    for message in messages:
        content = getattr(message, "content", None)
        if content:
            text_parts.append(_content_to_text(content))

        if isinstance(message, AIMessage) and message.tool_calls:
            for tool_call in message.tool_calls:
                text_parts.append(str(tool_call.get("name", "")))
                text_parts.append(str(tool_call.get("args", {})))

    return estimate_text_tokens(
        "".join(text_parts),
        provider_type=provider_type,
        model=model,
        base_url=base_url,
    )


def _usage_from_object(usage: Any) -> TokenUsage | None:
    """Normalize LangChain and raw provider counters, including zero counts."""

    def field(name: str) -> int | None:
        value = (
            usage.get(name) if isinstance(usage, dict) else getattr(usage, name, None)
        )
        return _as_int(value)

    input_tokens = _first_non_none(
        field("input_tokens"),
        field("prompt_tokens"),
        field("prompt_eval_count"),
        field("prompt_token_count"),
        field("promptTokenCount"),
    )
    output_tokens = _first_non_none(
        field("output_tokens"), field("completion_tokens"), field("eval_count")
    )
    if output_tokens is None:
        candidates = _first_non_none(
            field("candidates_token_count"), field("candidatesTokenCount")
        )
        if candidates is not None:
            output_tokens = candidates + (
                field("thoughts_token_count") or field("thoughtsTokenCount") or 0
            )
    total_tokens = _first_non_none(
        field("total_tokens"), field("total_token_count"), field("totalTokenCount")
    )

    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    if total_tokens is None:
        return None

    return TokenUsage(
        input_tokens=input_tokens or 0,
        output_tokens=output_tokens or 0,
        total_tokens=total_tokens,
        source="provider_usage",
        confidence="exact",
    )


def extract_usage_from_message(message: Any) -> TokenUsage | None:
    """Extract normalized usage from a LangChain AI message if available."""
    usage_metadata = getattr(message, "usage_metadata", None)
    if usage_metadata:
        normalized = _usage_from_object(usage_metadata)
        if normalized:
            return normalized

    response_metadata = getattr(message, "response_metadata", None)
    if isinstance(response_metadata, dict):
        usage = (
            response_metadata.get("usage")
            or response_metadata.get("Usage")
            or response_metadata.get("token_usage")
            or response_metadata.get("usage_metadata")
            or response_metadata.get("usageMetadata")
            or response_metadata
        )
        normalized = _usage_from_object(usage)
        if normalized:
            return normalized

    return None


def resolve_context_tokens(
    messages: Sequence[Any],
    system_prompt: str = "",
    provider_type: str | None = None,
    model: str | None = None,
    base_url: str | None = None,
) -> tuple[int, bool]:
    """Best-available context token count.

    Prefers the provider-reported usage from the most recent AI message
    (its prompt already covers system + full history). Falls back to the
    local estimate when no message carries usage.

    Returns:
        (token_count, exact) — exact is True when provider-reported.
    """
    for message in reversed(list(messages)):
        usage = extract_usage_from_message(message)
        if usage and usage.total_tokens > 0:
            return usage.total_tokens, True
    return (
        estimate_messages_tokens(
            messages,
            system_prompt=system_prompt,
            provider_type=provider_type,
            model=model,
            base_url=base_url,
        ),
        False,
    )


def estimate_message_output_tokens(
    message: Any,
    provider_type: str | None = None,
    model: str | None = None,
) -> int:
    """Estimate generated output tokens from message content only."""
    text = _content_to_text(getattr(message, "content", None))
    return estimate_text_tokens(text, provider_type=provider_type, model=model)
