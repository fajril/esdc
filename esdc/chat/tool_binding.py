"""Cache provider-native tool bindings for the lifetime of one compiled graph."""

import asyncio
import json
import time
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.runnables import Runnable, RunnableWithFallbacks

from esdc.chat.token_counter import estimate_schema_tokens
from esdc.metrics import observe


def model_options(llm: BaseChatModel) -> list[BaseChatModel]:
    """Include each provider that may receive the same prompt during failover."""
    models = getattr(llm, "models", None)
    return models if isinstance(models, list) and models else [llm]


def output_reserve(llm: BaseChatModel, window: int) -> int:
    """Reserve the largest configured generation limit across providers."""
    limits = []
    for model in model_options(llm):
        for key in (
            "_esdc_max_output_tokens",
            "max_output_tokens",
            "max_completion_tokens",
            "max_tokens",
            "max_tokens_to_sample",
            "num_predict",
        ):
            value = getattr(model, key, None)
            if isinstance(value, int) and value > 0:
                limits.append(value)
                break
        else:
            limits.append(min(4096, window // 8))
    return max(limits)


def _schema_text(bound: Runnable, tools: list[Any]) -> str:
    """Use the provider's actual conversion, including nested schema options."""
    kwargs = getattr(bound, "kwargs", None)
    schemas = kwargs.get("tools") if isinstance(kwargs, dict) else None
    if not schemas:
        # A custom chat model may not expose its serialized tools. Estimate
        # from the original definitions without requiring OpenAI conversion.
        schemas = []
        for tool in tools:
            schema = getattr(tool, "args_schema", None)
            if isinstance(schema, type) and hasattr(schema, "model_json_schema"):
                schema = schema.model_json_schema()
            schemas.append(
                {
                    "name": tool.name,
                    "description": getattr(tool, "description", ""),
                    "parameters": schema or getattr(tool, "args", {}),
                }
            )
    return json.dumps(schemas, ensure_ascii=False, separators=(",", ":"), default=str)


class ToolBindings:
    """Memoize stable sets without sharing providers, callbacks or tools across graphs.

    Tool definitions, provider options and fallback order are fixed by the
    graph factory. Only the ordered subset varies between model calls.
    """

    def __init__(self, llm: BaseChatModel, tools: dict[str, Any]):
        self._llm = llm
        self._tools = tools
        self._cache: dict[tuple[str, ...], tuple[Runnable, int]] = {}
        self._lock = asyncio.Lock()

    def _bind(self, names: tuple[str, ...]) -> tuple[Runnable, int]:
        tools = [self._tools[name] for name in names]
        bound = self._llm.bind_tools(tools)
        branches = (
            [bound.runnable, *bound.fallbacks]
            if isinstance(bound, RunnableWithFallbacks)
            else [bound]
        )
        models = model_options(self._llm)
        estimates = [
            estimate_schema_tokens(
                _schema_text(branch, tools),
                provider_type=getattr(model, "_esdc_provider_type", None),
                model=getattr(model, "_esdc_model_name", None),
            )
            for branch, model in zip(branches, models, strict=False)
        ]
        return bound, max(estimates)

    async def get(self, names: tuple[str, ...]) -> tuple[Runnable, int]:
        if not names:
            return self._llm, 0
        started = time.perf_counter()
        try:
            if names not in self._cache:
                # One cold conversion per set. Pydantic schema generation and
                # tokenizer initialization must not block unrelated requests.
                async with self._lock:
                    if names not in self._cache:
                        # Do not propagate request ContextVars (e.g. callbacks)
                        # into a binding that will outlive this invocation.
                        item = await asyncio.get_running_loop().run_in_executor(
                            None, self._bind, names
                        )
                        if len(self._cache) >= 16:
                            self._cache.pop(next(iter(self._cache)))
                        self._cache[names] = item
                        observe("tool_bind_count")
            return self._cache[names]
        finally:
            observe("tool_bind_ms", (time.perf_counter() - started) * 1000)
