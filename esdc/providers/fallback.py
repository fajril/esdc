"""Ordered failover across configured chat providers."""

from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any
from weakref import ReferenceType, ref

from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableWithFallbacks
from langchain_core.runnables.config import ensure_config, merge_configs
from langchain_core.tools import BaseTool

from esdc.metrics import observe
from esdc.providers.base import DEFAULT_CONTEXT_LENGTH


class _Progress(AsyncCallbackHandler):
    """Track visible output synchronously with a single provider attempt."""

    run_inline = True
    emitted = False

    async def on_llm_new_token(self, token: str, **kwargs: Any) -> None:
        if self.emitted:
            return
        message = getattr(kwargs.get("chunk"), "message", None)
        extra = getattr(message, "additional_kwargs", {})
        self.emitted = bool(
            token
            or extra.get("reasoning_content")
            or getattr(message, "reasoning_content", None)
        )


async def _attempts(
    models: Sequence[Runnable],
    messages: Any,
    config: RunnableConfig | None = None,
    **kwargs: Any,
) -> tuple[int, AIMessage]:
    """Fail over only before the first token; replaying a prefix would mix answers."""
    progress = _Progress()
    config = merge_configs(ensure_config(config), {"callbacks": [progress]})
    for index, model in enumerate(models):
        if index:
            observe("provider_fallback_count")
            observe("model_invocation_count")
        try:
            return index, await model.ainvoke(messages, config=config, **kwargs)
        except Exception:
            observe("provider_failure_count")
            if progress.emitted or index + 1 == len(models):
                raise
    raise ValueError("No provider models configured")


class _BoundFallback(RunnableWithFallbacks):
    """Keep each provider's native binding and guard the graph's async calls."""

    async def ainvoke(
        self, input: Any, config: RunnableConfig | None = None, **kwargs: Any
    ) -> AIMessage:
        _, message = await _attempts(
            [self.runnable, *self.fallbacks], input, config, **kwargs
        )
        return message


@dataclass
class _Selection:
    owner: ReferenceType[BaseChatModel]
    provider: str | None = None
    model: str | None = None


_last: ContextVar[_Selection | None] = ContextVar("last_provider", default=None)


class ProviderFallbackChatModel(BaseChatModel):
    """Try configured providers in order, keeping selection local to each call."""

    models: list[BaseChatModel]
    provider_names: list[str]
    model_names: list[str]

    @property
    def _llm_type(self) -> str:
        return "esdc-provider-fallback"

    @property
    def _esdc_context_length(self) -> int:
        def context(model: BaseChatModel) -> int:
            length = getattr(model, "_esdc_context_length", None)
            if isinstance(length, int) and length > 0:
                return length
            return DEFAULT_CONTEXT_LENGTH

        return min(map(context, self.models), default=DEFAULT_CONTEXT_LENGTH)

    @property
    def last_provider_name(self) -> str | None:
        last = _last.get()
        return last.provider if last and last.owner() is self else None

    @property
    def last_model_name(self) -> str | None:
        last = _last.get()
        return last.model if last and last.owner() is self else None

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type | Callable[..., Any] | BaseTool],
        **kwargs: Any,
    ) -> Runnable:
        """Bind tools to each provider and return a fallback runnable."""
        if not self.models:
            raise ValueError("No provider models configured")

        bound_models = [model.bind_tools(tools, **kwargs) for model in self.models]
        if len(bound_models) == 1:
            return bound_models[0]
        return _BoundFallback(runnable=bound_models[0], fallbacks=bound_models[1:])

    def _providers(self):
        if not (len(self.models) == len(self.provider_names) == len(self.model_names)):
            raise ValueError("ProviderFallbackChatModel: mismatched names")
        return zip(self.models, self.provider_names, self.model_names, strict=True)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        _last.set(None)
        last_error: Exception | None = None
        for model, provider_name, model_name in self._providers():
            try:
                message = model.invoke(messages, stop=stop, **kwargs)
                _last.set(_Selection(ref(self), provider_name, model_name))
                return ChatResult(generations=[ChatGeneration(message=message)])
            except Exception as exc:
                last_error = exc
        if last_error is not None:
            raise last_error
        raise ValueError("No provider models configured")

    async def ainvoke(self, *args: Any, **kwargs: Any) -> AIMessage:
        # LangChain runs _agenerate in a child task. Allocate the result slot
        # in its caller so the result is visible after await, even under gather.
        _last.set(_Selection(ref(self)))
        return await super().ainvoke(*args, **kwargs)

    async def _agenerate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        last = _last.get()
        if last is None or last.owner() is not self or last.provider is not None:
            last = _Selection(ref(self))
            _last.set(last)
        providers = list(self._providers())
        index, message = await _attempts(self.models, messages, stop=stop, **kwargs)
        _, last.provider, last.model = providers[index]
        return ChatResult(generations=[ChatGeneration(message=message)])
