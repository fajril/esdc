"""Provider registry. Import an SDK only when its provider is selected."""

from __future__ import annotations

import copy
from collections.abc import Iterator, Mapping
from importlib import import_module
from typing import TYPE_CHECKING, Any

from esdc.providers.base import Provider, ProviderConfig
from esdc.providers.metadata import active_build

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

    from esdc.model_runtime import ResolvedTask
    from esdc.providers.anthropic import AnthropicProvider
    from esdc.providers.azure_openai import AzureOpenAIProvider
    from esdc.providers.deepseek import DeepSeekProvider
    from esdc.providers.fallback import ProviderFallbackChatModel
    from esdc.providers.google import GoogleProvider
    from esdc.providers.groq import GroqProvider
    from esdc.providers.ollama import OllamaProvider
    from esdc.providers.ollama_cloud import OllamaCloudProvider
    from esdc.providers.openai import OpenAIProvider
    from esdc.providers.openai_compatible import OpenAICompatibleProvider
    from esdc.providers.opencode import OpencodeProvider

_CLASSES = {
    "ollama": "OllamaProvider",
    "openai": "OpenAIProvider",
    "openai_compatible": "OpenAICompatibleProvider",
    "anthropic": "AnthropicProvider",
    "google": "GoogleProvider",
    "azure_openai": "AzureOpenAIProvider",
    "groq": "GroqProvider",
    "deepseek": "DeepSeekProvider",
    "ollama_cloud": "OllamaCloudProvider",
    "opencode": "OpencodeProvider",
}

PROVIDER_NAMES: dict[str, str] = {
    "ollama": "Ollama",
    "openai": "OpenAI",
    "openai_compatible": "OpenAI Compatible API",
    "anthropic": "Anthropic (Claude)",
    "google": "Google (Gemini)",
    "azure_openai": "Azure OpenAI",
    "groq": "Groq",
    "deepseek": "DeepSeek",
    "ollama_cloud": "Ollama Cloud",
    "opencode": "OpenCode Go",
}


class _ProviderRegistry(Mapping[str, type[Provider]]):
    def __getitem__(self, key: str) -> type[Provider]:
        name = _CLASSES[key]
        return getattr(import_module(f".{key}", __name__), name)

    def __iter__(self) -> Iterator[str]:
        return iter(_CLASSES)

    def __len__(self) -> int:
        return len(_CLASSES)

    def __contains__(self, key: object) -> bool:
        return key in _CLASSES


PROVIDER_CLASSES = _ProviderRegistry()


def __getattr__(name: str) -> Any:
    """Preserve direct imports of the public provider classes."""
    if name == "ProviderFallbackChatModel":
        from esdc.providers.fallback import ProviderFallbackChatModel

        return ProviderFallbackChatModel
    for key, class_name in _CLASSES.items():
        if name == class_name:
            return PROVIDER_CLASSES[key]
    raise AttributeError(name)


def get_provider(provider_type: str) -> type[Provider] | None:
    """Get provider class by type."""
    return PROVIDER_CLASSES.get(provider_type)


def get_provider_name(provider_type: str) -> str:
    """Get human-readable provider name."""
    return PROVIDER_NAMES.get(provider_type, provider_type)


def list_provider_types() -> list[str]:
    """List all available provider types."""
    return sorted(PROVIDER_CLASSES.keys())


def create_provider(provider_type: str, model: str | None = None, **kwargs) -> Provider:
    """Create a provider instance."""
    provider_class = get_provider(provider_type)
    if not provider_class:
        raise ValueError(f"Unknown provider type: {provider_type}")

    return provider_class()


_TOKEN_KWARG: dict[str, str] = {
    "openai": "max_completion_tokens",
    "openai_compatible": "max_completion_tokens",
    "azure_openai": "max_completion_tokens",
    "deepseek": "max_completion_tokens",
    "anthropic": "max_tokens_to_sample",
    "groq": "max_tokens",
    "google": "max_tokens",
    "ollama": "num_predict",
    "ollama_cloud": "num_predict",
    "opencode": "max_completion_tokens",
}

_TIMEOUT_KWARG: dict[str, str] = {
    "openai": "timeout",
    "openai_compatible": "timeout",
    "azure_openai": "timeout",
    "deepseek": "timeout",
    "anthropic": "timeout",
    "groq": "timeout",
    "google": "request_timeout",
    "opencode": "timeout",
}

_OLLAMA_TIMEOUT_PROVIDERS = frozenset({"ollama", "ollama_cloud"})


def _bounded_llm_kwargs(
    provider_type: str, max_output_tokens: int, timeout_seconds: float
) -> dict[str, Any]:
    """Map extraction bounds to provider-specific LangChain kwargs.

    ``0`` disables a bound; ``(0, 0)`` yields an empty dict so a bounded
    call degrades to the current unbounded behavior.
    """
    if provider_type not in _TOKEN_KWARG:
        raise ValueError(f"Unknown provider type: {provider_type}")
    kwargs: dict[str, Any] = {}
    if max_output_tokens:
        kwargs[_TOKEN_KWARG[provider_type]] = max_output_tokens
    if timeout_seconds:
        timeout = float(timeout_seconds)
        if provider_type in _OLLAMA_TIMEOUT_PROVIDERS:
            kwargs["sync_client_kwargs"] = {"timeout": timeout}
            kwargs["async_client_kwargs"] = {"timeout": timeout}
        else:
            kwargs[_TIMEOUT_KWARG[provider_type]] = timeout
    return kwargs


def _create_single_llm_from_config(
    config: dict[str, Any],
    *,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
):
    """Create a LangChain LLM from a single provider config dict."""
    provider_type = config.get("provider_type") or config.get("type")
    if not provider_type:
        raise ValueError("provider_type is required in config")

    provider_class = get_provider(provider_type)
    if not provider_class:
        raise ValueError(f"Unknown provider type: {provider_type}")

    build = active_build.get()
    if build is not None:
        build.select(config)

    provider_config = ProviderConfig(
        name=str(config.get("name") or provider_type),
        provider_type=provider_type,
        model=str(config.get("model") or ""),
        base_url=str(config.get("base_url") or ""),
        api_key=str(config.get("api_key") or ""),
        auth_method=str(config.get("auth_method") or "api_key"),
        oauth=config.get("oauth") or {},
        reasoning_effort=config.get("reasoning_effort"),
    )

    llm_kwargs: dict[str, Any] = {
        "config": provider_config,
    }
    if provider_config.reasoning_effort is not None:
        llm_kwargs["reasoning_effort"] = provider_config.reasoning_effort
    if config.get("temperature") is not None:
        llm_kwargs["temperature"] = config["temperature"]
    if build is not None and provider_type in {
        "openai",
        "openai_compatible",
        "azure_openai",
        "deepseek",
        "opencode",
    }:
        # A custom transport disables ChatOpenAI's automatic usage request.
        # Older compatible endpoints may not implement stream_options.
        if "stream_usage" in config:
            llm_kwargs["stream_usage"] = config["stream_usage"]
        elif provider_type in {"openai", "deepseek"}:
            llm_kwargs["stream_usage"] = True
    if max_output_tokens or timeout_seconds:
        llm_kwargs.update(
            _bounded_llm_kwargs(
                provider_type,
                max_output_tokens or 0,
                timeout_seconds or 0,
            )
        )

    llm = provider_class.create_llm(
        model=provider_config.model or None,
        base_url=provider_config.base_url or None,
        api_key=provider_config.api_key or None,
        **llm_kwargs,
    )
    object.__setattr__(llm, "_esdc_provider_name", provider_config.name)
    object.__setattr__(llm, "_esdc_provider_type", provider_config.provider_type)
    object.__setattr__(llm, "_esdc_model_name", provider_config.model)
    object.__setattr__(llm, "_esdc_base_url", provider_config.base_url)
    if max_output_tokens:
        object.__setattr__(llm, "_esdc_max_output_tokens", max_output_tokens)
    return llm


def _clamp_server_output(
    llm: BaseChatModel, models: list[BaseChatModel], requested: int
) -> None:
    """Reserve at most a quarter of the smallest usable provider window."""
    # The fallback wrapper reports the minimum over all usable branches.
    window = getattr(llm, "_esdc_context_length", None)
    cap = requested
    if isinstance(window, int) and window > 0:
        cap = max(1, min(requested, window // 4))
    object.__setattr__(llm, "_esdc_max_output_tokens", cap)
    if cap == requested:
        return
    for model in models:
        # Constructor aliases (e.g. max_completion_tokens) can differ
        # from the fields used by the SDK when building the request.
        for name in (
            "max_tokens",
            "max_completion_tokens",
            "max_tokens_to_sample",
            "max_output_tokens",
            "num_predict",
        ):
            if hasattr(model, name):
                setattr(model, name, cap)
        object.__setattr__(model, "_esdc_max_output_tokens", cap)


def create_llm_from_config(
    config: dict[str, Any],
    *,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
):
    """Create a LangChain LLM from provider config dict.

    If the config contains ``fallback_configs``, returns a wrapper that tries
    the primary provider first and then each fallback provider in order.

    ``max_output_tokens`` and ``timeout_seconds`` are applied to every
    primary and fallback provider. ``None`` or ``0`` leaves a bound disabled.
    """
    configs = [config] + list(config.get("fallback_configs") or [])
    llms: list[BaseChatModel] = []
    provider_names: list[str] = []
    model_names: list[str] = []
    errors: list[str] = []

    for cfg in configs:
        try:
            llm = _create_single_llm_from_config(
                cfg,
                max_output_tokens=max_output_tokens,
                timeout_seconds=timeout_seconds,
            )
            llms.append(llm)
            provider_names.append(str(cfg.get("name") or cfg.get("provider_type")))
            model_names.append(str(cfg.get("model") or ""))
        except Exception as exc:
            build = active_build.get()
            if build is not None:
                # A transient error must not pin the server to a fallback.
                build.retry_later()
            provider_name = str(cfg.get("name") or cfg.get("provider_type") or "?")
            errors.append(f"{provider_name}: {exc}")

    if not llms:
        detail = "; ".join(errors) if errors else "no providers configured"
        raise ValueError(f"Failed to create any provider LLM: {detail}")

    if len(llms) == 1:
        llm = llms[0]
    else:
        from esdc.providers.fallback import ProviderFallbackChatModel

        llm = ProviderFallbackChatModel(
            models=llms,
            provider_names=provider_names,
            model_names=model_names,
        )

    # Only this factory owns these fresh instances. Never adjust a model
    # returned by a custom adapter or already leased by another request.
    if active_build.get() is not None and max_output_tokens:
        _clamp_server_output(llm, llms, max_output_tokens)
    return llm


def create_llm_from_resolved_task(
    task: ResolvedTask,
    *,
    max_output_tokens: int | None = None,
    timeout_seconds: float | None = None,
    reasoning_effort: str | None = None,
    temperature: float | None = None,
):
    """Create the LLM for an already resolved task and its fallbacks.

    Per-request reasoning/temperature overrides apply to the primary target
    only; each fallback keeps its saved assignment options. The resolved
    runtime mapping is copied so provider construction cannot mutate it.
    """
    if task.primary is None:
        raise ValueError(f"No model is configured for task {task.role!r}")

    primary = copy.deepcopy(dict(task.primary.provider))
    primary["model"] = task.primary.model
    if reasoning_effort is not None:
        primary["reasoning_effort"] = reasoning_effort
    if temperature is not None:
        primary["temperature"] = temperature

    if task.fallbacks:
        primary["fallback_configs"] = [
            copy.deepcopy(dict(fallback.provider)) for fallback in task.fallbacks
        ]
        for config, fallback in zip(
            primary["fallback_configs"], task.fallbacks, strict=True
        ):
            config["model"] = fallback.model

    return create_llm_from_config(
        primary,
        max_output_tokens=max_output_tokens,
        timeout_seconds=timeout_seconds,
    )


__all__ = [
    "Provider",
    "ProviderConfig",
    "OllamaProvider",
    "OllamaCloudProvider",
    "OpenAIProvider",
    "OpenAICompatibleProvider",
    "AnthropicProvider",
    "GoogleProvider",
    "AzureOpenAIProvider",
    "GroqProvider",
    "DeepSeekProvider",
    "OpencodeProvider",
    "PROVIDER_CLASSES",
    "PROVIDER_NAMES",
    "ProviderFallbackChatModel",
    "get_provider",
    "get_provider_name",
    "list_provider_types",
    "create_provider",
    "create_llm_from_config",
    "create_llm_from_resolved_task",
]
