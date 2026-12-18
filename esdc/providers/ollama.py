"""Ollama provider implementation."""

# Standard library
import logging
import time
from contextlib import closing
from typing import Any

# Third-party
from langchain_ollama import ChatOllama

# Local
from esdc.providers.base import (
    DEFAULT_CONTEXT_LENGTH,
    Provider,
    ProviderConfig,
    _extract_model_info,
)
from esdc.providers.metadata import active_build, metadata_timeout

logger = logging.getLogger(__name__)


def _merge_client_options(
    kwargs: dict[str, Any], auth_headers: dict[str, str] | None = None
) -> None:
    """Merge shared headers and timeouts with per-transport overrides."""
    shared = dict(kwargs.pop("client_kwargs", None) or {})
    if shared.get("headers") or auth_headers:
        shared["headers"] = {**(shared.get("headers") or {}), **(auth_headers or {})}
    kwargs["client_kwargs"] = shared or None
    for key in ("sync_client_kwargs", "async_client_kwargs"):
        options = {"timeout": shared.get("timeout", 120), **(kwargs.get(key) or {})}
        if "headers" in options:
            options["headers"] = {
                **(shared.get("headers") or {}),
                **(options["headers"] or {}),
                **(auth_headers or {}),
            }
        kwargs[key] = options


class OllamaProvider(Provider):
    """Provider implementation for Ollama local LLM server."""

    NAME = "Ollama"
    DEFAULT_BASE_URL = "http://localhost:11434"
    DEFAULT_MODEL = "llama3.2"

    CONTEXT_LENGTHS = {
        "llama3.2": 128000,
        "llama3.1": 128000,
        "llama3.0": 128000,
        "llama2": 4096,
        "llama2-70b": 4096,
        "mistral": 32000,
        "mixtral": 32000,
        "qwen2.5": 128000,
        "qwen2": 131072,
        "qwen": 8192,
        "deepseek-coder": 16384,
        "deepseek-v2": 128000,
        "codellama": 16384,
        "phi3": 4096,
        "phi4": 128000,
        "gemma": 8192,
        "gemma2": 8192,
        "command-r": 128000,
        "aya": 8192,
        "OL-4": 128000,
    }

    CODE_CAPABLE_MODELS = [
        "deepseek-coder",
        "codellama",
        "llama3.2",
        "mistral",
        "qwen2.5-coder",
    ]

    @classmethod
    def list_models(cls, base_url: str | None = None, **kwargs: Any) -> list[str]:
        """List available models from Ollama server.

        Use the selected host or the SDK default (including OLLAMA_HOST).
        A failed remote lookup never falls back to the local host.
        """
        try:
            import ollama

            logger.debug("[INFERENCE] ollama_list_models | base_url=%s", base_url)
            list_start = time.perf_counter()

            client = ollama.Client(host=base_url or None, timeout=metadata_timeout())
            with closing(client):
                result = client.list()

            elapsed_ms = (time.perf_counter() - list_start) * 1000
            models = [m.model for m in result.models if m.model is not None]
            logger.debug(
                "[INFERENCE] ollama_list_models_complete | elapsed=%.2fms | models=%d",
                elapsed_ms,
                len(models),
            )
            return models
        except Exception as e:
            logger.debug(
                "[INFERENCE] ollama_list_models_error | error=%s", str(e)[:100]
            )
            return []

    @classmethod
    def get_context_length(cls, model: str) -> int:
        """Get context length from hardcoded mapping."""
        model_base = model.split(":")[0].lower()
        for key, value in cls.CONTEXT_LENGTHS.items():
            if model_base == key.lower():
                return value
        logger.debug(
            "No hardcoded context length for %s, using default %d",
            model_base,
            DEFAULT_CONTEXT_LENGTH,
        )
        return DEFAULT_CONTEXT_LENGTH

    @classmethod
    def get_context_length_from_api(
        cls,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> int:
        """Fetch context length dynamically from Ollama API.

        Args:
            model: Model name (e.g. "kimi-k2.5:cloud")
            api_key: Unused for local Ollama but kept for uniform interface.
            base_url: Optional base URL for API

        Returns:
            Context length from model_info, or fallback to hardcoded mapping
        """
        try:
            import ollama

            client = ollama.Client(
                host=base_url or cls.DEFAULT_BASE_URL, timeout=metadata_timeout()
            )

            logger.debug(
                "[INFERENCE] ollama_show_model | model=%s | base_url=%s",
                model,
                base_url,
            )
            show_start = time.perf_counter()

            with closing(client):
                info = client.show(model)

            show_elapsed_ms = (time.perf_counter() - show_start) * 1000
            logger.debug(
                "[INFERENCE] ollama_show_model_complete | model=%s | elapsed=%.2fms",
                model,
                show_elapsed_ms,
            )

            model_info = _extract_model_info(info)
            for key, value in model_info.items():
                if key.endswith(".context_length") and isinstance(value, (int, float)):
                    logger.info(
                        f"✅ Context length from API: {model} = {int(value):,} tokens"
                    )
                    return int(value)

            logger.warning(f"⚠️ No context_length found in model_info for {model}")

        except Exception as e:
            logger.warning("Context length lookup failed: %s", type(e).__name__)

        if active_build.get() is not None:
            # The server caches misses for a shorter period than discoveries.
            return 0
        fallback = cls.get_context_length(model)
        logger.warning(
            f"⚠️ Using fallback context length: {model} = {fallback:,} tokens"
        )
        return fallback

    @classmethod
    def get_default_model(cls, base_url: str | None = None, **kwargs: Any) -> str:
        """Get default model, preferring code-capable models."""

        def select() -> str:
            models = cls.list_models(base_url)
            for preferred in cls.CODE_CAPABLE_MODELS:
                for m in models:
                    if preferred.lower() in m.lower():
                        return m
            return models[0] if models else ""

        build = active_build.get()
        if build is None:
            return select() or cls.DEFAULT_MODEL
        model = build.discover(("ollama-default", base_url), select)
        return model if isinstance(model, str) and model else cls.DEFAULT_MODEL

    @classmethod
    def is_configured(cls, config: ProviderConfig) -> bool:
        """Check if Ollama is configured and server is running."""
        return bool(config.model or cls.get_default_model(config.base_url or None))

    @classmethod
    def create_llm(
        cls,
        model: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        config: ProviderConfig | None = None,
        **kwargs,
    ) -> ChatOllama:
        """Create a ChatOllama instance.

        Args:
            model: Model name (e.g. "qwen3", "deepseek-r1")
            base_url: Ollama server URL
            temperature: Sampling temperature
            reasoning_effort: Reasoning effort level. Maps to ChatOllama's
                ``reasoning`` parameter:
                - None (default): reasoning=True (enables thinking capture)
                - "none": reasoning=False (disable thinking)
                - "low"/"medium"/"high": reasoning=True with intensity level
                  (string intensity only supported by gpt-oss cloud model)
            config: Provider config (consumed to prevent leak into ChatOllama)
            **kwargs: Additional keyword arguments passed to ChatOllama.
        """
        _ = config  # consumed — prevents leak into ChatOllama kwargs
        kwargs.pop("api_key", None)
        if not model:
            model = cls.get_default_model(base_url)

        if reasoning_effort == "none":
            kwargs["reasoning"] = False
        elif reasoning_effort is not None:
            kwargs["reasoning"] = reasoning_effort
        else:
            kwargs["reasoning"] = True

        _merge_client_options(kwargs)
        llm = ChatOllama(
            model=model,
            base_url=base_url or cls.DEFAULT_BASE_URL,
            temperature=temperature,
            **kwargs,
        )
        setattr(  # noqa: B010
            llm,
            "_esdc_context_length",
            cls.get_actual_context_length(model, base_url=base_url),
        )
        return llm

    @classmethod
    def test_connection(cls, config: ProviderConfig) -> tuple[bool, str]:
        """Test Ollama server connection."""
        try:
            models = cls.list_models(config.base_url)
            if not models:
                return False, "No models found. Pull a model with: ollama pull <model>"

            default_model = cls.get_default_model(config.base_url)
            llm = cls.create_llm(
                model=config.model or default_model,
                base_url=config.base_url,
            )

            logger.debug(
                "[INFERENCE] ollama_test_connection_invoke | model=%s",
                config.model or default_model,
            )
            invoke_start = time.perf_counter()

            llm.invoke("Hello")

            invoke_elapsed_ms = (time.perf_counter() - invoke_start) * 1000
            logger.debug(
                "[INFERENCE] ollama_test_connection_complete | model=%s | elapsed=%.2fms",  # noqa: E501
                config.model or default_model,
                invoke_elapsed_ms,
            )
            return True, f"Connected. Available models: {', '.join(models)}"
        except Exception as e:
            error_msg = str(e)
            if "ConnectionError" in type(e).__name__:
                return (
                    False,
                    "Ollama server not running. Start with: ollama serve",
                )
            return False, error_msg
