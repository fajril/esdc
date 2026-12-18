"""Anthropic Claude provider implementation."""

# Standard library
import logging
import time
from contextlib import closing
from typing import Any

# Third-party
from langchain_anthropic import ChatAnthropic

# Local
from esdc.providers.base import Provider, ProviderConfig
from esdc.providers.metadata import active_build, metadata_timeout

logger = logging.getLogger(__name__)


class AnthropicProvider(Provider):
    """Provider implementation for Anthropic Claude API."""

    NAME = "Anthropic (Claude)"
    DEFAULT_MODEL = "claude-sonnet-4-6"

    CONTEXT_LENGTHS = {
        "claude-opus-4-7": 200000,
        "claude-sonnet-4-6": 1_000_000,
        "claude-3-opus": 200000,
        "claude-3-sonnet": 200000,
        "claude-3-haiku": 200000,
    }

    @classmethod
    def get_context_length_from_api(
        cls, model: str, api_key: str | None = None, base_url: str | None = None
    ) -> int:
        """Fetch context length from Anthropic /v1/models API."""
        try:
            if not api_key:
                return 0
            import anthropic as anthropic_lib  # optional dep

            client = anthropic_lib.Anthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=metadata_timeout(),
                max_retries=0,
            )
            with closing(client):
                for m in client.models.list():
                    if model == m.id:
                        return int(getattr(m, "max_input_tokens", 0) or 0)
        except Exception:
            pass
        return 0

    @classmethod
    def list_models(cls, **kwargs: Any) -> list[str]:
        """Return a static list of known Anthropic models."""
        return [
            "claude-sonnet-4-6",
            "claude-sonnet-4-5-20250929",
            "claude-opus-4-7",
            "claude-opus-4-6",
            "claude-3-7-sonnet-20250219",
            "claude-3-5-sonnet-20241022",
            "claude-3-5-sonnet-20240620",
            "claude-3-5-haiku-20241022",
            "claude-3-opus-20240229",
            "claude-3-sonnet-20240229",
            "claude-3-haiku-20240307",
        ]

    @classmethod
    def get_default_model(cls, **kwargs: Any) -> str:
        """Get default model."""
        return cls.DEFAULT_MODEL

    @classmethod
    def is_configured(cls, config: ProviderConfig) -> bool:
        """Check if Anthropic API key is configured."""
        return bool(config.api_key)

    @classmethod
    def create_llm(
        cls,
        model: str | None = None,
        api_key: str | None = None,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        config: ProviderConfig | None = None,
        **kwargs,
    ) -> ChatAnthropic:
        """Create a ChatAnthropic instance.

        Args:
            model: Model name (e.g. "claude-3-5-sonnet-20241022")
            api_key: Anthropic API key
            temperature: Sampling temperature
            reasoning_effort: Reasoning effort level.
                Passed via ``extra_body`` when set.
            config: Provider config (consumed to prevent leak into ChatAnthropic).
            **kwargs: Additional keyword arguments passed to ChatAnthropic.
        """
        _ = config  # consumed — prevents leak into ChatAnthropic kwargs
        if not model:
            model = cls.get_default_model()

        if reasoning_effort is not None:
            kwargs["extra_body"] = {
                **kwargs.get("extra_body", {}),
                "reasoning_effort": reasoning_effort,
            }

        llm = ChatAnthropic(
            model_name=model,
            api_key=api_key or "",  # type: ignore[arg-type]
            temperature=temperature,
            **kwargs,
        )
        if active_build.get() is not None:
            import anthropic

            # LangChain caches the default httpx transports globally. Populate
            # its two cached properties with independently owned SDK clients.
            params = llm._client_params
            sync, async_ = {}, {}
            if llm.anthropic_proxy:
                sync["http_client"] = anthropic.DefaultHttpxClient(
                    proxy=llm.anthropic_proxy
                )
                async_["http_client"] = anthropic.DefaultAsyncHttpxClient(
                    proxy=llm.anthropic_proxy
                )
            object.__setattr__(llm, "_client", anthropic.Anthropic(**params, **sync))
            object.__setattr__(
                llm, "_async_client", anthropic.AsyncAnthropic(**params, **async_)
            )
        val = cls.get_actual_context_length(
            model, api_key=api_key, base_url=kwargs.get("base_url")
        )
        llm._esdc_context_length = val  # type: ignore[attr-defined]
        return llm

    @classmethod
    def test_connection(cls, config: ProviderConfig) -> tuple[bool, str]:
        """Test Anthropic connection."""
        try:
            if not config.api_key:
                return (
                    False,
                    "Not configured. Set your Anthropic API key to connect.",
                )

            llm = cls.create_llm(
                model=config.model or cls.DEFAULT_MODEL,
                api_key=config.api_key,
            )

            logger.debug(
                "[INFERENCE] anthropic_test_connection_invoke | model=%s",
                config.model or cls.DEFAULT_MODEL,
            )
            invoke_start = time.perf_counter()

            llm.invoke("Hello")

            invoke_elapsed_ms = (time.perf_counter() - invoke_start) * 1000
            logger.debug(
                "[INFERENCE] anthropic_test_connection_complete | model=%s | elapsed=%.2fms",  # noqa: E501
                config.model or cls.DEFAULT_MODEL,
                invoke_elapsed_ms,
            )
            return True, "Connected. API key is valid."
        except Exception as e:
            return False, str(e)
