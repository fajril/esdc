"""Base provider interface and shared configuration types."""

from __future__ import annotations

# Standard library
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from inspect import getattr_static
from typing import TYPE_CHECKING, Any, Literal

from esdc.providers.metadata import active_build

if TYPE_CHECKING:
    from langchain_core.language_models import BaseChatModel

ProviderType = Literal[
    "ollama",
    "openai",
    "openai_compatible",
    "anthropic",
    "google",
    "azure_openai",
    "groq",
    "deepseek",
    "ollama_cloud",
    "opencode",
]

DEFAULT_CONTEXT_LENGTH = 32768


def _extract_model_info(info: Any) -> dict[str, Any]:
    """Normalize Ollama ``show()`` response into a plain ``dict``.

    The Ollama Python client returns either:

    * a ``ShowResponse`` object with a ``modelinfo`` attribute, or
    * a plain ``dict`` from the underlying HTTP response.

    This helper returns a uniform ``dict`` so callers don't have to
    repeat the ``hasattr / getattr`` fallback pattern.

    Args:
        info: Raw response from ``client.show(model)``.

    Returns:
        Normalised dict (empty dict if the field is missing).
    """
    if hasattr(info, "modelinfo"):
        data = info.modelinfo  # type: ignore[union-attr]
    else:
        data = info.get("model_info", {}) if isinstance(info, dict) else {}  # type: ignore[union-attr]

    return data if isinstance(data, dict) else {}


@dataclass
class ProviderConfig:
    """Data class holding provider connection configuration."""

    name: str
    provider_type: ProviderType
    model: str = ""
    base_url: str = ""
    api_key: str = ""
    auth_method: str = "api_key"
    oauth: dict[str, Any] = field(default_factory=dict)
    reasoning_effort: str | None = None


class Provider(ABC):
    """Abstract base class for LLM provider implementations."""

    NAME: str = ""
    DEFAULT_MODEL: str = ""
    CONTEXT_LENGTHS: dict[str, int] = {}

    @classmethod
    @abstractmethod
    def list_models(cls, **kwargs: Any) -> list[str]:
        """List available models for this provider."""
        pass

    @classmethod
    @abstractmethod
    def get_default_model(cls, **kwargs: Any) -> str:
        """Return default model for this provider."""
        pass

    @classmethod
    @abstractmethod
    def is_configured(cls, config: ProviderConfig) -> bool:
        """Check if provider is properly configured."""
        pass

    @classmethod
    @abstractmethod
    def create_llm(cls, model: str | None = "", **kwargs: Any) -> BaseChatModel:
        """Create a LangChain chat model instance."""
        pass

    @classmethod
    def get_context_length(cls, model: str) -> int:
        """Return context length for a model in tokens.

        Static fallback using provider-specific CONTEXT_LENGTHS dict.

        Args:
            model: The model name

        Returns:
            Context length in tokens, or DEFAULT_CONTEXT_LENGTH as fallback
        """
        model_lower = model.lower() if model else ""

        for key, length in cls.CONTEXT_LENGTHS.items():
            if key in model_lower:
                return length

        return DEFAULT_CONTEXT_LENGTH

    @classmethod
    def get_context_length_from_api(
        cls,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> int:
        """Fetch context length dynamically from provider API if supported.

        Args:
            model: The model name
            api_key: Optional API key for authenticated requests
            base_url: Optional base URL override

        Returns:
            Context length in tokens, or 0 if API doesn't support it
        """
        return 0

    @classmethod
    def get_actual_context_length(
        cls,
        model: str,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> int:
        """Resolve context length: try API first, then static dict.

        Args:
            model: The model name
            api_key: Optional API key for authenticated requests
            base_url: Optional base URL override

        Returns:
            Context length in tokens (always > 0)
        """
        build = active_build.get()
        lookup = cls.get_context_length_from_api
        if build is None:
            ctx = lookup(model, api_key, base_url)
        elif getattr_static(cls, "get_context_length_from_api") is getattr_static(
            Provider, "get_context_length_from_api"
        ):
            # Providers with only a static map need no discovery work or TTL.
            return cls.get_context_length(model)
        else:
            ctx = build.discover(
                (cls.__name__, model, api_key, base_url),
                lambda: lookup(model, api_key, base_url),
            )
        if isinstance(ctx, int) and ctx > 0:
            return ctx
        return cls.get_context_length(model)

    @classmethod
    def get_name(cls) -> str:
        """Human-readable provider name."""
        return cls.NAME

    @classmethod
    def test_connection(cls, config: ProviderConfig) -> tuple[bool, str]:
        """Test provider connection. Returns (success, message)."""
        try:
            llm = cls.create_llm(
                model=config.model or None,
                base_url=config.base_url or None,
                api_key=config.api_key or None,
            )
            llm.invoke("test")
            return True, "Connection successful"
        except Exception as e:
            return False, str(e)
