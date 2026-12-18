"""Transport ownership for models constructed by the server."""

import asyncio
import inspect
import logging
import os
from collections.abc import Callable, Iterator
from typing import Any, TypeVar

from esdc.providers.metadata import active_build

logger = logging.getLogger(__name__)
_Model = TypeVar("_Model")


def openai_chat(constructor: Callable[..., _Model], **kwargs: Any) -> _Model:
    """Give each cached model its own sync and async transports.

    LangChain's default OpenAI transports are process-global, keyed by URL
    and timeout. Closing one can break other models and future lifespans.
    The explicit proxy path already creates private transports.
    """
    if active_build.get() is None or os.environ.get("OPENAI_PROXY"):
        return constructor(**kwargs)

    from openai import DefaultAsyncHttpxClient, DefaultHttpxClient

    sync = DefaultHttpxClient()
    try:
        async_client = DefaultAsyncHttpxClient()
        try:
            return constructor(
                http_client=sync, http_async_client=async_client, **kwargs
            )
        except BaseException:
            # Construction runs in a worker without an event loop.
            asyncio.run(async_client.aclose())
            raise
    except BaseException:
        sync.close()
        raise


def _clients(llm: Any) -> Iterator[Any]:
    """Find the owning SDK clients, avoiding lazy initialization on teardown."""
    attrs = getattr(llm, "__dict__", {})
    if isinstance(attrs.get("models"), list):
        for model in attrs["models"]:
            yield from _clients(model)
        return
    if callable(getattr(llm, "aclose", None)) or callable(getattr(llm, "close", None)):
        yield llm
        return
    # OpenAI and Azure expose the roots alongside their completions resources.
    if attrs.get("root_client") or attrs.get("root_async_client"):
        yield attrs.get("root_async_client")
        yield attrs.get("root_client")
        return
    # Ollama uses Pydantic private attributes; Anthropic uses cached properties.
    private = getattr(llm, "__pydantic_private__", None) or {}
    for name in ("_async_client", "_client"):
        yield attrs.get(name, private.get(name))
    # Google owns two independently closable clients. Groq exposes only the
    # completions resources, whose _client is the owning SDK instance.
    client = attrs.get("client")
    if attrs.get("_esdc_provider_type") == "google" and client is not None:
        yield client.aio
    yield attrs.get("async_client")
    yield client


async def close_model(llm: Any) -> None:
    """Close all transports even if a sibling client fails to close."""
    seen: set[int] = set()
    for client in _clients(llm):
        if client is None:
            continue
        close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if not callable(close):
            client = getattr(client, "_client", None)
            close = getattr(client, "aclose", None) or getattr(client, "close", None)
        if not callable(close) or id(client) in seen:
            continue
        seen.add(id(client))
        try:
            if inspect.iscoroutinefunction(close):
                await close()
            else:
                result = await asyncio.to_thread(close)
                if inspect.isawaitable(result):
                    await result
        except Exception as exc:
            logger.warning("Provider client cleanup failed: %s", type(exc).__name__)
