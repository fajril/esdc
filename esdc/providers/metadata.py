"""Lifespan-scoped discovery for synchronous provider factories."""

from __future__ import annotations

import hashlib
import inspect
import json
import secrets
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextvars import ContextVar, copy_context
from threading import Lock
from typing import Any

METADATA_TIMEOUT = 2.0
_MAX_ENTRIES = 128
_Metadata = int | str
active_build: ContextVar[ProviderBuild | None] = ContextVar(
    "provider_build", default=None
)


def metadata_timeout() -> float:
    build = active_build.get()
    return build.cache.timeout if build is not None else METADATA_TIMEOUT


class ProviderCache:
    """Share discoveries across sampling options but isolate tenants and keys."""

    def __init__(
        self, workers: int, ttl: float, backoff: float, timeout: float
    ) -> None:
        self.ttl = ttl
        self.backoff = backoff
        self.timeout = timeout
        self._secret = secrets.token_bytes(32)
        self._lock = Lock()
        self._workers = workers
        self._pool = ThreadPoolExecutor(workers, thread_name_prefix="esdc-metadata")
        self._pending: dict[bytes, Future[_Metadata]] = {}
        self._metadata: OrderedDict[bytes, tuple[_Metadata, float]] = OrderedDict()
        self._oauth_lock = Lock()
        self._rotated: OrderedDict[bytes, dict[str, Any]] = OrderedDict()

    def digest(self, value: Any) -> bytes:
        data = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        return hashlib.blake2b(data, key=self._secret, digest_size=32).digest()

    def discover(
        self, key: bytes, lookup: Callable[[], _Metadata]
    ) -> tuple[_Metadata, float]:
        """Return a context length or default model with its monotonic expiry."""
        with self._lock:
            hit = self._metadata.get(key)
            if hit and time.monotonic() < hit[1]:
                self._metadata.move_to_end(key)
                return hit
            pending = self._pending.get(key)
            if pending is None:
                # SDK socket timeouts need not bound the entire operation (DNS,
                # pagination, etc.). Never queue behind abandoned discoveries.
                if len(self._pending) >= self._workers:
                    return 0, time.monotonic() + self.backoff
                pending = self._pool.submit(copy_context().run, lookup)
                self._pending[key] = pending
        try:
            value = pending.result(timeout=self.timeout)
            if isinstance(value, int) and value <= 0:
                value = 0
        except Exception:
            value = 0

        with self._lock:
            if self._pending.get(key) is pending:
                expires = time.monotonic() + (self.ttl if value else self.backoff)
                self._metadata[key] = value, expires
                self._metadata.move_to_end(key)
                if len(self._metadata) > _MAX_ENTRIES:
                    self._metadata.popitem(last=False)
            result = self._metadata.get(key, (0, time.monotonic() + self.backoff))

        def finished(task: Future[_Metadata]) -> None:
            with self._lock:
                if self._pending.get(key) is task:
                    del self._pending[key]

        pending.add_done_callback(finished)
        return result

    def refresh(
        self, name: str, oauth: dict[str, Any], refresh: Callable[[], None]
    ) -> None:
        """Serialize refresh and disk persistence across concurrent builds."""
        from esdc.auth import is_token_expired

        key = self.digest((name, oauth))
        with self._oauth_lock:
            tokens = self._rotated.get(key)
            if tokens:
                oauth.update(tokens)
            if is_token_expired(oauth):
                refresh()
                if tokens is None:
                    tokens = {}
                tokens.update(oauth)
                # Both a stale in-memory snapshot and the updated config on
                # disk must follow a rotating refresh token to its next revision.
                self._rotated[key] = tokens
                self._rotated[self.digest((name, tokens))] = tokens
                while len(self._rotated) > _MAX_ENTRIES:
                    self._rotated.popitem(last=False)

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        self._metadata.clear()
        self._rotated.clear()


class ProviderBuild:
    """Record the earliest refresh deadline of a model and all its fallbacks."""

    def __init__(self, cache: ProviderCache) -> None:
        self.cache = cache
        self.expires = float("inf")
        self.oauth_expires = float("inf")
        self.scope = b""

    def select(self, config: dict[str, Any]) -> None:
        self.scope = self.cache.digest(
            {
                k: v
                for k, v in config.items()
                if k not in {"fallback_configs", "reasoning_effort", "temperature"}
            }
        )

    def discover(
        self, identity: tuple[Any, ...], lookup: Callable[[], _Metadata]
    ) -> _Metadata:
        key = self.cache.digest((self.scope.hex(), identity))
        value, expires = self.cache.discover(key, lookup)
        self.expires = min(self.expires, expires)
        return value

    def retry_later(self) -> None:
        self.expires = min(self.expires, time.monotonic() + self.cache.backoff)

    def create(
        self,
        factory: Callable[..., Any],
        config: dict[str, Any],
        cap: int | None,
    ) -> Any:
        token = active_build.set(self)
        try:
            kwargs = {"max_output_tokens": cap} if cap is not None else {}
            if kwargs:
                # Keep legacy single-argument adapters usable, without
                # swallowing TypeError from inside a real provider factory.
                try:
                    inspect.signature(factory).bind(config, **kwargs)
                except TypeError:
                    inspect.signature(factory).bind(config)
                    kwargs.clear()
                except ValueError:
                    pass
            llm = factory(config, **kwargs)
            for cfg in [config, *(config.get("fallback_configs") or ())]:
                oauth = cfg.get("oauth")
                kind = cfg.get("provider_type") or cfg.get("type")
                if kind != "openai" or not isinstance(oauth, dict) or not oauth:
                    continue
                # Same safety margin as esdc.auth.is_token_expired. A failed
                # refresh may have yielded only the remaining fallback models.
                expiry = oauth.get("expires_at")
                if not isinstance(expiry, (int, float)) or expiry <= time.time():
                    self.retry_later()
                else:
                    self.oauth_expires = min(self.oauth_expires, expiry - 60)
            return llm
        finally:
            active_build.reset(token)
