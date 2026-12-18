"""Tool argument parsing and opt-in caching for trusted reusable inputs."""

import copy
import hashlib
import json
from typing import Any

_json_cache: dict[bytes, dict[str, Any]] = {}

# Cache statistics for JSON parsing cache
_json_cache_hits: int = 0
_json_cache_misses: int = 0

# Cache configuration
MAX_JSON_CACHE_SIZE = 256


def _hash_messages(messages: Any) -> str:
    """Generate stable hash for messages.

    Used as cache key for message conversion memoization.

    Args:
        messages: Messages to hash (list or tuple)

    Returns:
        SHA256 hash string (first 16 chars)
    """
    try:
        messages_list = list(messages) if hasattr(messages, "__iter__") else [messages]

        json_str = json.dumps(
            messages_list,
            sort_keys=True,
            default=str,
        )

        return hashlib.sha256(json_str.encode()).hexdigest()[:16]
    except (TypeError, ValueError):
        return str(id(messages))


def _hash_json_args(args_str: str) -> str:
    """Hash JSON argument string for caching.

    Args:
        args_str: JSON string of arguments

    Returns:
        Hash of normalized JSON (first 8 chars)
    """
    try:
        args = json.loads(args_str) if args_str else {}
        normalized = json.dumps(args, sort_keys=True)
        return hashlib.sha256(normalized.encode()).hexdigest()[:8]
    except (json.JSONDecodeError, TypeError):
        return hashlib.sha256(args_str.encode()).hexdigest()[:8]


def parse_tool_arguments(args_str: str | None) -> dict[str, Any]:
    """Parse once into request-local data without retaining client arguments."""
    if not args_str:
        return {}
    try:
        parsed = json.loads(args_str)
    except (ValueError, TypeError, RecursionError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def get_parsed_json(args_str: str) -> dict[str, Any]:
    """Get parsed JSON with caching.

    Caches parsed JSON argument strings to avoid repeated parsing.

    Args:
        args_str: JSON string of function call arguments

    Returns:
        Parsed dictionary (empty dict on parse error)
    """
    global _json_cache, _json_cache_hits, _json_cache_misses

    if not args_str:
        return {}

    cache_key = hashlib.sha256(args_str.encode()).digest()

    if cache_key in _json_cache:
        _json_cache_hits += 1
        return copy.deepcopy(_json_cache[cache_key])

    _json_cache_misses += 1

    parsed = parse_tool_arguments(args_str)

    if len(_json_cache) >= MAX_JSON_CACHE_SIZE:
        _json_cache.pop(next(iter(_json_cache)))

    _json_cache[cache_key] = parsed
    return copy.deepcopy(parsed)


def clear_all_caches():
    """Clear all caches.

    Useful for testing and memory management.
    """
    global _json_cache, _json_cache_hits, _json_cache_misses
    _json_cache.clear()
    _json_cache_hits = 0
    _json_cache_misses = 0


def get_cache_stats() -> dict[str, Any]:
    """Get cache statistics for monitoring.

    Returns:
        Dict with cache sizes and hit rates
    """
    global _json_cache_hits, _json_cache_misses
    total = _json_cache_hits + _json_cache_misses
    return {
        "json_cache_size": len(_json_cache),
        "json_cache_max": MAX_JSON_CACHE_SIZE,
        "json_cache_hits": _json_cache_hits,
        "json_cache_misses": _json_cache_misses,
        "json_cache_hit_rate": _json_cache_hits / total if total > 0 else None,
    }
