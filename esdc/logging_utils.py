"""Logging options shared by the chat CLI and server."""

import logging


def parse_size(size_str: str) -> int:
    """Parse a rotation size in bytes or with a binary KB, MB or GB suffix."""
    size = size_str.upper().strip()
    for suffix, multiplier in (("KB", 1024), ("MB", 1024**2), ("GB", 1024**3)):
        if size.endswith(suffix):
            return int(size[: -len(suffix)]) * multiplier
    return int(size)


def log_level(name: str) -> int:
    """Map Uvicorn trace and ESDC's legacy '0' level to Python levels."""
    if name == "0":
        return logging.CRITICAL + 1
    if name.lower() == "trace":
        return logging.DEBUG
    parsed = logging.getLevelName(name.upper())
    return parsed if isinstance(parsed, int) else logging.INFO
