"""Logging configuration and setup for ESDC server."""

# Standard library
import logging
import logging.handlers
import queue
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, cast

from esdc.logging_utils import log_level as _level
from esdc.logging_utils import parse_size
from esdc.metrics import current_request

# Capture DB and search diagnostics at the package boundary as well.
_COMPONENTS = ("esdc", "esdc.server", "esdc.chat", "esdc.providers")


def setup_server_logging(
    config: dict[str, Any] | None = None, *, level: str | None = None
) -> logging.Logger:
    """Setup logging for ESDC server.

    Args:
        config: Optional logging configuration. If None,
        uses Config.get_logging_config().
        level: Explicit CLI override for all application components.

    Returns:
        Logger instance
    """
    from esdc.configs import Config

    if config is None:
        config = Config.get_logging_config()

    server = config.get("server", {})
    server_level = _level(level or server.get("level") or config.get("level", "INFO"))
    file_config = {**config.get("file", {}), **server.get("file", {})}
    console_config = {**config.get("console", {}), **server.get("console", {})}
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(request_prefix)s%(message)s",
        defaults={"request_prefix": ""},
    )
    logger = logging.getLogger("esdc.server")
    handlers: list[logging.Handler] = []
    if file_config.get("enabled", True):
        log_path = file_config.get("path", "logs/esdc.log")
        log_file = Config.get_config_dir() / log_path
        log_file.parent.mkdir(parents=True, exist_ok=True)

        max_size = parse_size(file_config.get("max_size", "10MB"))
        backup_count = file_config.get("backup_count", 5)

        file_handler = logging.handlers.RotatingFileHandler(
            log_file,
            maxBytes=max_size,
            backupCount=backup_count,
            encoding="utf-8",
        )
        file_handler.setLevel(server_level)
        file_handler.setFormatter(formatter)
        handlers.append(file_handler)

    # Reconfigure stdout to UTF-8 on Windows (cp1252 can't encode emojis)
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]

    if console_config.get("enabled", True):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(
            max(server_level, _level(level or console_config.get("level", "DEBUG")))
        )
        console_handler.setFormatter(formatter)
        handlers.append(console_handler)

    # The CLI root RichHandler must not receive the same record a second time.
    previous = set(logger.handlers)
    for name in _COMPONENTS:
        component = logging.getLogger(name)
        component.handlers = handlers.copy() or [logging.NullHandler()]
        component.propagate = False
        component.setLevel(server_level)
    for old in previous:
        old.close()
    for name, section in (
        ("esdc.server.agent", "agent"),
        ("esdc.chat.agent", "agent"),
        ("esdc.chat.tools", "tools"),
    ):
        component = logging.getLogger(name)
        component.propagate = True
        configured_level = level or config.get(section, {}).get("level", "DEBUG")
        component.setLevel(max(server_level, _level(configured_level)))

    # Suppress verbose library logs
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("markdown_it").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)

    logger.info("ESDC Server logging initialized")
    return logger


class _BoundedHandler(logging.handlers.QueueHandler):
    """Drop overflow without blocking inference or recursively writing to stderr."""

    dropped = 0

    def enqueue(self, record: logging.LogRecord) -> None:
        # Snapshot the ID in the producer's context before switching threads.
        request = current_request.get()
        if request is not None and request.request_id not in record.getMessage():
            record.request_prefix = f"[REQUEST {request.request_id}] "
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1


class _Listener(logging.handlers.QueueListener):
    def enqueue_sentinel(self) -> None:
        # Shutdown runs outside the server loop and can wait for a free slot.
        cast(queue.Queue, self.queue).put(None)


@contextmanager
def queued_logging(logger: logging.Logger) -> Iterator[None]:
    """Offload file rotation and terminal writes for the Uvicorn lifetime."""
    sinks = logger.handlers.copy()
    handler = _BoundedHandler(queue.Queue(maxsize=2048))
    listener = _Listener(handler.queue, *sinks, respect_handler_level=True)
    listener.start()
    try:
        for name in _COMPONENTS:
            logging.getLogger(name).handlers = [handler]
        yield
    finally:
        for name in _COMPONENTS:
            logging.getLogger(name).handlers = sinks.copy()
        listener.stop()
        handler.close()
        if handler.dropped:
            logger.warning("Dropped %d log records during overload", handler.dropped)


def get_request_logger() -> logging.Logger:
    """Get request logger for middleware."""
    return logging.getLogger("esdc.server.middleware")


def get_agent_logger() -> logging.Logger:
    """Get agent logger for streaming responses."""
    return logging.getLogger("esdc.server.agent")
