"""Structured logging configuration for Project 5."""

from __future__ import annotations

import json
import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TextIO

from project5_ai.config.settings import Settings, get_settings

_REQUEST_ID: ContextVar[str | None] = ContextVar("project5_request_id", default=None)

_STANDARD_LOG_RECORD_FIELDS = frozenset(
    logging.LogRecord(
        name="",
        level=0,
        pathname="",
        lineno=0,
        msg="",
        args=(),
        exc_info=None,
    ).__dict__
) | {"asctime", "message", "request_id"}


class RequestIdFilter(logging.Filter):
    """Attach the active request ID to each log record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.request_id = get_request_id() or "-"
        return True


class JsonFormatter(logging.Formatter):
    """Format log records as compact JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": getattr(record, "request_id", "-"),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }

        extras = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _STANDARD_LOG_RECORD_FIELDS and not key.startswith("_")
        }

        if extras:
            payload["extra"] = extras

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str, separators=(",", ":"))


def set_request_id(request_id: str | None) -> None:
    """Set the request ID for the current execution context."""

    cleaned_request_id = request_id.strip() if request_id else None
    _REQUEST_ID.set(cleaned_request_id or None)


def get_request_id() -> str | None:
    """Return the active request ID for the current execution context."""

    return _REQUEST_ID.get()


@contextmanager
def request_context(request_id: str) -> Iterator[None]:
    """Temporarily bind a request ID for logs emitted inside the context."""

    token = _REQUEST_ID.set(request_id)
    try:
        yield
    finally:
        _REQUEST_ID.reset(token)


def configure_logging(settings: Settings | None = None, stream: TextIO | None = None) -> None:
    """Configure root logging for the application."""

    resolved_settings = settings or get_settings()

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setLevel(resolved_settings.log_level)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(resolved_settings.log_level)

    for noisy_logger_name in ("httpx", "urllib3"):
        logging.getLogger(noisy_logger_name).setLevel(logging.WARNING)


def get_logger(name: str = "project5_ai") -> logging.Logger:
    """Return a project logger."""

    return logging.getLogger(name)
