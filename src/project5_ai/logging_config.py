"""Structured logging configuration for AI-Decision-Intelligence-Layer."""

from __future__ import annotations

import json
import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Final, TextIO

from project5_ai.config.settings import Settings, get_settings

SERVICE_LOGGER_NAME: Final[str] = "project5_ai"
LOG_LEVEL_ENVIRONMENT_VARIABLE: Final[str] = "PROJECT5_LOG_LEVEL"
DEFAULT_SERVICE_LOG_LEVEL: Final[str] = "INFO"
SERVICE_LOG_LEVELS: Final[tuple[str, ...]] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
_SERVICE_HANDLER_MARK: Final[str] = "project5_service_handler"
# A bound request ID comes from a request header. It is cut here, where it is
# bound, so the request_id of every log line has a bounded length. The limit
# and the mark are the ones the failure log uses for IDs.
BOUND_REQUEST_ID_LIMIT: Final[int] = 80
BOUND_REQUEST_ID_TRUNCATION_MARK: Final[str] = "...[truncated]"


def bounded_request_id(request_id: str) -> str:
    """Return a request ID cut to the limit, with a visible mark when it was longer."""
    if len(request_id) <= BOUND_REQUEST_ID_LIMIT:
        return request_id
    return request_id[:BOUND_REQUEST_ID_LIMIT] + BOUND_REQUEST_ID_TRUNCATION_MARK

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
    """Attach a request ID to each log record.

    The ID bound to the running request wins. Outside a bound request, an ID
    the record already carries is kept, so a line written for a request by a
    route that binds no ID still names that request.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        own = getattr(record, "request_id", None)
        record.request_id = get_request_id() or (own if isinstance(own, str) and own else "-")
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
    _REQUEST_ID.set(bounded_request_id(cleaned_request_id) if cleaned_request_id else None)


def get_request_id() -> str | None:
    """Return the active request ID for the current execution context."""

    return _REQUEST_ID.get()


@contextmanager
def request_context(request_id: str) -> Iterator[None]:
    """Temporarily bind a request ID for logs emitted inside the context.

    The bound value is cut to BOUND_REQUEST_ID_LIMIT characters.
    """

    token = _REQUEST_ID.set(bounded_request_id(request_id))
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


def service_log_level() -> str:
    """Return the log level of the running service.

    It is read from PROJECT5_LOG_LEVEL only. A missing or unknown value gives
    INFO. No settings file and no .env file is read for it.
    """
    value = os.environ.get(LOG_LEVEL_ENVIRONMENT_VARIABLE, DEFAULT_SERVICE_LOG_LEVEL)
    level = value.strip().upper()
    return level if level in SERVICE_LOG_LEVELS else DEFAULT_SERVICE_LOG_LEVEL


def remove_service_logging() -> None:
    """Remove the handler configure_service_logging attached, if there is one."""
    logger = logging.getLogger(SERVICE_LOGGER_NAME)
    for handler in list(logger.handlers):
        if getattr(handler, _SERVICE_HANDLER_MARK, False):
            logger.removeHandler(handler)
    logger.setLevel(logging.NOTSET)


def configure_service_logging(stream: TextIO | None = None) -> logging.Handler:
    """Write every project5_ai log record as one JSON line.

    One handler is attached to the project5_ai logger; the root logger and the
    loggers of the web server are left alone. Calling it again replaces the
    handler, so there is never more than one. The stream defaults to standard
    output, which is what a container log collects.

    Without this, the process has no handler for these loggers: records below
    WARNING are dropped, and the others are printed as a bare message with
    none of their fields.
    """
    remove_service_logging()
    level = service_log_level()

    handler = logging.StreamHandler(stream or sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(JsonFormatter())
    handler.addFilter(RequestIdFilter())
    setattr(handler, _SERVICE_HANDLER_MARK, True)

    logger = logging.getLogger(SERVICE_LOGGER_NAME)
    logger.addHandler(handler)
    logger.setLevel(level)
    return handler
