"""FastAPI dependency helpers for request and trace context."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated
from uuid import uuid4

from fastapi import Header

REQUEST_ID_HEADER = "X-Request-ID"
TRACE_ID_HEADER = "X-Trace-ID"
REQUEST_ID_PREFIX = "req"
TRACE_ID_PREFIX = "trace"


@dataclass(frozen=True, slots=True)
class ApiRequestContext:
    """Traceable API request context.

    The API must carry request and trace IDs through retrieval, logging,
    citations, and future answer generation. This model is intentionally small
    and framework-light so tests can validate it without running a server.
    """

    request_id: str
    trace_id: str


def _normalize_optional_header(value: str | None) -> str | None:
    """Normalize an optional incoming header value."""
    if value is None:
        return None

    normalized = value.strip()
    if not normalized:
        return None

    return normalized


def generate_request_id() -> str:
    """Generate a request ID suitable for API responses and logs."""
    return f"{REQUEST_ID_PREFIX}_{uuid4().hex}"


def generate_trace_id() -> str:
    """Generate a trace ID suitable for replaying retrieval decisions."""
    return f"{TRACE_ID_PREFIX}_{uuid4().hex}"


def build_request_context(
    request_id: str | None = None,
    trace_id: str | None = None,
) -> ApiRequestContext:
    """Build request context from optional inbound IDs.

    Blank inbound values are treated as missing and replaced with generated IDs.
    """

    normalized_request_id = _normalize_optional_header(request_id)
    normalized_trace_id = _normalize_optional_header(trace_id)

    return ApiRequestContext(
        request_id=normalized_request_id or generate_request_id(),
        trace_id=normalized_trace_id or generate_trace_id(),
    )


def get_request_context(
    x_request_id: Annotated[str | None, Header(alias=REQUEST_ID_HEADER)] = None,
    x_trace_id: Annotated[str | None, Header(alias=TRACE_ID_HEADER)] = None,
) -> ApiRequestContext:
    """FastAPI dependency that resolves request and trace IDs from headers."""
    return build_request_context(
        request_id=x_request_id,
        trace_id=x_trace_id,
    )
