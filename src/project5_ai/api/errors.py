"""Structured API error helpers."""

from __future__ import annotations

from fastapi import HTTPException

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import ApiErrorResponse


class ApiErrorCode:
    """Stable API error codes.

    Keep these values stable because clients, logs, and dashboards may depend
    on them once the API becomes operational.
    """

    BAD_REQUEST = "bad_request"
    INDEX_UNAVAILABLE = "index_unavailable"
    RETRIEVAL_FAILED = "retrieval_failed"
    INTERNAL_ERROR = "internal_error"


def build_error_response(
    *,
    context: ApiRequestContext,
    error_code: str,
    message: str,
) -> ApiErrorResponse:
    """Build a traceable API error response."""
    return ApiErrorResponse(
        request_id=context.request_id,
        trace_id=context.trace_id,
        error_code=error_code,
        message=message,
    )


def build_http_exception(
    *,
    status_code: int,
    context: ApiRequestContext,
    error_code: str,
    message: str,
) -> HTTPException:
    """Build a FastAPI HTTPException with the standard error payload."""
    response = build_error_response(
        context=context,
        error_code=error_code,
        message=message,
    )
    return HTTPException(
        status_code=status_code,
        detail=response.model_dump(mode="json"),
    )
