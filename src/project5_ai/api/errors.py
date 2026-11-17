"""Structured API error helpers."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from project5_ai.api.dependencies import REQUEST_ID_HEADER, TRACE_ID_HEADER, ApiRequestContext
from project5_ai.api.schemas import ApiErrorResponse
from project5_ai.logging_config import get_logger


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


FAILURE_LOGGER = get_logger("project5_ai.api.failures")
LOG_QUERY_LIMIT = 120
LOG_DETAIL_LIMIT = 400
LOG_ID_LIMIT = 80
LOG_TRUNCATION_MARK = "...[truncated]"


def escape_for_log(value: str, *, limit: int) -> str:
    """Return a value as printable ASCII on one line, capped in length.

    Line breaks, control characters, backslashes, double quotes and non-ASCII
    characters are written as escapes, so one failure is always one log line and
    a value cannot fake a second line or a second field.
    """
    escaped = value.encode("unicode_escape").decode("ascii").replace("\"", "\\\"")
    if len(escaped) > limit:
        return escaped[:limit] + LOG_TRUNCATION_MARK
    return escaped


def log_request_failure(
    *,
    event: str,
    context: ApiRequestContext,
    reason: str,
    query: str,
    detail: str,
) -> None:
    """Write the detail of a failed request to the server log as one line.

    This is the only place the detail goes. It is never sent to the client and
    never written to an audit record.
    """
    FAILURE_LOGGER.warning(
        "%s request_id=%s trace_id=%s reason=%s query=\"%s\" detail=\"%s\"",
        event,
        escape_for_log(context.request_id, limit=LOG_ID_LIMIT),
        escape_for_log(context.trace_id, limit=LOG_ID_LIMIT),
        reason,
        escape_for_log(query, limit=LOG_QUERY_LIMIT),
        escape_for_log(detail, limit=LOG_DETAIL_LIMIT),
    )


def service_unavailable(
    *,
    context: ApiRequestContext,
    code: str,
    message: str,
) -> HTTPException:
    """Build the 503 response. The message must be one of the fixed sentences."""
    return HTTPException(
        status_code=503,
        detail={
            "code": code,
            "message": message,
            "request_id": context.request_id,
            "trace_id": context.trace_id,
        },
    )


INVALID_REQUEST_REASON = "invalid_request"
VALIDATION_FALLBACK_TYPE = "value_error"
VALIDATION_FALLBACK_MESSAGE = "Invalid request."
LOG_VALIDATION_ERROR_LIMIT = 5


def encodable_text(value: object) -> str:
    """Return text that can always be encoded as UTF-8.

    A lone surrogate cannot be encoded, so it is written as a visible escape
    such as \\ud800. Every other character is kept as it is.
    """
    return str(value).encode("utf-8", errors="backslashreplace").decode("utf-8")


def validation_error_items(errors: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Return what a client may see of request-validation errors.

    Each item carries type, loc and msg only. The refused input and the error
    context are left out, so the body repeats nothing the client sent except
    the field names in loc.
    """
    items: list[dict[str, Any]] = []
    for error in errors:
        location = error.get("loc") or ()
        items.append(
            {
                "type": encodable_text(error.get("type") or VALIDATION_FALLBACK_TYPE),
                "loc": [
                    part if type(part) is int else encodable_text(part) for part in location
                ],
                "msg": encodable_text(error.get("msg") or VALIDATION_FALLBACK_MESSAGE),
            }
        )
    return items


def _error_label(item: Mapping[str, Any]) -> str:
    return str(item["type"]) + "@" + ".".join(str(part) for part in item["loc"])


def log_request_validation_failure(
    *,
    request: Request,
    items: Sequence[Mapping[str, Any]],
) -> None:
    """Write one line for a refused request. It names fields, never their values."""
    shown = "; ".join(_error_label(item) for item in items[:LOG_VALIDATION_ERROR_LIMIT])
    FAILURE_LOGGER.warning(
        "request_invalid request_id=%s trace_id=%s reason=%s path=\"%s\" detail=\"%s\"",
        escape_for_log(request.headers.get(REQUEST_ID_HEADER) or "-", limit=LOG_ID_LIMIT),
        escape_for_log(request.headers.get(TRACE_ID_HEADER) or "-", limit=LOG_ID_LIMIT),
        INVALID_REQUEST_REASON,
        escape_for_log(request.url.path, limit=LOG_ID_LIMIT),
        escape_for_log(f"errors={len(items)} {shown}", limit=LOG_DETAIL_LIMIT),
    )


def request_validation_response(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Build the 422 response for a request that failed validation, and log it."""
    items = validation_error_items(exc.errors())
    log_request_validation_failure(request=request, items=items)
    return JSONResponse(status_code=422, content={"detail": items})
