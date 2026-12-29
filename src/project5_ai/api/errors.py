"""Structured API error helpers."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from fastapi import HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from project5_ai.api.dependencies import REQUEST_ID_HEADER, TRACE_ID_HEADER, ApiRequestContext
from project5_ai.api.request_limits import MAX_VALIDATION_ERROR_ITEMS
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
# Events where the service could not serve the request. They are logged as
# errors. Every other failure line is a warning.
SERVICE_FAILURE_EVENTS = frozenset({"search_failed", "answer_failed"})


def capped_text(value: str, limit: int) -> str:
    """Return the text, cut to the limit with a visible mark when it was longer."""
    if len(value) <= limit:
        return value
    return value[:limit] + LOG_TRUNCATION_MARK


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

    The record also carries each value as a field of its own, cut to the same
    limits, so the JSON service log can be filtered without parsing the line.
    A request the service could not serve is an ERROR; an answer it chose to
    withhold is a WARNING.
    """
    level = logging.ERROR if event in SERVICE_FAILURE_EVENTS else logging.WARNING
    FAILURE_LOGGER.log(
        level,
        "%s request_id=%s trace_id=%s reason=%s query=\"%s\" detail=\"%s\"",
        event,
        escape_for_log(context.request_id, limit=LOG_ID_LIMIT),
        escape_for_log(context.trace_id, limit=LOG_ID_LIMIT),
        reason,
        escape_for_log(query, limit=LOG_QUERY_LIMIT),
        escape_for_log(detail, limit=LOG_DETAIL_LIMIT),
        extra={
            "event": event,
            "request_id": capped_text(context.request_id, LOG_ID_LIMIT),
            "trace_id": capped_text(context.trace_id, LOG_ID_LIMIT),
            "reason": reason,
            "query": capped_text(query, LOG_QUERY_LIMIT),
            "query_length": len(query),
            "detail": capped_text(detail, LOG_DETAIL_LIMIT),
        },
    )


def unexpected_error_detail(error: BaseException) -> str:
    """Return the type of an unexpected error and the place it was raised, for the log.

    Its message is left out: nobody chose its words, so it can hold anything.
    The web server still writes the whole traceback to its own log.
    """
    traceback = error.__traceback__
    place = "unknown"
    while traceback is not None:
        code = traceback.tb_frame.f_code
        place = f"{Path(code.co_filename).name}:{traceback.tb_lineno} in {code.co_name}"
        traceback = traceback.tb_next
    return f"{type(error).__name__} at {place}"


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
TOO_MANY_ERRORS_TYPE = "too_many_errors"
REQUEST_TOO_LARGE_CODE = "REQUEST_TOO_LARGE"
REQUEST_TOO_LARGE_MESSAGE = "The request body is too large."
REQUEST_TOO_LARGE_REASON = "body_too_large"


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
    """Write one line for a refused request. It names fields, never their values.

    The record also carries the same facts as fields of its own, cut to the
    same limits, for the JSON service log.
    """
    labels = [_error_label(item) for item in items[:LOG_VALIDATION_ERROR_LIMIT]]
    shown = "; ".join(labels)
    request_id = request.headers.get(REQUEST_ID_HEADER) or "-"
    trace_id = request.headers.get(TRACE_ID_HEADER) or "-"
    FAILURE_LOGGER.warning(
        "request_invalid request_id=%s trace_id=%s reason=%s path=\"%s\" detail=\"%s\"",
        escape_for_log(request_id, limit=LOG_ID_LIMIT),
        escape_for_log(trace_id, limit=LOG_ID_LIMIT),
        INVALID_REQUEST_REASON,
        escape_for_log(request.url.path, limit=LOG_ID_LIMIT),
        escape_for_log(f"errors={len(items)} {shown}", limit=LOG_DETAIL_LIMIT),
        extra={
            "event": "request_invalid",
            "request_id": capped_text(request_id, LOG_ID_LIMIT),
            "trace_id": capped_text(trace_id, LOG_ID_LIMIT),
            "reason": INVALID_REQUEST_REASON,
            "path": capped_text(request.url.path, LOG_ID_LIMIT),
            "error_count": len(items),
            "errors": [capped_text(label, LOG_ID_LIMIT) for label in labels],
        },
    )


def request_validation_response(
    request: Request,
    exc: RequestValidationError,
) -> JSONResponse:
    """Build the 422 response for a request that failed validation, and log it.

    The log line counts every error. The response lists at most
    MAX_VALIDATION_ERROR_ITEMS of them; see shown_validation_items.
    """
    items = validation_error_items(exc.errors())
    log_request_validation_failure(request=request, items=items)
    return JSONResponse(status_code=422, content={"detail": shown_validation_items(items)})


def shown_validation_items(items: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the items a 422 response lists.

    Up to the limit, that is every item. Beyond it, the first ones are kept and
    one last item of a fixed type says how many were left out, so a client can
    tell a cut list from a complete one.
    """
    if len(items) <= MAX_VALIDATION_ERROR_ITEMS:
        return list(items)

    left_out = len(items) - MAX_VALIDATION_ERROR_ITEMS
    return [
        *items[:MAX_VALIDATION_ERROR_ITEMS],
        {
            "type": TOO_MANY_ERRORS_TYPE,
            "loc": [],
            "msg": f"{left_out} more errors are not listed.",
        },
    ]


def request_too_large_response() -> JSONResponse:
    """Build the 413 response for a body over the limit. It is the same for every request."""
    return JSONResponse(
        status_code=413,
        content={
            "detail": {
                "code": REQUEST_TOO_LARGE_CODE,
                "message": REQUEST_TOO_LARGE_MESSAGE,
            }
        },
    )


def log_request_too_large(
    *,
    path: str,
    request_id: str,
    trace_id: str,
    declared_bytes: int | None,
    limit_bytes: int,
) -> None:
    """Write one line for a refused body. It holds sizes, never any of the body.

    declared_bytes is the Content-Length of the request, or None when the body
    came without one and was refused while it was read.
    """
    declared = "none" if declared_bytes is None else str(declared_bytes)
    FAILURE_LOGGER.warning(
        "request_too_large request_id=%s trace_id=%s reason=%s path=\"%s\" detail=\"%s\"",
        escape_for_log(request_id, limit=LOG_ID_LIMIT),
        escape_for_log(trace_id, limit=LOG_ID_LIMIT),
        REQUEST_TOO_LARGE_REASON,
        escape_for_log(path, limit=LOG_ID_LIMIT),
        f"limit_bytes={limit_bytes} declared_bytes={declared}",
        extra={
            "event": "request_too_large",
            "request_id": capped_text(request_id, LOG_ID_LIMIT),
            "trace_id": capped_text(trace_id, LOG_ID_LIMIT),
            "reason": REQUEST_TOO_LARGE_REASON,
            "path": capped_text(path, LOG_ID_LIMIT),
            "limit_bytes": limit_bytes,
            "declared_bytes": declared_bytes,
        },
    )
