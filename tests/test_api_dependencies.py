"""Tests for API request context and error helpers."""

from __future__ import annotations

import re

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from project5_ai.api.dependencies import (
    REQUEST_ID_HEADER,
    TRACE_ID_HEADER,
    ApiRequestContext,
    build_request_context,
    generate_request_id,
    generate_trace_id,
    get_request_context,
)
from project5_ai.api.errors import ApiErrorCode, build_error_response, build_http_exception
from project5_ai.api.schemas import ApiErrorResponse

REQUEST_ID_PATTERN = re.compile(r"^req_[0-9a-f]{32}$")
TRACE_ID_PATTERN = re.compile(r"^trace_[0-9a-f]{32}$")


def test_header_names_are_explicit() -> None:
    assert REQUEST_ID_HEADER == "X-Request-ID"
    assert TRACE_ID_HEADER == "X-Trace-ID"


def test_generated_request_and_trace_ids_are_stable_shape() -> None:
    request_id = generate_request_id()
    trace_id = generate_trace_id()

    assert REQUEST_ID_PATTERN.match(request_id)
    assert TRACE_ID_PATTERN.match(trace_id)
    assert request_id != generate_request_id()
    assert trace_id != generate_trace_id()


def test_build_request_context_generates_missing_ids() -> None:
    context = build_request_context()

    assert isinstance(context, ApiRequestContext)
    assert REQUEST_ID_PATTERN.match(context.request_id)
    assert TRACE_ID_PATTERN.match(context.trace_id)


def test_build_request_context_preserves_inbound_ids() -> None:
    context = build_request_context(
        request_id="req_external_001",
        trace_id="trace_external_001",
    )

    assert context.request_id == "req_external_001"
    assert context.trace_id == "trace_external_001"


def test_build_request_context_replaces_blank_headers() -> None:
    context = build_request_context(
        request_id="   ",
        trace_id="   ",
    )

    assert REQUEST_ID_PATTERN.match(context.request_id)
    assert TRACE_ID_PATTERN.match(context.trace_id)


def test_get_request_context_is_directly_testable() -> None:
    context = get_request_context(
        x_request_id="req_header_001",
        x_trace_id="trace_header_001",
    )

    assert context == ApiRequestContext(
        request_id="req_header_001",
        trace_id="trace_header_001",
    )


def test_api_error_codes_are_stable_strings() -> None:
    assert ApiErrorCode.BAD_REQUEST == "bad_request"
    assert ApiErrorCode.INDEX_UNAVAILABLE == "index_unavailable"
    assert ApiErrorCode.RETRIEVAL_FAILED == "retrieval_failed"
    assert ApiErrorCode.INTERNAL_ERROR == "internal_error"


def test_build_error_response_returns_schema_contract() -> None:
    context = ApiRequestContext(
        request_id="req_001",
        trace_id="trace_001",
    )

    response = build_error_response(
        context=context,
        error_code=ApiErrorCode.RETRIEVAL_FAILED,
        message="Retrieval failed.",
    )

    assert isinstance(response, ApiErrorResponse)
    assert response.status == "error"
    assert response.request_id == "req_001"
    assert response.trace_id == "trace_001"
    assert response.error_code == "retrieval_failed"
    assert response.message == "Retrieval failed."


def test_build_error_response_reuses_schema_validation() -> None:
    context = ApiRequestContext(
        request_id="req_001",
        trace_id="trace_001",
    )

    with pytest.raises(ValidationError):
        build_error_response(
            context=context,
            error_code=ApiErrorCode.BAD_REQUEST,
            message="   ",
        )


def test_build_http_exception_carries_traceable_payload() -> None:
    context = ApiRequestContext(
        request_id="req_http_001",
        trace_id="trace_http_001",
    )

    exc = build_http_exception(
        status_code=503,
        context=context,
        error_code=ApiErrorCode.INDEX_UNAVAILABLE,
        message="Local vector index is unavailable.",
    )

    assert isinstance(exc, HTTPException)
    assert exc.status_code == 503
    assert exc.detail == {
        "status": "error",
        "request_id": "req_http_001",
        "trace_id": "trace_http_001",
        "error_code": "index_unavailable",
        "message": "Local vector index is unavailable.",
    }
