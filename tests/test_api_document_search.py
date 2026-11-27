"""Tests for the documents search API endpoint contract."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import FastAPI

from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import (
    ApiTrace,
    DocumentSearchRequest,
    DocumentSearchResponse,
)
from project5_ai.api.search_service import DocumentSearchServiceError


async def async_post(
    app: FastAPI,
    path: str,
    *,
    json: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Execute an ASGI POST request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.post(path, json=json, headers=headers)


async def async_get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.get(path)


def post(
    app: FastAPI,
    path: str,
    *,
    json: dict[str, Any],
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    """Execute an ASGI POST request from a synchronous test."""
    return asyncio.run(async_post(app, path, json=json, headers=headers))


def get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request from a synchronous test."""
    return asyncio.run(async_get(app, path))


def build_empty_response(
    *,
    request: DocumentSearchRequest,
    context: ApiRequestContext,
) -> DocumentSearchResponse:
    """Build a deterministic empty search response for endpoint tests."""
    return DocumentSearchResponse(
        status="empty",
        query=request.query,
        request_id=context.request_id,
        trace_id=context.trace_id,
        total_results=0,
        results=[],
        debug_trace=None,
    )


def test_documents_search_returns_handler_response() -> None:
    app = create_app(document_search_handler=build_empty_response)

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
            "top_k": 5,
            "mode": "hybrid",
        },
        headers={
            "X-Request-ID": "req_contract_001",
            "X-Trace-ID": "trace_contract_001",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "empty",
        "query": "show Real-time-personalization-pipeline streaming events",
        "request_id": "req_contract_001",
        "trace_id": "trace_contract_001",
        "total_results": 0,
        "results": [],
        "debug_trace": None,
    }


def test_documents_search_generates_missing_request_ids() -> None:
    app = create_app(document_search_handler=build_empty_response)

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
        },
    )

    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "empty"
    assert payload["request_id"].startswith("req_")
    assert payload["trace_id"].startswith("trace_")
    assert payload["total_results"] == 0


def test_documents_search_passes_request_fields_to_handler() -> None:
    seen: dict[str, Any] = {}

    def fake_handler(
        request: DocumentSearchRequest,
        context: ApiRequestContext,
    ) -> DocumentSearchResponse:
        seen["request"] = request.model_dump(mode="json")
        seen["context"] = context

        return DocumentSearchResponse(
            status="empty",
            query=request.query,
            request_id=context.request_id,
            trace_id=context.trace_id,
            total_results=0,
            results=[],
            debug_trace=ApiTrace(
                request_id=context.request_id,
                trace_id=context.trace_id,
                route="vector_search",
                search_mode=request.mode,
                reranked=request.rerank,
                latency_ms=None,
                details={
                    "implementation": "fake_handler",
                    "filters": request.filters.model_dump(
                        mode="json",
                        exclude_none=True,
                    ),
                    "top_k": request.top_k,
                },
            ),
        )

    app = create_app(document_search_handler=fake_handler)

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show ML-Pipeline-Anomaly-Detection anomalies",
            "top_k": 10,
            "mode": "hybrid",
            "rerank": True,
            "debug": True,
            "filters": {
                "source_project": "project4",
                "domain_tag": "anomaly_detection",
            },
        },
        headers={
            "X-Request-ID": "req_debug_001",
            "X-Trace-ID": "trace_debug_001",
        },
    )

    payload = response.json()

    assert response.status_code == 200
    assert seen["request"]["query"] == "show ML-Pipeline-Anomaly-Detection anomalies"
    assert seen["request"]["top_k"] == 10
    assert seen["request"]["mode"] == "hybrid"
    assert seen["request"]["rerank"] is True
    assert seen["request"]["debug"] is True
    assert seen["request"]["filters"]["source_project"] == "project4"
    assert seen["request"]["filters"]["domain_tag"] == "anomaly_detection"
    assert seen["context"].request_id == "req_debug_001"
    assert seen["context"].trace_id == "trace_debug_001"
    assert payload["debug_trace"] == {
        "request_id": "req_debug_001",
        "trace_id": "trace_debug_001",
        "route": "vector_search",
        "search_mode": "hybrid",
        "reranked": True,
        "latency_ms": None,
        "details": {
            "implementation": "fake_handler",
            "filters": {
                "source_project": "project4",
                "domain_tag": "anomaly_detection",
            },
            "top_k": 10,
        },
    }


def test_documents_search_rejects_invalid_request_body_before_handler() -> None:
    def failing_handler(
        request: DocumentSearchRequest,
        context: ApiRequestContext,
    ) -> DocumentSearchResponse:
        raise AssertionError("handler should not be called for invalid request body")

    app = create_app(document_search_handler=failing_handler)

    response = post(
        app,
        "/documents/search",
        json={
            "query": "   ",
        },
    )

    assert response.status_code == 422


def test_documents_search_maps_service_error_to_503() -> None:
    def failing_handler(
        request: DocumentSearchRequest,
        context: ApiRequestContext,
    ) -> DocumentSearchResponse:
        raise DocumentSearchServiceError("missing vector index file")

    app = create_app(document_search_handler=failing_handler)

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
        },
        headers={
            "X-Request-ID": "req_error_001",
            "X-Trace-ID": "trace_error_001",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "RETRIEVAL_FAILED",
            "message": "Search could not be completed.",
            "request_id": "req_error_001",
            "trace_id": "trace_error_001",
        }
    }


def test_openapi_schema_includes_documents_search_endpoint() -> None:
    app = create_app(document_search_handler=build_empty_response)

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/documents/search" in response.json()["paths"]
