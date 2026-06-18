"""Tests for the no-LLM retrieve API endpoint."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import FastAPI

from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import RetrieveRequest, RetrieveResponse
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


def build_empty_retrieve_response(
    *,
    request: RetrieveRequest,
    context: ApiRequestContext,
) -> RetrieveResponse:
    """Build a deterministic empty retrieve response for endpoint tests."""
    return RetrieveResponse(
        status="empty",
        query=request.query,
        request_id=context.request_id,
        trace_id=context.trace_id,
        total_results=0,
        results=[],
        debug_trace=None,
    )


def test_retrieve_returns_handler_response_without_answer_generation() -> None:
    app = create_app(retrieve_handler=build_empty_retrieve_response)

    response = post(
        app,
        "/retrieve",
        json={
            "query": "show Project 1 streaming events",
            "top_k": 5,
            "mode": "hybrid",
            "min_score": 0.1,
        },
        headers={
            "X-Request-ID": "req_retrieve_001",
            "X-Trace-ID": "trace_retrieve_001",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "empty",
        "query": "show Project 1 streaming events",
        "request_id": "req_retrieve_001",
        "trace_id": "trace_retrieve_001",
        "total_results": 0,
        "results": [],
        "debug_trace": None,
    }
    assert "answer" not in response.json()


def test_retrieve_passes_min_score_to_handler() -> None:
    seen: dict[str, Any] = {}

    def fake_handler(
        request: RetrieveRequest,
        context: ApiRequestContext,
    ) -> RetrieveResponse:
        seen["request"] = request.model_dump(mode="json")
        seen["context"] = context

        return RetrieveResponse(
            status="empty",
            query=request.query,
            request_id=context.request_id,
            trace_id=context.trace_id,
            total_results=0,
            results=[],
            debug_trace=None,
        )

    app = create_app(retrieve_handler=fake_handler)

    response = post(
        app,
        "/retrieve",
        json={
            "query": "show Project 1 streaming events",
            "top_k": 5,
            "mode": "hybrid",
            "min_score": 0.25,
            "filters": {
                "source_project": "project1",
            },
        },
        headers={
            "X-Request-ID": "req_min_score_001",
            "X-Trace-ID": "trace_min_score_001",
        },
    )

    assert response.status_code == 200
    assert seen["request"]["query"] == "show Project 1 streaming events"
    assert seen["request"]["min_score"] == 0.25
    assert seen["request"]["filters"]["source_project"] == "project1"
    assert seen["context"].request_id == "req_min_score_001"
    assert seen["context"].trace_id == "trace_min_score_001"


def test_retrieve_rejects_invalid_request_body_before_handler() -> None:
    def failing_handler(
        request: RetrieveRequest,
        context: ApiRequestContext,
    ) -> RetrieveResponse:
        raise AssertionError("handler should not be called for invalid request body")

    app = create_app(retrieve_handler=failing_handler)

    response = post(
        app,
        "/retrieve",
        json={
            "query": "show Project 1 streaming events",
            "min_score": 2.0,
        },
    )

    assert response.status_code == 422


def test_retrieve_maps_service_error_to_503() -> None:
    def failing_handler(
        request: RetrieveRequest,
        context: ApiRequestContext,
    ) -> RetrieveResponse:
        raise DocumentSearchServiceError("missing vector index file")

    app = create_app(retrieve_handler=failing_handler)

    response = post(
        app,
        "/retrieve",
        json={
            "query": "show Project 1 streaming events",
        },
        headers={
            "X-Request-ID": "req_retrieve_error_001",
            "X-Trace-ID": "trace_retrieve_error_001",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "RETRIEVAL_FAILED",
            "message": "missing vector index file",
            "request_id": "req_retrieve_error_001",
            "trace_id": "trace_retrieve_error_001",
        }
    }


def test_openapi_schema_includes_retrieve_endpoint() -> None:
    app = create_app(retrieve_handler=build_empty_retrieve_response)

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/retrieve" in response.json()["paths"]
