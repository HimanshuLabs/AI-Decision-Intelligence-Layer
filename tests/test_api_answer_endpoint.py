"""Tests for the grounded answer API endpoint."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import FastAPI

from project5_ai.api.answer_service import AnswerServiceError
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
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


def build_empty_answer_response(
    *,
    request: AnswerRequest,
    context: ApiRequestContext,
) -> AnswerResponse:
    """Build deterministic insufficient-evidence response for endpoint tests."""
    return AnswerResponse(
        status="empty",
        query=request.query,
        request_id=context.request_id,
        trace_id=context.trace_id,
        total_results=0,
        results=[],
        debug_trace=None,
        answer_status="insufficient_evidence",
        answer="Insufficient evidence: retrieval returned no usable context for this question.",
        evidence_count=0,
        citations=[],
        prompt_version="grounded_answer_v001",
        answer_metadata={
            "provider_called": False,
            "reason": "empty_retrieval",
            "requested_provider": request.llm_provider,
        },
    )


def test_answer_endpoint_returns_handler_response_with_mock_default() -> None:
    app = create_app(answer_handler=build_empty_answer_response)

    response = post(
        app,
        "/answer",
        json={
            "query": "show Project 1 streaming events",
            "top_k": 5,
            "mode": "hybrid",
            "min_score": 0.1,
        },
        headers={
            "X-Request-ID": "req_answer_endpoint_001",
            "X-Trace-ID": "trace_answer_endpoint_001",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "status": "empty",
        "query": "show Project 1 streaming events",
        "request_id": "req_answer_endpoint_001",
        "trace_id": "trace_answer_endpoint_001",
        "total_results": 0,
        "results": [],
        "debug_trace": None,
        "answer_status": "insufficient_evidence",
        "answer": "Insufficient evidence: retrieval returned no usable context for this question.",
        "evidence_count": 0,
        "citations": [],
        "provider_name": None,
        "model_name": None,
        "model_version": None,
        "prompt_version": "grounded_answer_v001",
        "finish_reason": None,
        "usage": {},
        "generation_latency_ms": None,
        "answer_metadata": {
            "provider_called": False,
            "reason": "empty_retrieval",
            "requested_provider": "mock",
        },
    }


def test_answer_endpoint_passes_provider_and_include_evidence_to_handler() -> None:
    seen: dict[str, Any] = {}

    def fake_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        seen["request"] = request.model_dump(mode="json")
        seen["context"] = context
        return build_empty_answer_response(request=request, context=context)

    app = create_app(answer_handler=fake_handler)

    response = post(
        app,
        "/answer",
        json={
            "query": "show Project 4 anomalies",
            "top_k": 10,
            "mode": "hybrid",
            "min_score": 0.25,
            "llm_provider": "ollama",
            "include_evidence": False,
            "filters": {
                "source_project": "project4",
                "domain_tag": "anomaly_detection",
            },
        },
        headers={
            "X-Request-ID": "req_answer_provider_001",
            "X-Trace-ID": "trace_answer_provider_001",
        },
    )

    assert response.status_code == 200
    assert seen["request"]["query"] == "show Project 4 anomalies"
    assert seen["request"]["top_k"] == 10
    assert seen["request"]["min_score"] == 0.25
    assert seen["request"]["llm_provider"] == "ollama"
    assert seen["request"]["include_evidence"] is False
    assert seen["request"]["filters"]["source_project"] == "project4"
    assert seen["request"]["filters"]["domain_tag"] == "anomaly_detection"
    assert seen["context"].request_id == "req_answer_provider_001"
    assert seen["context"].trace_id == "trace_answer_provider_001"
    assert response.json()["answer_metadata"]["requested_provider"] == "ollama"


def test_answer_endpoint_rejects_invalid_request_body_before_handler() -> None:
    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise AssertionError("handler should not be called for invalid request body")

    app = create_app(answer_handler=failing_handler)

    response = post(
        app,
        "/answer",
        json={
            "query": "show Project 1 streaming events",
            "llm_provider": "openai",
        },
    )

    assert response.status_code == 422


def test_answer_endpoint_maps_retrieval_error_to_503() -> None:
    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise DocumentSearchServiceError("missing vector index file")

    app = create_app(answer_handler=failing_handler)

    response = post(
        app,
        "/answer",
        json={
            "query": "show Project 1 streaming events",
        },
        headers={
            "X-Request-ID": "req_answer_retrieval_error",
            "X-Trace-ID": "trace_answer_retrieval_error",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "RETRIEVAL_FAILED",
            "message": "missing vector index file",
            "request_id": "req_answer_retrieval_error",
            "trace_id": "trace_answer_retrieval_error",
        }
    }


def test_answer_endpoint_maps_generation_error_to_503() -> None:
    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise AnswerServiceError("LLM provider is unavailable: ollama")

    app = create_app(answer_handler=failing_handler)

    response = post(
        app,
        "/answer",
        json={
            "query": "show Project 1 streaming events",
            "llm_provider": "ollama",
        },
        headers={
            "X-Request-ID": "req_answer_generation_error",
            "X-Trace-ID": "trace_answer_generation_error",
        },
    )

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "ANSWER_GENERATION_FAILED",
            "message": "LLM provider is unavailable: ollama",
            "request_id": "req_answer_generation_error",
            "trace_id": "trace_answer_generation_error",
        }
    }


def test_openapi_schema_includes_answer_endpoint_without_changing_retrieve() -> None:
    app = create_app(answer_handler=build_empty_answer_response)

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    paths = response.json()["paths"]
    assert "/answer" in paths
    assert "/retrieve" in paths
