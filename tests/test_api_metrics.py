"""Tests for the retrieval API Prometheus metrics endpoint."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.metrics import create_api_metrics
from project5_ai.api.schemas import RetrieveRequest, RetrieveResponse


async def async_get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.get(path)


async def async_post(
    app: FastAPI,
    path: str,
    *,
    json: dict[str, Any],
) -> httpx.Response:
    """Execute an ASGI POST request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.post(path, json=json)


def get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request from a synchronous test."""
    return asyncio.run(async_get(app, path))


def post(app: FastAPI, path: str, *, json: dict[str, Any]) -> httpx.Response:
    """Execute an ASGI POST request from a synchronous test."""
    return asyncio.run(async_post(app, path, json=json))


def build_empty_retrieve_response(
    *,
    request: RetrieveRequest,
    context: ApiRequestContext,
) -> RetrieveResponse:
    """Build a deterministic empty retrieve response for metrics tests."""
    return RetrieveResponse(
        status="empty",
        query=request.query,
        request_id=context.request_id,
        trace_id=context.trace_id,
        total_results=0,
        results=[],
        debug_trace=None,
    )


def test_metrics_endpoint_returns_prometheus_text_response() -> None:
    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)
    app = create_app(api_metrics=api_metrics)

    response = get(app, "/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")

    body = response.text
    assert "# HELP project5_retrieval_requests_total" in body
    assert "# TYPE project5_retrieval_requests_total counter" in body
    assert "# HELP project5_answer_requests_total" in body
    assert "# TYPE project5_answer_requests_total counter" in body
    assert "not_implemented" not in body
    assert "Metrics endpoint placeholder" not in body


def test_metrics_endpoint_exposes_recorded_retrieve_samples() -> None:
    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    app = create_app(
        retrieve_handler=build_empty_retrieve_response,
        api_metrics=api_metrics,
    )

    retrieve_response = post(
        app,
        "/retrieve",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
            "top_k": 5,
            "mode": "hybrid",
        },
    )

    assert retrieve_response.status_code == 200

    metrics_response = get(app, "/metrics")

    assert metrics_response.status_code == 200
    assert metrics_response.headers["content-type"].startswith("text/plain")

    body = metrics_response.text
    assert (
        'project5_retrieval_requests_total{mode="hybrid",status="empty"} 1.0'
        in body
    )
    assert (
        'project5_empty_retrieval_total{endpoint="retrieve",mode="hybrid"} 1.0'
        in body
    )
    assert (
        'project5_retrieval_latency_seconds_count{mode="hybrid",status="empty"} 1.0'
        in body
    )


def test_openapi_schema_includes_metrics_endpoint() -> None:
    app = create_app()

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/metrics" in response.json()["paths"]
    assert "get" in response.json()["paths"]["/metrics"]
