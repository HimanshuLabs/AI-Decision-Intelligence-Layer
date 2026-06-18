"""Tests for the documents search API endpoint contract."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
from fastapi import FastAPI

from project5_ai.api.app import create_app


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


def test_documents_search_returns_empty_contract_response() -> None:
    app = create_app()

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show Project 1 streaming events",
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
        "query": "show Project 1 streaming events",
        "request_id": "req_contract_001",
        "trace_id": "trace_contract_001",
        "total_results": 0,
        "results": [],
        "debug_trace": None,
    }


def test_documents_search_generates_missing_request_ids() -> None:
    app = create_app()

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show Project 1 streaming events",
        },
    )

    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "empty"
    assert payload["request_id"].startswith("req_")
    assert payload["trace_id"].startswith("trace_")
    assert payload["total_results"] == 0


def test_documents_search_returns_debug_trace_when_requested() -> None:
    app = create_app()

    response = post(
        app,
        "/documents/search",
        json={
            "query": "show Project 4 anomalies",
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
    assert payload["debug_trace"] == {
        "request_id": "req_debug_001",
        "trace_id": "trace_debug_001",
        "route": "vector_search",
        "search_mode": "hybrid",
        "reranked": True,
        "latency_ms": None,
        "details": {
            "implementation": "contract_only",
            "filters": {
                "source_project": "project4",
                "domain_tag": "anomaly_detection",
            },
            "top_k": 10,
        },
    }


def test_documents_search_rejects_invalid_request_body() -> None:
    app = create_app()

    response = post(
        app,
        "/documents/search",
        json={
            "query": "   ",
        },
    )

    assert response.status_code == 422


def test_openapi_schema_includes_documents_search_endpoint() -> None:
    app = create_app()

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/documents/search" in response.json()["paths"]
