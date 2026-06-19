"""Tests for the retrieval API metrics placeholder endpoint."""

from __future__ import annotations

import asyncio

import httpx
from fastapi import FastAPI

from project5_ai.api.app import create_app
from project5_ai.api.schemas import MetricsPlaceholderResponse


async def async_get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.get(path)


def get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request from a synchronous test."""
    return asyncio.run(async_get(app, path))


def test_metrics_endpoint_returns_explicit_placeholder_response() -> None:
    app = create_app()

    response = get(app, "/metrics")

    assert response.status_code == 200
    assert response.json() == MetricsPlaceholderResponse().model_dump(mode="json")


def test_metrics_endpoint_returns_json_not_prometheus_text() -> None:
    app = create_app()

    response = get(app, "/metrics")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert "# HELP" not in response.text
    assert "# TYPE" not in response.text
    assert "project5_" not in response.text


def test_openapi_schema_includes_metrics_endpoint() -> None:
    app = create_app()

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/metrics" in response.json()["paths"]
