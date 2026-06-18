"""Tests for the FastAPI health endpoint."""

from __future__ import annotations

import asyncio

import httpx

from project5_ai.api.app import API_VERSION, app, create_app


async def async_get(path: str) -> httpx.Response:
    """Execute an ASGI request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.get(path)


def get(path: str) -> httpx.Response:
    """Execute an ASGI request from a synchronous test."""
    return asyncio.run(async_get(path))


def test_create_app_exposes_fastapi_metadata() -> None:
    created_app = create_app()

    assert created_app.title == "Project 5 Retrieval API"
    assert created_app.version == API_VERSION


def test_health_endpoint_returns_contract_payload() -> None:
    response = get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "project5-retrieval-api",
        "status": "ok",
        "version": API_VERSION,
        "environment": "local",
        "api_port": 8005,
    }


def test_openapi_schema_includes_health_endpoint() -> None:
    response = get("/openapi.json")

    assert response.status_code == 200
    assert "/health" in response.json()["paths"]
