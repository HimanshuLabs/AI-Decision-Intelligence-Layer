"""Tests for the FastAPI health endpoint."""

from __future__ import annotations

import asyncio

import httpx
import pytest
from fastapi import FastAPI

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

    assert created_app.title == "AI-Decision-Intelligence-Layer Retrieval API"
    assert created_app.version == API_VERSION


def test_health_endpoint_returns_contract_payload() -> None:
    response = get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "service": "project5-retrieval-api",
        "status": "ok",
        "version": API_VERSION,
        "environment": "local",
        "api_port": None,
    }


async def health_of(created_app: FastAPI, base_url: str) -> dict[str, object]:
    transport = httpx.ASGITransport(app=created_app)
    async with httpx.AsyncClient(transport=transport, base_url=base_url) as client:
        return (await client.get("/health")).json()


def test_health_reports_the_port_of_the_socket_that_received_the_request() -> None:
    created_app = create_app()

    ports = [
        asyncio.run(health_of(created_app, base_url))["api_port"]
        for base_url in ("http://testserver:8005", "http://testserver:8123", "http://testserver")
    ]

    assert ports == [8005, 8123, None]


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        (None, "local"),
        ("", "local"),
        ("   ", "local"),
        ("staging", "staging"),
        ("  kind-local  ", "kind-local"),
        ("x" * 41, "local"),
    ),
)
def test_health_reports_the_environment_the_process_was_started_with(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    expected: str,
) -> None:
    if value is None:
        monkeypatch.delenv("PROJECT5_ENVIRONMENT", raising=False)
    else:
        monkeypatch.setenv("PROJECT5_ENVIRONMENT", value)
    monkeypatch.setenv("PROJECT5_API_PORT", "9999")

    payload = asyncio.run(health_of(create_app(), "http://testserver:8005"))

    assert payload["environment"] == expected
    assert payload["api_port"] == 8005


def test_openapi_schema_includes_health_endpoint() -> None:
    response = get("/openapi.json")

    assert response.status_code == 200
    assert "/health" in response.json()["paths"]
