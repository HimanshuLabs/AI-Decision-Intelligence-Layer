"""Tests for the FastAPI-served decision intelligence console."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
from fastapi import FastAPI

from project5_ai.api.app import create_app

CONSOLE_HTML_PATH = Path("src/project5_ai/api/static/console.html")
CONSOLE_CSS_PATH = Path("src/project5_ai/api/static/console.css")
CONSOLE_JS_PATH = Path("src/project5_ai/api/static/console.js")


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


def test_console_route_returns_operator_console_html() -> None:
    app = create_app()

    response = get(app, "/console")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")

    text = response.text

    assert "<title>Project 5 — Decision Intelligence Console</title>" in text
    assert 'id="retrieval-form"' in text
    assert 'id="query"' in text
    assert 'id="mode"' in text
    assert 'id="top_k"' in text
    assert 'id="min_score"' in text
    assert 'id="run-retrieval"' in text
    assert 'id="clear-console"' in text
    assert "/console/assets/console.css" in text
    assert "/console/assets/console.js" in text
    assert "Grounded generation will be enabled" in text
    assert "local artifact paths" in text


def test_console_includes_only_supported_retrieval_modes_and_filters() -> None:
    text = CONSOLE_HTML_PATH.read_text(encoding="utf-8")

    for mode in ("vector", "keyword", "hybrid"):
        assert f'value="{mode}"' in text

    for field_name in (
        "source_project",
        "source_system",
        "source_entity",
        "domain_tag",
        "schema_version",
        "security_classification",
        "event_timestamp_start",
        "event_timestamp_end",
    ):
        assert f'name="{field_name}"' in text

    assert 'min="1"' in text
    assert 'max="50"' in text
    assert "vectors.npy" not in text
    assert "index_path" not in text


def test_console_static_assets_are_served_by_fastapi() -> None:
    app = create_app()

    css_response = get(app, "/console/assets/console.css")
    javascript_response = get(app, "/console/assets/console.js")

    assert css_response.status_code == 200
    assert javascript_response.status_code == 200
    assert "console-grid" in css_response.text
    assert 'const RETRIEVE_ENDPOINT = "/retrieve";' in javascript_response.text


def test_console_javascript_uses_retrieve_only_and_safe_text_rendering() -> None:
    text = CONSOLE_JS_PATH.read_text(encoding="utf-8")

    assert 'const RETRIEVE_ENDPOINT = "/retrieve";' in text
    assert "fetch(RETRIEVE_ENDPOINT" in text
    assert '"/answer"' not in text
    assert "innerHTML" not in text
    assert "textContent" in text
    assert "rerank_explanation" in text
    assert "source_record_id" in text
    assert "chunk_hash" in text


def test_console_static_assets_are_packaged_for_docker_runtime() -> None:
    pyproject = Path("pyproject.toml").read_text(encoding="utf-8")
    dockerfile = Path("Dockerfile").read_text(encoding="utf-8")

    assert '"project5_ai.api" = ["static/*.html", "static/*.css", "static/*.js"]' in pyproject
    assert "COPY src ./src" in dockerfile
    assert CONSOLE_CSS_PATH.exists()
    assert CONSOLE_JS_PATH.exists()
