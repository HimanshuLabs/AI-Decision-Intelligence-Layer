"""Tests for an error no code expected: the request ends in a 500 and is not lost.

Before, such a request left no failure log line, no count and no audit record.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from project5_ai.api.app import create_app
from project5_ai.api.metrics import create_api_metrics

SECRET_TEXT = "a message nobody chose"
HEADERS = {"X-Request-ID": "req_500", "X-Trace-ID": "trace_500"}


def broken_handler(*, request: Any, context: Any) -> Any:
    raise KeyError(SECRET_TEXT)


def post(app: FastAPI, path: str) -> httpx.Response:
    """Send one question. The error of the handler becomes the 500 a client gets."""

    async def request() -> httpx.Response:
        transport = httpx.ASGITransport(app=app, raise_app_exceptions=False)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post(path, json={"query": "Which model is live?"}, headers=HEADERS)

    return asyncio.run(request())


@pytest.fixture
def registry() -> CollectorRegistry:
    return CollectorRegistry()


@pytest.fixture
def app(registry: CollectorRegistry) -> FastAPI:
    return create_app(
        document_search_handler=broken_handler,
        retrieve_handler=broken_handler,
        answer_handler=broken_handler,
        api_metrics=create_api_metrics(registry=registry),
    )


@pytest.mark.parametrize(
    ("path", "event"),
    [
        ("/answer", "answer_failed"),
        ("/retrieve", "search_failed"),
        ("/documents/search", "search_failed"),
    ],
)
def test_an_unexpected_error_leaves_one_failure_line(
    app: FastAPI, caplog: pytest.LogCaptureFixture, path: str, event: str
) -> None:
    with caplog.at_level(logging.INFO, logger="project5_ai"):
        response = post(app, path)

    lines = [entry for entry in caplog.records if entry.name == "project5_ai.api.failures"]
    assert response.status_code == 500
    assert SECRET_TEXT not in response.text
    assert len(lines) == 1
    assert lines[0].levelno == logging.ERROR
    assert lines[0].event == event  # type: ignore[attr-defined]
    assert lines[0].reason == "unexpected_error"  # type: ignore[attr-defined]
    assert lines[0].request_id == "req_500"  # type: ignore[attr-defined]
    detail = lines[0].detail  # type: ignore[attr-defined]
    assert detail.startswith("KeyError at test_unexpected_errors.py:")
    assert detail.endswith(" in broken_handler")
    assert SECRET_TEXT not in lines[0].getMessage()


def test_an_unexpected_answer_error_is_counted_and_audited_once(
    app: FastAPI, registry: CollectorRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="project5_ai"):
        post(app, "/answer")

    audit = [entry for entry in caplog.records if entry.name == "project5_ai.api.answer_audit"]
    assert len(audit) == 1
    assert audit[0].event == "answer.failed"  # type: ignore[attr-defined]
    assert audit[0].error_code == "UNEXPECTED_ERROR"  # type: ignore[attr-defined]
    assert audit[0].error_reason == "unexpected_error"  # type: ignore[attr-defined]
    assert SECRET_TEXT not in str(vars(audit[0]))
    assert registry.get_sample_value(
        "project5_answer_failures_total", {"reason": "other"}
    ) == 1.0
    assert registry.get_sample_value(
        "project5_answer_requests_total",
        {"status": "error", "answer_status": "unexpected_error", "provider": "mock"},
    ) == 1.0


def test_an_unexpected_search_error_is_counted(
    app: FastAPI, registry: CollectorRegistry
) -> None:
    for path in ("/retrieve", "/documents/search"):
        post(app, path)

    for name in ("project5_retrieval_requests_total", "project5_document_search_requests_total"):
        errors = [
            sample.value
            for metric in registry.collect()
            for sample in metric.samples
            if sample.name == name and sample.labels.get("status") == "error"
        ]
        assert sum(errors) == 1.0
