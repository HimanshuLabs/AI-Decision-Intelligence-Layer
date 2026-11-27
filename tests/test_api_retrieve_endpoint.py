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
            "query": "show Real-time-personalization-pipeline streaming events",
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
        "query": "show Real-time-personalization-pipeline streaming events",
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
            "query": "show Real-time-personalization-pipeline streaming events",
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
    assert seen["request"]["query"] == "show Real-time-personalization-pipeline streaming events"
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
            "query": "show Real-time-personalization-pipeline streaming events",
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
            "query": "show Real-time-personalization-pipeline streaming events",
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
            "message": "Search could not be completed.",
            "request_id": "req_retrieve_error_001",
            "trace_id": "trace_retrieve_error_001",
        }
    }


def test_openapi_schema_includes_retrieve_endpoint() -> None:
    app = create_app(retrieve_handler=build_empty_retrieve_response)

    response = get(app, "/openapi.json")

    assert response.status_code == 200
    assert "/retrieve" in response.json()["paths"]



def build_retrieved_document():
    """Build a minimal retrieved document for endpoint metrics tests."""
    from datetime import UTC, datetime

    from project5_ai.api.schemas import ApiCitation, RetrievedDocument

    metadata = {
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "chunk_hash": "a" * 64,
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "schema_version": "source_schema_v001",
        "domain_tag": "streaming_events",
    }

    return RetrievedDocument(
        document_id="chunk_project1_events_evt_sample_001_000",
        text="Real-time-personalization-pipeline streaming event sample evidence.",
        score=0.91,
        metadata=metadata,
        citation=ApiCitation(
            document_id="chunk_project1_events_evt_sample_001_000",
            source_project="project1",
            source_system="local_file",
            source_entity="events_sample",
            source_record_id="evt_sample_001",
            chunk_hash="a" * 64,
            event_timestamp=datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        ),
    )


def build_retrieve_response(*, status: str, total_results: int, results: list):
    """Build a RetrieveResponse for endpoint metrics tests."""
    from project5_ai.api.schemas import RetrieveResponse

    return RetrieveResponse(
        status=status,
        query="show Real-time-personalization-pipeline streaming events",
        request_id="req_metrics_test",
        trace_id="trace_metrics_test",
        total_results=total_results,
        results=results,
        debug_trace=None,
    )


def stub_retrieve_handler(response):
    """Return a retrieve handler that always returns the supplied response."""

    def handler(*, request, context):
        return response

    return handler


def failing_retrieve_handler(message: str):
    """Return a retrieve handler that raises a retrieval service error."""
    from project5_ai.api.search_service import DocumentSearchServiceError

    def handler(*, request, context):
        raise DocumentSearchServiceError(message)

    return handler


def post_json(app, path: str, payload: dict):
    """Execute a JSON POST request against an ASGI app."""
    import asyncio

    import httpx

    async def _post():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.post(path, json=payload)

    return asyncio.run(_post())

def test_retrieve_endpoint_records_success_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    response_payload = build_retrieve_response(
        status="ok",
        total_results=1,
        results=[build_retrieved_document()],
    )

    app = create_app(
        retrieve_handler=stub_retrieve_handler(response_payload),
        api_metrics=api_metrics,
    )

    response = post_json(
        app,
        "/retrieve",
        {
            "query": "show Real-time-personalization-pipeline streaming events",
            "top_k": 5,
            "mode": "hybrid",
        },
    )

    assert response.status_code == 200

    metrics_output = generate_latest(registry).decode("utf-8")
    assert 'project5_retrieval_requests_total{mode="hybrid",status="ok"} 1.0' in metrics_output
    assert (
        'project5_retrieval_latency_seconds_count{mode="hybrid",status="ok"} 1.0'
        in metrics_output
    )
    assert 'project5_empty_retrieval_total{endpoint="retrieve",mode="hybrid"}' not in metrics_output


def test_retrieve_endpoint_records_empty_retrieval_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    response_payload = build_retrieve_response(
        status="empty",
        total_results=0,
        results=[],
    )

    app = create_app(
        retrieve_handler=stub_retrieve_handler(response_payload),
        api_metrics=api_metrics,
    )

    response = post_json(
        app,
        "/retrieve",
        {
            "query": "show ML-Pipeline-Anomaly-Detection anomaly records",
            "top_k": 5,
            "mode": "vector",
        },
    )

    assert response.status_code == 200

    metrics_output = generate_latest(registry).decode("utf-8")
    assert (
        'project5_retrieval_requests_total{mode="vector",status="empty"} 1.0'
        in metrics_output
    )
    assert (
        'project5_empty_retrieval_total{endpoint="retrieve",mode="vector"} 1.0'
        in metrics_output
    )


def test_retrieve_endpoint_records_error_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    app = create_app(
        retrieve_handler=failing_retrieve_handler("search backend unavailable"),
        api_metrics=api_metrics,
    )

    response = post_json(
        app,
        "/retrieve",
        {
            "query": "show Real-time-personalization-pipeline streaming events",
            "top_k": 5,
            "mode": "keyword",
        },
    )

    assert response.status_code == 503

    metrics_output = generate_latest(registry).decode("utf-8")
    assert (
        'project5_retrieval_requests_total{mode="keyword",status="error"} 1.0'
        in metrics_output
    )
    assert (
        'project5_retrieval_latency_seconds_count{mode="keyword",status="error"} 1.0'
        in metrics_output
    )
