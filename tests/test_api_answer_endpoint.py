"""Tests for the grounded answer API endpoint."""

from __future__ import annotations

import asyncio
import logging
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
            "query": "show Real-time-personalization-pipeline streaming events",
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
        "query": "show Real-time-personalization-pipeline streaming events",
        "request_id": "req_answer_endpoint_001",
        "trace_id": "trace_answer_endpoint_001",
        "total_results": 0,
        "results": [],
        "debug_trace": None,
        "answer_status": "insufficient_evidence",
        "answer": "Insufficient evidence: retrieval returned no usable context for this question.",
        "evidence_count": 0,
        "citations": [],
        "available_citations": [],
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



def test_answer_endpoint_emits_success_audit_log(caplog: Any) -> None:
    app = create_app(answer_handler=build_empty_answer_response)

    with caplog.at_level(logging.INFO, logger="project5_ai.api.answer_audit"):
        response = post(
            app,
            "/answer",
            json={
                "query": "show Real-time-personalization-pipeline streaming events",
                "top_k": 5,
                "mode": "hybrid",
                "min_score": 0.1,
            },
            headers={
                "X-Request-ID": "req_answer_audit_success",
                "X-Trace-ID": "trace_answer_audit_success",
            },
        )

    assert response.status_code == 200

    audit_records = [
        record
        for record in caplog.records
        if record.name == "project5_ai.api.answer_audit"
        and getattr(record, "event", None) == "answer.completed"
    ]

    assert len(audit_records) == 1

    audit_record = audit_records[0]
    assert audit_record.levelname == "INFO"
    assert audit_record.message == "answer completed"
    assert audit_record.request_id == "req_answer_audit_success"
    assert audit_record.trace_id == "trace_answer_audit_success"
    assert audit_record.query == "show Real-time-personalization-pipeline streaming events"
    assert audit_record.answer_status == "insufficient_evidence"
    assert audit_record.evidence_count == 0
    assert audit_record.provider_called is False
    assert not hasattr(audit_record, "answer")
    assert not hasattr(audit_record, "results")
    assert not hasattr(audit_record, "prompt")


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
            "query": "show ML-Pipeline-Anomaly-Detection anomalies",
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
    assert seen["request"]["query"] == "show ML-Pipeline-Anomaly-Detection anomalies"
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
            "query": "show Real-time-personalization-pipeline streaming events",
            "llm_provider": "openai",
        },
    )

    assert response.status_code == 422



def test_answer_endpoint_emits_retrieval_failure_audit_log(caplog: Any) -> None:
    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise DocumentSearchServiceError("missing vector index file")

    app = create_app(answer_handler=failing_handler)

    with caplog.at_level(logging.WARNING, logger="project5_ai.api.answer_audit"):
        response = post(
            app,
            "/answer",
            json={
                "query": "show Real-time-personalization-pipeline streaming events",
            },
            headers={
                "X-Request-ID": "req_answer_audit_retrieval_error",
                "X-Trace-ID": "trace_answer_audit_retrieval_error",
            },
        )

    assert response.status_code == 503

    audit_records = [
        record
        for record in caplog.records
        if record.name == "project5_ai.api.answer_audit"
        and getattr(record, "event", None) == "answer.failed"
    ]

    assert len(audit_records) == 1

    audit_record = audit_records[0]
    assert audit_record.levelname == "WARNING"
    assert audit_record.message == "answer retrieval failed"
    assert audit_record.request_id == "req_answer_audit_retrieval_error"
    assert audit_record.trace_id == "trace_answer_audit_retrieval_error"
    assert audit_record.error_code == "RETRIEVAL_FAILED"
    assert audit_record.error_reason == "search_failed"
    assert audit_record.error_message == "Search could not be completed."
    assert audit_record.requested_provider == "mock"
    assert not hasattr(audit_record, "answer")
    assert not hasattr(audit_record, "results")
    assert not hasattr(audit_record, "prompt")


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
            "query": "show Real-time-personalization-pipeline streaming events",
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
            "message": "Search could not be completed.",
            "request_id": "req_answer_retrieval_error",
            "trace_id": "trace_answer_retrieval_error",
        }
    }



def test_answer_endpoint_emits_generation_failure_audit_log(caplog: Any) -> None:
    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise AnswerServiceError("LLM provider is unavailable: ollama")

    app = create_app(answer_handler=failing_handler)

    with caplog.at_level(logging.WARNING, logger="project5_ai.api.answer_audit"):
        response = post(
            app,
            "/answer",
            json={
                "query": "show Real-time-personalization-pipeline streaming events",
                "llm_provider": "ollama",
                "include_evidence": False,
            },
            headers={
                "X-Request-ID": "req_answer_audit_generation_error",
                "X-Trace-ID": "trace_answer_audit_generation_error",
            },
        )

    assert response.status_code == 503

    audit_records = [
        record
        for record in caplog.records
        if record.name == "project5_ai.api.answer_audit"
        and getattr(record, "event", None) == "answer.failed"
    ]

    assert len(audit_records) == 1

    audit_record = audit_records[0]
    assert audit_record.levelname == "WARNING"
    assert audit_record.message == "answer generation failed"
    assert audit_record.request_id == "req_answer_audit_generation_error"
    assert audit_record.trace_id == "trace_answer_audit_generation_error"
    assert audit_record.error_code == "ANSWER_GENERATION_FAILED"
    assert audit_record.error_reason == "generation_failed"
    assert audit_record.error_message == "The answer provider could not complete the request."
    assert audit_record.requested_provider == "ollama"
    assert audit_record.include_evidence is False
    assert not hasattr(audit_record, "answer")
    assert not hasattr(audit_record, "results")
    assert not hasattr(audit_record, "prompt")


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
            "query": "show Real-time-personalization-pipeline streaming events",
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
            "message": "The answer provider could not complete the request.",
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


def test_answer_endpoint_records_insufficient_evidence_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    app = create_app(
        answer_handler=build_empty_answer_response,
        api_metrics=api_metrics,
    )

    response = post(
        app,
        "/answer",
        json={
            "query": "show ML-Pipeline-Anomaly-Detection anomaly records",
            "top_k": 5,
            "mode": "hybrid",
            "llm_provider": "mock",
        },
    )

    assert response.status_code == 200

    metrics_output = generate_latest(registry).decode("utf-8")
    assert (
        'project5_answer_requests_total{'
        'answer_status="insufficient_evidence",provider="mock",status="empty"} 1.0'
        in metrics_output
    )
    assert 'project5_llm_provider_selected_total{provider="mock"} 1.0' in metrics_output
    assert 'project5_insufficient_evidence_total{provider="mock"} 1.0' in metrics_output


def test_answer_endpoint_records_success_generation_latency_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    def successful_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        return AnswerResponse(
            status="ok",
            query=request.query,
            request_id=context.request_id,
            trace_id=context.trace_id,
            total_results=1,
            results=[],
            debug_trace=None,
            answer_status="ok",
            answer="According to [1], Real-time-personalization-pipeline has retrieved evidence.",
            evidence_count=1,
            citations=["[1]"],
            provider_name="mock",
            model_name="mock-grounded-model",
            model_version="test-v001",
            prompt_version="grounded_answer_v001",
            finish_reason="stop",
            usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            generation_latency_ms=25.0,
            answer_metadata={"provider_called": True},
        )

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    app = create_app(
        answer_handler=successful_handler,
        api_metrics=api_metrics,
    )

    response = post(
        app,
        "/answer",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
            "top_k": 5,
            "mode": "hybrid",
            "llm_provider": "mock",
        },
    )

    assert response.status_code == 200

    metrics_output = generate_latest(registry).decode("utf-8")
    assert (
        'project5_answer_requests_total{'
        'answer_status="ok",provider="mock",status="ok"} 1.0'
        in metrics_output
    )
    assert (
        'project5_answer_generation_latency_seconds_count{'
        'answer_status="ok",provider="mock"} 1.0'
        in metrics_output
    )
    assert (
        'project5_answer_generation_latency_seconds_sum{'
        'answer_status="ok",provider="mock"} 0.025'
        in metrics_output
    )
    assert 'project5_llm_provider_selected_total{provider="mock"} 1.0' in metrics_output


def test_answer_endpoint_records_retrieval_failure_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise DocumentSearchServiceError("missing vector index file")

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    app = create_app(
        answer_handler=failing_handler,
        api_metrics=api_metrics,
    )

    response = post(
        app,
        "/answer",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
            "llm_provider": "mock",
        },
    )

    assert response.status_code == 503

    metrics_output = generate_latest(registry).decode("utf-8")
    assert (
        'project5_answer_requests_total{'
        'answer_status="retrieval_failed",provider="mock",status="error"} 1.0'
        in metrics_output
    )
    assert 'project5_llm_provider_selected_total{provider="mock"} 1.0' in metrics_output
    assert "project5_llm_provider_failure_total" in metrics_output
    assert 'project5_llm_provider_failure_total{provider="mock"' not in metrics_output


def test_answer_endpoint_records_generation_failure_metrics() -> None:
    from prometheus_client import CollectorRegistry, generate_latest

    from project5_ai.api.metrics import create_api_metrics

    def failing_handler(
        request: AnswerRequest,
        context: ApiRequestContext,
    ) -> AnswerResponse:
        raise AnswerServiceError("LLM provider is unavailable: ollama")

    registry = CollectorRegistry(auto_describe=True)
    api_metrics = create_api_metrics(registry=registry)

    app = create_app(
        answer_handler=failing_handler,
        api_metrics=api_metrics,
    )

    response = post(
        app,
        "/answer",
        json={
            "query": "show Real-time-personalization-pipeline streaming events",
            "llm_provider": "ollama",
        },
    )

    assert response.status_code == 503

    metrics_output = generate_latest(registry).decode("utf-8")
    assert (
        'project5_answer_requests_total{'
        'answer_status="generation_failed",provider="ollama",status="error"} 1.0'
        in metrics_output
    )
    assert 'project5_llm_provider_selected_total{provider="ollama"} 1.0' in metrics_output
    assert (
        'project5_llm_provider_failure_total{'
        'error_code="ANSWER_GENERATION_FAILED",provider="ollama"} 1.0'
        in metrics_output
    )
