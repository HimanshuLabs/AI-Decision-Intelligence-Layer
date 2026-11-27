"""Tests for AI-Decision-Intelligence-Layer API Prometheus metrics collectors."""

from __future__ import annotations

from prometheus_client import CollectorRegistry, generate_latest

from project5_ai.api.metrics import (
    create_api_metrics,
    observe_answer_response,
    observe_llm_provider_failure,
    observe_retrieval_response,
    set_index_document_count,
)


def render_metrics(registry: CollectorRegistry) -> str:
    """Render registry metrics in Prometheus text format."""
    return generate_latest(registry).decode("utf-8")


def test_create_api_metrics_uses_isolated_registry() -> None:
    registry = CollectorRegistry(auto_describe=True)

    metrics = create_api_metrics(registry=registry)

    assert metrics.registry is registry
    output = render_metrics(registry)

    assert "project5_retrieval_requests_total" in output
    assert "project5_answer_requests_total" in output
    assert "project5_retrieval_latency_seconds" in output
    assert "project5_answer_generation_latency_seconds" in output
    assert "project5_empty_retrieval_total" in output
    assert "project5_insufficient_evidence_total" in output
    assert "project5_llm_provider_selected_total" in output
    assert "project5_llm_provider_failure_total" in output
    assert "project5_index_document_count" in output


def test_observe_retrieval_response_records_count_latency_and_empty_result() -> None:
    registry = CollectorRegistry(auto_describe=True)
    metrics = create_api_metrics(registry=registry)

    observe_retrieval_response(
        metrics=metrics,
        status="empty",
        mode="hybrid",
        latency_ms=125.0,
        result_count=0,
    )

    output = render_metrics(registry)

    assert 'project5_retrieval_requests_total{mode="hybrid",status="empty"} 1.0' in output
    assert (
        'project5_empty_retrieval_total{endpoint="retrieve",mode="hybrid"} 1.0'
        in output
    )
    assert (
        'project5_retrieval_latency_seconds_count{mode="hybrid",status="empty"} 1.0'
        in output
    )
    assert (
        'project5_retrieval_latency_seconds_sum{mode="hybrid",status="empty"} 0.125'
        in output
    )


def test_observe_answer_response_records_provider_latency_and_insufficient_evidence() -> None:
    registry = CollectorRegistry(auto_describe=True)
    metrics = create_api_metrics(registry=registry)

    observe_answer_response(
        metrics=metrics,
        status="empty",
        answer_status="insufficient_evidence",
        provider="mock",
        generation_latency_ms=10.0,
    )

    output = render_metrics(registry)

    assert (
        'project5_answer_requests_total{'
        'answer_status="insufficient_evidence",provider="mock",status="empty"} 1.0'
        in output
    )
    assert 'project5_llm_provider_selected_total{provider="mock"} 1.0' in output
    assert 'project5_insufficient_evidence_total{provider="mock"} 1.0' in output
    assert (
        'project5_answer_generation_latency_seconds_count{'
        'answer_status="insufficient_evidence",provider="mock"} 1.0'
        in output
    )
    assert (
        'project5_answer_generation_latency_seconds_sum{'
        'answer_status="insufficient_evidence",provider="mock"} 0.01'
        in output
    )


def test_observe_llm_provider_failure_records_error_code() -> None:
    registry = CollectorRegistry(auto_describe=True)
    metrics = create_api_metrics(registry=registry)

    observe_llm_provider_failure(
        metrics=metrics,
        provider="ollama",
        error_code="ANSWER_GENERATION_FAILED",
    )

    output = render_metrics(registry)

    assert (
        'project5_llm_provider_failure_total{'
        'error_code="ANSWER_GENERATION_FAILED",provider="ollama"} 1.0'
        in output
    )


def test_set_index_document_count_records_gauge_value() -> None:
    registry = CollectorRegistry(auto_describe=True)
    metrics = create_api_metrics(registry=registry)

    set_index_document_count(
        metrics=metrics,
        index_name="project5_local",
        backend="local_numpy",
        document_count=2,
    )

    output = render_metrics(registry)

    assert (
        'project5_index_document_count{backend="local_numpy",'
        'index_name="project5_local"} 2.0'
        in output
    )
