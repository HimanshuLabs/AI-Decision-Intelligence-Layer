"""Prometheus metrics collector definitions for the Project 5 API.

This module defines metrics only. API route instrumentation and Prometheus
text exposition are separate checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

DEFAULT_LATENCY_BUCKETS_SECONDS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
)


@dataclass(frozen=True, slots=True)
class ApiMetrics:
    """Container for Project 5 API Prometheus metrics."""

    registry: CollectorRegistry
    retrieval_requests_total: Counter
    answer_requests_total: Counter
    retrieval_latency_seconds: Histogram
    answer_generation_latency_seconds: Histogram
    empty_retrieval_total: Counter
    insufficient_evidence_total: Counter
    llm_provider_selected_total: Counter
    llm_provider_failure_total: Counter
    index_document_count: Gauge


def create_api_metrics(
    *,
    registry: CollectorRegistry | None = None,
) -> ApiMetrics:
    """Create API metric collectors attached to the supplied registry."""
    active_registry = registry or CollectorRegistry(auto_describe=True)

    retrieval_requests_total = Counter(
        "project5_retrieval_requests_total",
        "Total retrieval endpoint requests.",
        ("status", "mode"),
        registry=active_registry,
    )

    answer_requests_total = Counter(
        "project5_answer_requests_total",
        "Total answer endpoint requests.",
        ("status", "answer_status", "provider"),
        registry=active_registry,
    )

    retrieval_latency_seconds = Histogram(
        "project5_retrieval_latency_seconds",
        "Retrieval endpoint latency in seconds.",
        ("status", "mode"),
        buckets=DEFAULT_LATENCY_BUCKETS_SECONDS,
        registry=active_registry,
    )

    answer_generation_latency_seconds = Histogram(
        "project5_answer_generation_latency_seconds",
        "Answer generation latency in seconds.",
        ("provider", "answer_status"),
        buckets=DEFAULT_LATENCY_BUCKETS_SECONDS,
        registry=active_registry,
    )

    empty_retrieval_total = Counter(
        "project5_empty_retrieval_total",
        "Total retrieval responses with no usable evidence.",
        ("endpoint", "mode"),
        registry=active_registry,
    )

    insufficient_evidence_total = Counter(
        "project5_insufficient_evidence_total",
        "Total answer responses that returned insufficient evidence.",
        ("provider",),
        registry=active_registry,
    )

    llm_provider_selected_total = Counter(
        "project5_llm_provider_selected_total",
        "Total answer requests by selected LLM provider.",
        ("provider",),
        registry=active_registry,
    )

    llm_provider_failure_total = Counter(
        "project5_llm_provider_failure_total",
        "Total LLM provider failures.",
        ("provider", "error_code"),
        registry=active_registry,
    )

    index_document_count = Gauge(
        "project5_index_document_count",
        "Current local vector index document count.",
        ("index_name", "backend"),
        registry=active_registry,
    )

    return ApiMetrics(
        registry=active_registry,
        retrieval_requests_total=retrieval_requests_total,
        answer_requests_total=answer_requests_total,
        retrieval_latency_seconds=retrieval_latency_seconds,
        answer_generation_latency_seconds=answer_generation_latency_seconds,
        empty_retrieval_total=empty_retrieval_total,
        insufficient_evidence_total=insufficient_evidence_total,
        llm_provider_selected_total=llm_provider_selected_total,
        llm_provider_failure_total=llm_provider_failure_total,
        index_document_count=index_document_count,
    )


def observe_retrieval_response(
    *,
    metrics: ApiMetrics,
    status: str,
    mode: str,
    latency_ms: float | None,
    result_count: int,
) -> None:
    """Record retrieval response metrics."""
    metrics.retrieval_requests_total.labels(status=status, mode=mode).inc()

    if latency_ms is not None:
        metrics.retrieval_latency_seconds.labels(status=status, mode=mode).observe(
            latency_ms / 1000
        )

    if result_count == 0:
        metrics.empty_retrieval_total.labels(endpoint="retrieve", mode=mode).inc()


def observe_answer_response(
    *,
    metrics: ApiMetrics,
    status: str,
    answer_status: str,
    provider: str,
    generation_latency_ms: float | None,
) -> None:
    """Record answer response metrics."""
    metrics.answer_requests_total.labels(
        status=status,
        answer_status=answer_status,
        provider=provider,
    ).inc()
    metrics.llm_provider_selected_total.labels(provider=provider).inc()

    if generation_latency_ms is not None:
        metrics.answer_generation_latency_seconds.labels(
            provider=provider,
            answer_status=answer_status,
        ).observe(generation_latency_ms / 1000)

    if answer_status == "insufficient_evidence":
        metrics.insufficient_evidence_total.labels(provider=provider).inc()


def observe_llm_provider_failure(
    *,
    metrics: ApiMetrics,
    provider: str,
    error_code: str,
) -> None:
    """Record an LLM provider failure."""
    metrics.llm_provider_failure_total.labels(
        provider=provider,
        error_code=error_code,
    ).inc()


def set_index_document_count(
    *,
    metrics: ApiMetrics,
    index_name: str,
    backend: str,
    document_count: int,
) -> None:
    """Set the local vector index document count gauge."""
    metrics.index_document_count.labels(
        index_name=index_name,
        backend=backend,
    ).set(document_count)
