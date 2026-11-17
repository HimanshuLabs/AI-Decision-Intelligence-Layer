"""Prometheus metrics of the Project 5 API.

This module defines the collectors and the functions that raise them. The
routes in project5_ai.api.app decide when each function is called.

Every label value comes from a fixed set in the code: a search mode, a provider
name, a status, or one of the tuples below. No label carries a query, an ID,
error text, or anything else a client or a source can choose.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from project5_ai.indexing.index_snapshot import (
    DOCUMENTS_FILENAME,
    MANIFEST_FILENAME,
    STAGED_SUFFIX,
    VECTORS_FILENAME,
)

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
# A search is stopped after 15 seconds, so the retrieval histogram needs one
# bucket above that. A provider call is stopped after 120 seconds. A whole
# /answer request is a search, an availability check and a provider call.
RETRIEVAL_LATENCY_BUCKETS_SECONDS = (*DEFAULT_LATENCY_BUCKETS_SECONDS, 20.0)
GENERATION_LATENCY_BUCKETS_SECONDS = (*DEFAULT_LATENCY_BUCKETS_SECONDS, 20.0, 30.0, 60.0, 120.0)
ANSWER_REQUEST_DURATION_BUCKETS_SECONDS = (*GENERATION_LATENCY_BUCKETS_SECONDS, 300.0)

ERROR_STATUS = "error"
EMPTY_RETRIEVAL_ENDPOINTS = ("retrieve", "answer")
PROVIDER_CALL_COMPLETED = "completed"
PROVIDER_CALL_FAILED = "failed"
PROVIDER_CALL_OUTCOMES = (PROVIDER_CALL_COMPLETED, PROVIDER_CALL_FAILED)

# Why an answer was "insufficient evidence". The first, second, fourth and
# fifth are the reason of the answer metadata and of the audit record. The
# third is told apart here: the answer says "empty_retrieval" although the
# relevance gate kept results and min_score then removed all of them. The
# answer service is meant to give that case its own reason. When it does, the
# reason passes through the fixed set below as it is, and the derivation in
# answer_refusal_reason is to be removed.
REFUSAL_EMPTY_RETRIEVAL = "empty_retrieval"
REFUSAL_BELOW_RELEVANCE_FLOOR = "below_relevance_floor"
REFUSAL_BELOW_MIN_SCORE = "below_min_score"
REFUSAL_EVIDENCE_TOO_LARGE = "evidence_exceeds_prompt_limit"
REFUSAL_PROVIDER_DECLINED = "provider_declined"
REFUSAL_OTHER = "other"
ANSWER_REFUSAL_REASONS = (
    REFUSAL_EMPTY_RETRIEVAL,
    REFUSAL_BELOW_RELEVANCE_FLOOR,
    REFUSAL_BELOW_MIN_SCORE,
    REFUSAL_EVIDENCE_TOO_LARGE,
    REFUSAL_PROVIDER_DECLINED,
    REFUSAL_OTHER,
)

# Reasons of a failed answer that mean the provider itself failed. A rejected
# prompt and an unknown provider name are not among them: no provider ran.
PROVIDER_UNAVAILABLE_REASON = "provider_unavailable"
PROVIDER_GENERATION_FAILED_REASON = "generation_failed"
PROVIDER_FAILURE_REASONS = frozenset(
    {PROVIDER_UNAVAILABLE_REASON, PROVIDER_GENERATION_FAILED_REASON}
)

# Why an /answer request ended in a 503. The first five are the reasons of a
# failed search, the next four the reasons of a failed answer. They are the
# reason of the failure log line and the error_reason of the audit record.
FAILURE_OTHER = "other"
ANSWER_FAILURE_REASONS = (
    "timeout",
    "index_unavailable",
    "index_inconsistent",
    "search_failed",
    "malformed_output",
    "prompt_rejected",
    PROVIDER_UNAVAILABLE_REASON,
    PROVIDER_GENERATION_FAILED_REASON,
    "unsupported_provider",
    FAILURE_OTHER,
)

# The endpoint label of a refused request, by the path of the route that
# refused it. A path that is not one of these routes is "other"; the path
# itself is never a label value.
INVALID_REQUEST_OTHER_ENDPOINT = "other"
INVALID_REQUEST_ENDPOINTS_BY_PATH = {
    "/documents/search": "documents_search",
    "/retrieve": "retrieve",
    "/answer": "answer",
}
INVALID_REQUEST_ENDPOINTS = (
    *INVALID_REQUEST_ENDPOINTS_BY_PATH.values(),
    INVALID_REQUEST_OTHER_ENDPOINT,
)

INDEX_STATUSES = ("ok", "empty", "error")
INDEX_SIGNATURE_FILENAMES = tuple(
    name + suffix
    for suffix in ("", STAGED_SUFFIX)
    for name in (MANIFEST_FILENAME, DOCUMENTS_FILENAME, VECTORS_FILENAME)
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
    document_search_requests_total: Counter
    answer_request_duration_seconds: Histogram
    llm_provider_calls_total: Counter
    answer_withheld_total: Counter
    answer_refusals_total: Counter
    index_status: Gauge
    answer_failures_total: Counter
    request_invalid_total: Counter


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
        buckets=RETRIEVAL_LATENCY_BUCKETS_SECONDS,
        registry=active_registry,
    )

    answer_generation_latency_seconds = Histogram(
        "project5_answer_generation_latency_seconds",
        "Answer generation latency in seconds, as the provider reported it.",
        ("provider", "answer_status"),
        buckets=GENERATION_LATENCY_BUCKETS_SECONDS,
        registry=active_registry,
    )

    empty_retrieval_total = Counter(
        "project5_empty_retrieval_total",
        "Total completed searches that left no usable evidence, by endpoint.",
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
        "Total answer requests by the LLM provider they selected, called or not.",
        ("provider",),
        registry=active_registry,
    )

    llm_provider_failure_total = Counter(
        "project5_llm_provider_failure_total",
        "Total LLM provider failures: the provider was unavailable or its call failed.",
        ("provider", "error_code"),
        registry=active_registry,
    )

    index_document_count = Gauge(
        "project5_index_document_count",
        "Documents in the local vector index, as GET /index/status reports them.",
        ("index_name", "backend"),
        registry=active_registry,
    )

    document_search_requests_total = Counter(
        "project5_document_search_requests_total",
        "Total document search endpoint requests.",
        ("status", "mode"),
        registry=active_registry,
    )

    answer_request_duration_seconds = Histogram(
        "project5_answer_request_duration_seconds",
        "Time the answer endpoint spent on a request, search and generation together.",
        ("provider", "answer_status"),
        buckets=ANSWER_REQUEST_DURATION_BUCKETS_SECONDS,
        registry=active_registry,
    )

    llm_provider_calls_total = Counter(
        "project5_llm_provider_calls_total",
        "Total generation calls made to an LLM provider, by how the call ended.",
        ("provider", "outcome"),
        registry=active_registry,
    )

    answer_withheld_total = Counter(
        "project5_answer_withheld_total",
        "Total generated answers withheld because they failed grounding validation.",
        ("provider",),
        registry=active_registry,
    )

    answer_refusals_total = Counter(
        "project5_answer_refusals_total",
        "Total answer responses that returned insufficient evidence, by reason.",
        ("reason",),
        registry=active_registry,
    )

    index_status = Gauge(
        "project5_index_status",
        "1 for the current status of the local vector index, 0 for the others.",
        ("index_name", "backend", "status"),
        registry=active_registry,
    )

    answer_failures_total = Counter(
        "project5_answer_failures_total",
        "Total answer endpoint requests that ended in a 503, by reason.",
        ("reason",),
        registry=active_registry,
    )

    request_invalid_total = Counter(
        "project5_request_invalid_total",
        "Total requests refused with a 422, by endpoint.",
        ("endpoint",),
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
        document_search_requests_total=document_search_requests_total,
        answer_request_duration_seconds=answer_request_duration_seconds,
        llm_provider_calls_total=llm_provider_calls_total,
        answer_withheld_total=answer_withheld_total,
        answer_refusals_total=answer_refusals_total,
        index_status=index_status,
        answer_failures_total=answer_failures_total,
        request_invalid_total=request_invalid_total,
    )


def observe_retrieval_response(
    *,
    metrics: ApiMetrics,
    status: str,
    mode: str,
    latency_ms: float | None,
    result_count: int,
) -> None:
    """Record retrieval response metrics.

    A failed search is not an empty retrieval: it found out nothing about the
    index, so it raises the request counter with status "error" only.
    """
    metrics.retrieval_requests_total.labels(status=status, mode=mode).inc()

    if latency_ms is not None:
        metrics.retrieval_latency_seconds.labels(status=status, mode=mode).observe(
            latency_ms / 1000
        )

    if result_count == 0 and status != ERROR_STATUS:
        metrics.empty_retrieval_total.labels(endpoint="retrieve", mode=mode).inc()


def observe_document_search_response(
    *,
    metrics: ApiMetrics,
    status: str,
    mode: str,
) -> None:
    """Record one document search request."""
    metrics.document_search_requests_total.labels(status=status, mode=mode).inc()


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


def observe_answer_request_duration(
    *,
    metrics: ApiMetrics,
    provider: str,
    answer_status: str,
    duration_seconds: float,
) -> None:
    """Record how long the answer endpoint spent on one request."""
    metrics.answer_request_duration_seconds.labels(
        provider=provider,
        answer_status=answer_status,
    ).observe(max(duration_seconds, 0.0))


def observe_answer_empty_retrieval(*, metrics: ApiMetrics, mode: str) -> None:
    """Record an answer request whose search left nothing to offer the prompt."""
    metrics.empty_retrieval_total.labels(endpoint="answer", mode=mode).inc()


def observe_llm_provider_call(*, metrics: ApiMetrics, provider: str, outcome: str) -> None:
    """Record one generation call to a provider. An unknown outcome is refused."""
    if outcome not in PROVIDER_CALL_OUTCOMES:
        raise ValueError(f"unknown provider call outcome: {outcome}")
    metrics.llm_provider_calls_total.labels(provider=provider, outcome=outcome).inc()


def observe_answer_withheld(*, metrics: ApiMetrics, provider: str) -> None:
    """Record a generated answer that grounding validation withheld."""
    metrics.answer_withheld_total.labels(provider=provider).inc()


def observe_answer_refusal(*, metrics: ApiMetrics, reason: str) -> None:
    """Record an insufficient-evidence answer under one of the fixed reasons."""
    label = reason if reason in ANSWER_REFUSAL_REASONS else REFUSAL_OTHER
    metrics.answer_refusals_total.labels(reason=label).inc()


def _is_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def answer_refusal_reason(answer_metadata: Mapping[str, Any]) -> str:
    """Return the fixed reason label of an insufficient-evidence answer.

    The label is the reason of the answer metadata when that is one of the
    fixed reasons, with one exception: "empty_retrieval" becomes
    "below_min_score" when the relevance gate kept at least one result, because
    then the search was not empty and min_score removed what the gate kept.
    Anything else is "other".
    """
    reason = answer_metadata.get("reason")
    if reason == REFUSAL_EMPTY_RETRIEVAL:
        gate = answer_metadata.get("relevance_gate")
        if isinstance(gate, Mapping) and _is_count(gate.get("usable")) and gate["usable"] > 0:
            return REFUSAL_BELOW_MIN_SCORE
        return REFUSAL_EMPTY_RETRIEVAL
    if isinstance(reason, str) and reason in ANSWER_REFUSAL_REASONS:
        return reason
    return REFUSAL_OTHER


def offered_result_count(answer_metadata: Mapping[str, Any], *, fallback: int) -> int:
    """Return how many results the prompt builder was offered.

    This is retrieval_total_results of the answer metadata and of the audit
    record. The fallback is used when a response does not carry it.
    """
    value = answer_metadata.get("retrieval_total_results")
    return value if _is_count(value) else fallback


def provider_was_called(answer_metadata: Mapping[str, Any], *, provider_name: str | None) -> bool:
    """Return whether a completed answer response came from a provider call.

    provider_called of the answer metadata decides when it is set. A supported
    answer does not set it; it names its provider instead.
    """
    flag = answer_metadata.get("provider_called")
    if isinstance(flag, bool):
        return flag
    return provider_name is not None


def observe_answer_failure(*, metrics: ApiMetrics, reason: str) -> None:
    """Record an answer request that ended in a 503 under one of the fixed reasons."""
    label = reason if reason in ANSWER_FAILURE_REASONS else FAILURE_OTHER
    metrics.answer_failures_total.labels(reason=label).inc()


def invalid_request_endpoint(path: str) -> str:
    """Return the fixed endpoint label for the path of a refused request."""
    return INVALID_REQUEST_ENDPOINTS_BY_PATH.get(path, INVALID_REQUEST_OTHER_ENDPOINT)


def observe_invalid_request(*, metrics: ApiMetrics, path: str) -> None:
    """Record a request refused with a 422. The path is mapped, never used as it is."""
    metrics.request_invalid_total.labels(endpoint=invalid_request_endpoint(path)).inc()


def is_provider_failure(reason: str) -> bool:
    """Return whether a failed answer failed because of the provider."""
    return reason in PROVIDER_FAILURE_REASONS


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


def set_index_status(
    *,
    metrics: ApiMetrics,
    index_name: str,
    backend: str,
    status: str,
) -> None:
    """Set the index status gauge: 1 for the given status, 0 for the others."""
    if status not in INDEX_STATUSES:
        raise ValueError(f"unknown index status: {status}")
    for candidate in INDEX_STATUSES:
        metrics.index_status.labels(
            index_name=index_name,
            backend=backend,
            status=candidate,
        ).set(1 if candidate == status else 0)


IndexFilesSignature = tuple[tuple[int, int, int] | None, ...]


def index_files_signature(index_path: Path) -> IndexFilesSignature:
    """Return what identifies the index files on disk without reading them.

    For the manifest, the documents file and the vectors file, live and staged,
    this is the modification time, the size and the inode, or None when the
    file is missing. It costs six stat calls. A writer replaces a file by
    renaming a new one over it, so every write changes the signature.
    """
    signature: list[tuple[int, int, int] | None] = []
    for filename in INDEX_SIGNATURE_FILENAMES:
        try:
            stat = (index_path / filename).stat()
        except OSError:
            signature.append(None)
        else:
            signature.append((stat.st_mtime_ns, stat.st_size, stat.st_ino))
    return tuple(signature)


class IndexGaugeRefresher:
    """Keep the two index gauges equal to the index on disk.

    The index is written by another process, so the API cannot be told when it
    changes. refresh() is called for every scrape. It compares the signature of
    the index files with the one it saw last, and reads the index again only
    when they differ. An unchanged index therefore costs six stat calls per
    scrape and is never read.

    The signature is taken before the index is read, and that earlier value is
    the one kept. A write that lands while the index is being read therefore
    leaves a signature that differs from the kept one, and the next scrape
    reads the index once more.

    read_index returns the status and the document count. Whatever it raises,
    refresh() does not raise: the status is "error" and the count is 0, so the
    scrape still answers with every other metric.

    refresh() reads files. Call it from a worker thread, never from the event
    loop.
    """

    def __init__(
        self,
        *,
        metrics: ApiMetrics,
        index_path: Path,
        index_name: str,
        backend: str,
        read_index: Callable[[], tuple[str, int]],
    ) -> None:
        self._metrics = metrics
        self._index_path = index_path
        self._index_name = index_name
        self._backend = backend
        self._read_index = read_index
        self._lock = threading.Lock()
        self._signature: IndexFilesSignature | None = None

    def refresh(self) -> bool:
        """Bring the gauges up to date. Return whether the index was read."""
        signature = index_files_signature(self._index_path)

        with self._lock:
            if signature == self._signature:
                return False

            try:
                status, document_count = self._read_index()
            except Exception:
                # Every error, on purpose: a scrape must never fail on the index.
                status, document_count = ERROR_STATUS, 0
            if status not in INDEX_STATUSES or not _is_count(document_count):
                status, document_count = ERROR_STATUS, 0

            set_index_document_count(
                metrics=self._metrics,
                index_name=self._index_name,
                backend=self._backend,
                document_count=document_count,
            )
            set_index_status(
                metrics=self._metrics,
                index_name=self._index_name,
                backend=self._backend,
                status=status,
            )
            self._signature = signature
            return True
