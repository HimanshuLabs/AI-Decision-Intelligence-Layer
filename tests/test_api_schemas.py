"""Tests for retrieval API Pydantic schemas."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from project5_ai.api.schemas import (
    ApiCitation,
    ApiErrorResponse,
    ApiMetadataFilters,
    ApiTrace,
    DocumentSearchRequest,
    DocumentSearchResponse,
    HealthResponse,
    IndexStatusResponse,
    MetricsPlaceholderResponse,
    RetrievedDocument,
    RetrieveRequest,
    RetrieveResponse,
)


def build_citation() -> ApiCitation:
    return ApiCitation(
        document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        source_project="project1",
        source_system="local_file",
        source_entity="events_sample",
        source_record_id="evt_sample_001",
        chunk_hash="a" * 64,
        event_timestamp=datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
    )


def build_retrieved_document() -> RetrievedDocument:
    return RetrievedDocument(
        document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        text="Project 1 streaming event record evt_sample_001.",
        score=0.91,
        metadata={"source_project": "project1", "domain_tag": "streaming_events"},
        citation=build_citation(),
        rerank_score=0.95,
        rerank_explanation={"matched_keywords": ["streaming", "event"]},
    )


def test_document_search_request_defaults_are_local_first() -> None:
    request = DocumentSearchRequest(query=" show Project 1 streaming events ")

    assert request.query == "show Project 1 streaming events"
    assert request.top_k == 5
    assert request.mode == "hybrid"
    assert request.filters == ApiMetadataFilters()
    assert request.rerank is True
    assert request.debug is False


def test_retrieve_request_accepts_filters_and_min_score() -> None:
    request = RetrieveRequest(
        query="show anomalies detected by ML pipeline",
        top_k=10,
        mode="hybrid",
        filters={
            "source_project": "project4",
            "domain_tag": "anomaly_detection",
            "event_timestamp_start": "2026-06-01T00:00:00+00:00",
            "event_timestamp_end": "2026-06-30T23:59:59+00:00",
        },
        min_score=0.25,
        debug=True,
    )

    assert request.query == "show anomalies detected by ML pipeline"
    assert request.top_k == 10
    assert request.filters.source_project == "project4"
    assert request.filters.domain_tag == "anomaly_detection"
    assert request.min_score == 0.25
    assert request.debug is True


@pytest.mark.parametrize("query", ("", "   "))
def test_search_request_rejects_empty_query(query: str) -> None:
    with pytest.raises(ValidationError):
        DocumentSearchRequest(query=query)


@pytest.mark.parametrize("top_k", (0, 51))
def test_search_request_rejects_invalid_top_k(top_k: int) -> None:
    with pytest.raises(ValidationError):
        DocumentSearchRequest(query="valid query", top_k=top_k)


def test_metadata_filters_reject_unknown_fields() -> None:
    with pytest.raises(ValidationError):
        ApiMetadataFilters(source_project="project1", unsupported="x")  # type: ignore[call-arg]


def test_metadata_filters_reject_blank_values() -> None:
    with pytest.raises(ValidationError):
        ApiMetadataFilters(source_project="   ")


def test_retrieved_document_requires_text_and_citation() -> None:
    document = build_retrieved_document()

    assert document.document_id == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert document.text == "Project 1 streaming event record evt_sample_001."
    assert document.score == 0.91
    assert document.citation.source_record_id == "evt_sample_001"
    assert document.rerank_score == 0.95


def test_retrieved_document_rejects_blank_text() -> None:
    with pytest.raises(ValidationError):
        RetrievedDocument(
            document_id="doc_1",
            text="   ",
            score=0.1,
            citation=ApiCitation(document_id="doc_1"),
        )


def test_document_search_response_serializes_evidence_and_trace() -> None:
    response = DocumentSearchResponse(
        status="ok",
        query="show Project 1 streaming events",
        request_id="req_001",
        trace_id="trace_001",
        total_results=1,
        results=[build_retrieved_document()],
        debug_trace=ApiTrace(
            request_id="req_001",
            trace_id="trace_001",
            route="vector_search",
            search_mode="hybrid",
            reranked=True,
            latency_ms=12.5,
            details={"vector_results": 1},
        ),
    )

    payload = response.model_dump(mode="json")

    assert payload["status"] == "ok"
    assert payload["total_results"] == 1
    assert payload["results"][0]["citation"]["source_project"] == "project1"
    assert payload["debug_trace"]["search_mode"] == "hybrid"
    assert payload["debug_trace"]["latency_ms"] == 12.5


def test_retrieve_response_can_represent_empty_evidence() -> None:
    response = RetrieveResponse(
        status="empty",
        query="show Project 9 records",
        request_id="req_empty",
        trace_id="trace_empty",
        total_results=0,
        results=[],
    )

    assert response.status == "empty"
    assert response.total_results == 0
    assert response.results == []


def test_health_response_uses_project5_api_port() -> None:
    response = HealthResponse(version="0.1.0")

    assert response.service == "project5-retrieval-api"
    assert response.status == "ok"
    assert response.environment == "local"
    assert response.api_port == 8005


def test_index_status_response_tracks_local_index_metadata() -> None:
    response = IndexStatusResponse(
        status="ok",
        index_name="project5_local",
        backend="numpy_local",
        index_path="data/generated/vector_index",
        document_count=2,
        embedding_model="deterministic-hash-embedding",
        embedding_model_version="local-v001",
    )

    assert response.document_count == 2
    assert response.backend == "numpy_local"
    assert response.embedding_model_version == "local-v001"


def test_metrics_placeholder_is_explicitly_not_implemented() -> None:
    response = MetricsPlaceholderResponse()

    assert response.status == "not_implemented"
    assert "placeholder" in response.message.lower()


def test_api_error_response_requires_traceable_identifiers() -> None:
    response = ApiErrorResponse(
        request_id="req_error",
        trace_id="trace_error",
        error_code="retrieval_failed",
        message="Retrieval failed.",
    )

    assert response.status == "error"
    assert response.error_code == "retrieval_failed"


def test_api_error_response_rejects_blank_message() -> None:
    with pytest.raises(ValidationError):
        ApiErrorResponse(
            request_id="req_error",
            trace_id="trace_error",
            error_code="retrieval_failed",
            message="   ",
        )
