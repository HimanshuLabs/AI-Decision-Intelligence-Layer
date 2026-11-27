"""Tests for retrieval API Pydantic schemas."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from project5_ai.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    ApiCitation,
    ApiErrorResponse,
    ApiMetadataFilters,
    ApiTrace,
    DocumentSearchRequest,
    DocumentSearchResponse,
    HealthResponse,
    IndexStatusResponse,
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
        text="Real-time-personalization-pipeline streaming event record evt_sample_001.",
        score=0.91,
        metadata={"source_project": "project1", "domain_tag": "streaming_events"},
        citation=build_citation(),
        rerank_score=0.95,
        rerank_explanation={"matched_keywords": ["streaming", "event"]},
    )


def test_document_search_request_defaults_are_local_first() -> None:
    request = DocumentSearchRequest(query=" show Real-time-personalization-pipeline streaming "
        "events ")

    assert request.query == "show Real-time-personalization-pipeline streaming events"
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
    assert document.text == (
        "Real-time-personalization-pipeline streaming event record evt_sample_001."
    )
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
        query="show Real-time-personalization-pipeline streaming events",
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


def test_answer_request_defaults_to_mock_provider_and_inherits_retrieval_fields() -> None:
    request = AnswerRequest(
        query=" show Real-time-personalization-pipeline streaming events ",
        top_k=10,
        min_score=0.25,
    )

    assert request.query == "show Real-time-personalization-pipeline streaming events"
    assert request.top_k == 10
    assert request.mode == "hybrid"
    assert request.rerank is True
    assert request.min_score == 0.25
    assert request.llm_provider == "mock"
    assert request.include_evidence is True


def test_answer_request_accepts_ollama_provider_without_requiring_runtime() -> None:
    request = AnswerRequest(
        query="show ML-Pipeline-Anomaly-Detection anomaly evidence",
        llm_provider="ollama",
        include_evidence=False,
    )

    assert request.llm_provider == "ollama"
    assert request.include_evidence is False


def test_answer_request_rejects_unknown_provider() -> None:
    with pytest.raises(ValidationError):
        AnswerRequest(
            query="show Real-time-personalization-pipeline streaming events",
            llm_provider="openai",  # type: ignore[arg-type]
        )


def test_answer_response_serializes_answer_evidence_and_generation_metadata() -> None:
    response = AnswerResponse(
        status="ok",
        query="show Real-time-personalization-pipeline streaming events",
        request_id="req_answer_001",
        trace_id="trace_answer_001",
        total_results=1,
        results=[build_retrieved_document()],
        answer_status="ok",
        answer="According to [1], Real-time-personalization-pipeline recorded evt_sample_001.",
        evidence_count=1,
        citations=["[1]"],
        provider_name="mock",
        model_name="mock-grounded-llm",
        model_version="local-v001",
        prompt_version="grounded_answer_v001",
        finish_reason="stop",
        usage={
            "input_tokens": 100,
            "output_tokens": 12,
            "total_tokens": 112,
        },
        generation_latency_ms=8.5,
        answer_metadata={
            "provider_called": True,
            "retrieval_total_results": 1,
        },
    )

    payload = response.model_dump(mode="json")

    assert payload["status"] == "ok"
    assert payload["answer_status"] == "ok"
    assert payload["answer"] == (
        "According to [1], Real-time-personalization-pipeline recorded evt_sample_001."
    )
    assert payload["evidence_count"] == 1
    assert payload["citations"] == ["[1]"]
    assert payload["provider_name"] == "mock"
    assert payload["model_name"] == "mock-grounded-llm"
    assert payload["prompt_version"] == "grounded_answer_v001"
    assert payload["usage"]["total_tokens"] == 112
    assert payload["generation_latency_ms"] == 8.5
    assert payload["results"][0]["citation"]["source_record_id"] == "evt_sample_001"
    assert payload["answer_metadata"]["provider_called"] is True


def test_answer_response_can_represent_insufficient_evidence() -> None:
    response = AnswerResponse(
        status="empty",
        query="show Project 9 records",
        request_id="req_answer_empty",
        trace_id="trace_answer_empty",
        total_results=0,
        results=[],
        answer_status="insufficient_evidence",
        answer="Insufficient evidence: retrieval returned no usable context for this question.",
        evidence_count=0,
        citations=[],
        prompt_version="grounded_answer_v001",
        answer_metadata={
            "provider_called": False,
            "reason": "empty_retrieval",
        },
    )

    payload = response.model_dump(mode="json")

    assert payload["status"] == "empty"
    assert payload["answer_status"] == "insufficient_evidence"
    assert payload["total_results"] == 0
    assert payload["results"] == []
    assert payload["evidence_count"] == 0
    assert payload["citations"] == []
    assert payload["provider_name"] is None
    assert payload["answer_metadata"]["provider_called"] is False


@pytest.mark.parametrize(
    ("field_name", "field_value"),
    (
        ("answer", "   "),
        ("citations", ["[1]", "   "]),
        ("usage", {"input_tokens": -1}),
        ("generation_latency_ms", -1.0),
    ),
)
def test_answer_response_rejects_invalid_answer_payload(
    field_name: str,
    field_value: object,
) -> None:
    payload = {
        "status": "ok",
        "query": "show Real-time-personalization-pipeline streaming events",
        "request_id": "req_answer_invalid",
        "trace_id": "trace_answer_invalid",
        "total_results": 1,
        "results": [build_retrieved_document()],
        "answer_status": "ok",
        "answer": "According to [1], Real-time-personalization-pipeline has evidence.",
        "evidence_count": 1,
        "citations": ["[1]"],
    }
    payload[field_name] = field_value

    with pytest.raises(ValidationError):
        AnswerResponse(**payload)


def test_health_response_claims_no_port_it_was_not_given() -> None:
    response = HealthResponse(version="0.1.0")

    assert response.service == "project5-retrieval-api"
    assert response.status == "ok"
    assert response.environment == "local"
    assert response.api_port is None
    assert HealthResponse(version="0.1.0", api_port=8005).api_port == 8005


def test_index_status_response_tracks_local_index_metadata() -> None:
    response = IndexStatusResponse(
        status="ok",
        index_name="project5_local",
        backend="local_numpy",
        document_count=2,
        embedding_model="deterministic-hash-embedding",
        embedding_model_version="local-v001",
    )

    assert response.document_count == 2
    assert response.backend == "local_numpy"
    assert response.embedding_model_version == "local-v001"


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
