"""Tests for grounded answer audit payload helpers."""

from __future__ import annotations

from project5_ai.api.answer_audit import (
    ANSWER_AUDIT_FAILURE_EVENT,
    ANSWER_AUDIT_SUCCESS_EVENT,
    answer_failure_audit_payload,
    answer_response_audit_payload,
)
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse


def build_answer_response() -> AnswerResponse:
    return AnswerResponse(
        status="ok",
        query="show Real-time-personalization-pipeline streaming events",
        request_id="req_audit_001",
        trace_id="trace_audit_001",
        total_results=1,
        results=[],
        debug_trace=None,
        answer_status="ok",
        answer="According to [1], Real-time-personalization-pipeline recorded evt_sample_001.",
        evidence_count=1,
        citations=["[1]"],
        provider_name="mock",
        model_name="mock-grounded-llm",
        model_version="local-v001",
        prompt_version="grounded_answer_v001",
        finish_reason="stop",
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        generation_latency_ms=8.5,
        answer_metadata={
            "retrieval_status": "ok",
            "retrieval_total_results": 1,
            "evidence_document_ids": [
                "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
            ],
            "grounding_validation": {
                "is_supported": True,
                "citations_in_answer": ["[1]"],
                "available_citations": ["[1]"],
                "matched_evidence_markers": ["evt_sample_001", "events_sample"],
                "unsupported_reasons": [],
            },
        },
    )


def test_answer_response_audit_payload_is_replayable_without_answer_text() -> None:
    payload = answer_response_audit_payload(build_answer_response())

    assert payload == {
        "event": ANSWER_AUDIT_SUCCESS_EVENT,
        "request_id": "req_audit_001",
        "trace_id": "trace_audit_001",
        "query": "show Real-time-personalization-pipeline streaming events",
        "query_length": 56,
        "retrieval_status": "ok",
        "answer_status": "ok",
        "relevance_gate": None,
        "retrieval_total_results": 1,
        "evidence_dropped_for_size": None,
        "total_results": 1,
        "evidence_count": 1,
        "citations": ["[1]"],
        "evidence_document_ids": [
            "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
        ],
        "provider_name": "mock",
        "model_name": "mock-grounded-llm",
        "model_version": "local-v001",
        "prompt_version": "grounded_answer_v001",
        "finish_reason": "stop",
        "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        "generation_latency_ms": 8.5,
        "provider_called": None,
        "failure_reason": None,
        "grounding_validation": {
            "is_supported": True,
            "citations_in_answer": ["[1]"],
            "available_citations": ["[1]"],
            "matched_evidence_marker_count": 2,
            "unsupported_reasons": [],
        },
    }

    assert "answer" not in payload
    assert "results" not in payload
    assert "matched_evidence_markers" not in payload["grounding_validation"]


def test_answer_response_audit_payload_handles_insufficient_evidence() -> None:
    response = AnswerResponse(
        status="empty",
        query="show missing Project 9 records",
        request_id="req_empty_audit",
        trace_id="trace_empty_audit",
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
            "retrieval_total_results": 0,
        },
    )

    payload = answer_response_audit_payload(response)

    assert payload["event"] == ANSWER_AUDIT_SUCCESS_EVENT
    assert payload["retrieval_status"] == "empty"
    assert payload["answer_status"] == "insufficient_evidence"
    assert payload["provider_called"] is False
    assert payload["failure_reason"] == "empty_retrieval"
    assert payload["evidence_count"] == 0
    assert payload["evidence_document_ids"] == []
    assert payload["grounding_validation"]["is_supported"] is None


def test_answer_failure_audit_payload_is_traceable_without_evidence_text() -> None:
    payload = answer_failure_audit_payload(
        request=AnswerRequest(
            query="show Real-time-personalization-pipeline streaming events",
            top_k=3,
            mode="hybrid",
            min_score=0.2,
            llm_provider="ollama",
            include_evidence=False,
        ),
        context=ApiRequestContext(
            request_id="req_failure_audit",
            trace_id="trace_failure_audit",
        ),
        error_code="ANSWER_GENERATION_FAILED",
        error_reason="provider_unavailable",
        error_message="The answer provider could not complete the request.",
    )

    assert payload == {
        "event": ANSWER_AUDIT_FAILURE_EVENT,
        "request_id": "req_failure_audit",
        "trace_id": "trace_failure_audit",
        "query": "show Real-time-personalization-pipeline streaming events",
        "query_length": 56,
        "requested_provider": "ollama",
        "include_evidence": False,
        "top_k": 3,
        "mode": "hybrid",
        "min_score": 0.2,
        "error_code": "ANSWER_GENERATION_FAILED",
        "error_reason": "provider_unavailable",
        "error_message": "The answer provider could not complete the request.",
    }

    assert "answer" not in payload
    assert "results" not in payload
    assert "prompt" not in payload
