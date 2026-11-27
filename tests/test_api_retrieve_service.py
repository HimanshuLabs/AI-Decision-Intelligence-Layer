"""Tests for no-LLM retrieve service."""

from __future__ import annotations

import json
from typing import Any

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.retrieve_service import (
    apply_min_score_filter,
    retrieve_documents_with_local_index,
)
from project5_ai.api.schemas import ApiTrace, RetrieveRequest, RetrieveResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.retrieval.search_protocol import build_search_output


def build_record(**overrides: Any) -> dict[str, Any]:
    record = {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": "Real-time-personalization-pipeline streaming event record evt_sample_001.",
        "score": 0.299,
        "query_term_coverage": 1.0,
        "rerank_score": 0.299,
        "rerank_explanation": {
            "matched_keywords": ["project", "streaming"],
            "keyword_overlap_score": 0.75,
        },
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "chunk_hash": "a" * 64,
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "domain_tag": "streaming_events",
        },
    }
    record.update(overrides)
    return record


def test_retrieve_documents_with_local_index_returns_retrieve_response() -> None:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[build_record()])),
            stderr="",
        )

    response = retrieve_documents_with_local_index(
        request=RetrieveRequest(
            query="show Real-time-personalization-pipeline streaming events",
            debug=True,
        ),
        context=ApiRequestContext(
            request_id="req_retrieve_001",
            trace_id="trace_retrieve_001",
        ),
        command_runner=fake_runner,
    )

    assert isinstance(response, RetrieveResponse)
    assert response.status == "ok"
    assert response.total_results == 1
    assert response.results[0].citation.source_record_id == "evt_sample_001"
    assert response.debug_trace is not None
    assert response.debug_trace.details["implementation"] == "local_cli_adapter"


def test_retrieve_documents_with_local_index_applies_min_score() -> None:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[build_record(score=0.299)])),
            stderr="",
        )

    response = retrieve_documents_with_local_index(
        request=RetrieveRequest(
            query="show Real-time-personalization-pipeline streaming events",
            min_score=0.5,
            debug=True,
        ),
        context=ApiRequestContext(
            request_id="req_retrieve_empty",
            trace_id="trace_retrieve_empty",
        ),
        command_runner=fake_runner,
    )

    assert response.status == "empty"
    assert response.total_results == 0
    assert response.results == []
    assert response.debug_trace is not None
    assert response.debug_trace.details["min_score"] == 0.5
    assert response.debug_trace.details["pre_min_score_result_count"] == 1
    assert response.debug_trace.details["post_min_score_result_count"] == 0


def test_apply_min_score_filter_keeps_results_when_score_is_high_enough() -> None:
    response = RetrieveResponse(
        status="ok",
        query="show Real-time-personalization-pipeline streaming events",
        request_id="req_keep",
        trace_id="trace_keep",
        total_results=0,
        results=[],
        debug_trace=ApiTrace(
            request_id="req_keep",
            trace_id="trace_keep",
            route="vector_search",
            search_mode="hybrid",
            reranked=True,
            latency_ms=None,
            details={},
        ),
    )

    filtered = apply_min_score_filter(response=response, min_score=0.3)

    assert filtered.status == "empty"
    assert filtered.total_results == 0
    assert filtered.debug_trace is not None
    assert filtered.debug_trace.details["pre_min_score_result_count"] == 0
    assert filtered.debug_trace.details["post_min_score_result_count"] == 0


def test_apply_min_score_filter_returns_original_response_when_min_score_is_missing() -> None:
    response = RetrieveResponse(
        status="empty",
        query="show ML-Pipeline-Anomaly-Detection anomalies",
        request_id="req_none",
        trace_id="trace_none",
        total_results=0,
        results=[],
        debug_trace=None,
    )

    assert apply_min_score_filter(response=response, min_score=None) is response
