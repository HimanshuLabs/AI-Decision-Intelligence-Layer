"""Tests for API document search service adapter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import DocumentSearchRequest
from project5_ai.api.search_service import (
    DocumentSearchServiceError,
    SearchCommandResult,
    build_search_command,
    parse_search_records,
    record_to_retrieved_document,
    search_documents_with_local_index,
)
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


def test_build_search_command_maps_request_fields_to_cli_args() -> None:
    request = DocumentSearchRequest(
        query="show Real-time-personalization-pipeline streaming events",
        top_k=7,
        mode="hybrid",
        rerank=True,
        filters={
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "domain_tag": "streaming_events",
            "schema_version": "source_schema_v001",
            "security_classification": "internal",
            "event_timestamp_start": "2026-06-01T00:00:00+00:00",
            "event_timestamp_end": "2026-06-30T23:59:59+00:00",
        },
    )

    command = build_search_command(
        request=request,
        index_path=Path("data/generated/vector_index"),
        search_script=Path("scripts/search_vector_index.py"),
    )

    assert command[:3] == [sys.executable, "scripts/search_vector_index.py", "--json"]
    assert "--index-dir=data/generated/vector_index" in command
    assert "--query=show Real-time-personalization-pipeline streaming events" in command
    assert "--top-k=7" in command
    assert "--mode=hybrid" in command
    assert "--rerank" in command
    assert "--source-project=project1" in command
    assert "--source-system=local_file" in command
    assert "--source-table=events_sample" in command
    assert "--domain-tag=streaming_events" in command
    assert "--schema-version=source_schema_v001" in command
    assert "--security-classification=internal" in command
    assert "--event-timestamp-start=2026-06-01T00:00:00+00:00" in command
    assert "--event-timestamp-end=2026-06-30T23:59:59+00:00" in command
    assert "show Real-time-personalization-pipeline streaming events" not in command


def test_build_search_command_omits_rerank_when_disabled() -> None:
    request = DocumentSearchRequest(
        query="show Real-time-personalization-pipeline streaming events",
        rerank=False,
    )

    command = build_search_command(request=request)

    assert "--rerank" not in command


def test_parse_search_records_reads_the_one_json_document() -> None:
    stdout = json.dumps(build_search_output(payloads=[build_record()]))

    assert parse_search_records(stdout) == [build_record()]


def test_record_to_retrieved_document_maps_citation_and_scores() -> None:
    document = record_to_retrieved_document(build_record())

    assert document.document_id == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert document.text == (
        "Real-time-personalization-pipeline streaming event record evt_sample_001."
    )
    assert document.score == 0.299
    assert document.rerank_score == 0.299
    assert document.citation.source_project == "project1"
    assert document.citation.source_system == "local_file"
    assert document.citation.source_entity == "events_sample"
    assert document.citation.source_record_id == "evt_sample_001"
    assert document.citation.chunk_hash == "a" * 64
    assert document.citation.event_timestamp is not None
    assert document.rerank_explanation == {
        "matched_keywords": ["project", "streaming"],
        "keyword_overlap_score": 0.75,
    }


def test_record_to_retrieved_document_rejects_missing_text() -> None:
    record = build_record(text="")

    with pytest.raises(DocumentSearchServiceError) as raised:
        record_to_retrieved_document(record)

    assert raised.value.reason == "malformed_output"
    assert "missing text" in raised.value.detail
    assert str(raised.value) == "Search could not be completed."


def test_search_documents_with_local_index_returns_retrieved_documents() -> None:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        assert "--json" in command
        assert timeout_seconds == 15.0
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[build_record()])),
            stderr="",
        )

    response = search_documents_with_local_index(
        request=DocumentSearchRequest(
            query="show Real-time-personalization-pipeline streaming events",
            debug=True,
        ),
        context=ApiRequestContext(
            request_id="req_001",
            trace_id="trace_001",
        ),
        command_runner=fake_runner,
    )

    assert response.status == "ok"
    assert response.query == "show Real-time-personalization-pipeline streaming events"
    assert response.request_id == "req_001"
    assert response.trace_id == "trace_001"
    assert response.total_results == 1
    assert response.results[0].citation.source_record_id == "evt_sample_001"
    assert response.debug_trace is not None
    assert response.debug_trace.details["implementation"] == "local_cli_adapter"
    assert response.debug_trace.details["result_count"] == 1


def test_search_documents_with_local_index_returns_empty_when_no_records() -> None:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[])),
            stderr="",
        )

    response = search_documents_with_local_index(
        request=DocumentSearchRequest(query="show ML-Pipeline-Anomaly-Detection anomalies"),
        context=ApiRequestContext(
            request_id="req_empty",
            trace_id="trace_empty",
        ),
        command_runner=fake_runner,
    )

    assert response.status == "empty"
    assert response.total_results == 0
    assert response.results == []
    assert response.debug_trace is None


def test_search_documents_with_local_index_raises_on_command_failure() -> None:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=2,
            stdout="",
            stderr="missing vector index file",
        )

    with pytest.raises(DocumentSearchServiceError) as raised:
        search_documents_with_local_index(
            request=DocumentSearchRequest(
                query="show Real-time-personalization-pipeline streaming events"
            ),
            context=ApiRequestContext(
                request_id="req_error",
                trace_id="trace_error",
            ),
            command_runner=fake_runner,
        )

    assert str(raised.value) == "Search could not be completed."
    assert raised.value.reason == "search_failed"
    assert raised.value.detail == "exit_code=2 stderr=missing vector index file"
