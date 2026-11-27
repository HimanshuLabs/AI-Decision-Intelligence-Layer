"""Tests for API grounded answer service adapter."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from project5_ai.api.answer_service import (
    AnswerServiceError,
    answer_from_retrieval_response,
    answer_with_local_index,
    build_answer_provider,
)
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import (
    AnswerRequest,
    ApiCitation,
    RetrievedDocument,
    RetrieveResponse,
)
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.llm import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderError,
    LlmTokenUsage,
    MockLlmProvider,
    OllamaProvider,
)
from project5_ai.retrieval.search_protocol import build_search_output


class StaticProvider(LlmProvider):
    """Small deterministic provider for API answer service tests."""

    def __init__(
        self,
        *,
        available: bool = True,
        fail_generation: bool = False,
    ) -> None:
        self.available = available
        self.fail_generation = fail_generation
        self.requests: list[LlmGenerationRequest] = []

    @property
    def provider_name(self) -> str:
        return "static"

    @property
    def model_name(self) -> str:
        return "static-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    def is_available(self) -> bool:
        return self.available

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        self.requests.append(request)

        if self.fail_generation:
            raise LlmProviderError("forced generation failure")

        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content="According to [1], Real-time-personalization-pipeline recorded evt_sample_001.",
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=25, output_tokens=8),
            latency_ms=4.5,
            metadata={"static": True},
        )


def build_record(**overrides: Any) -> dict[str, Any]:
    record = {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": "Real-time-personalization-pipeline streaming event record evt_sample_001.",
        "score": 0.91,
        "query_term_coverage": 1.0,
        "rerank_score": 0.95,
        "rerank_explanation": {
            "matched_keywords": ["project", "streaming"],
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


def build_retrieved_document() -> RetrievedDocument:
    return RetrievedDocument(
        document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        text="Real-time-personalization-pipeline streaming event record evt_sample_001.",
        score=0.91,
        metadata={
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "streaming_events",
        },
        citation=ApiCitation(
            document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
            source_project="project1",
            source_system="local_file",
            source_entity="events_sample",
            source_record_id="evt_sample_001",
            chunk_hash="a" * 64,
            event_timestamp=datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        ),
        rerank_score=0.95,
        rerank_explanation={"matched_keywords": ["project", "streaming"]},
    )


def build_empty_retrieval_response() -> RetrieveResponse:
    return RetrieveResponse(
        status="empty",
        query="show Project 9 records",
        request_id="req_empty_answer",
        trace_id="trace_empty_answer",
        total_results=0,
        results=[],
    )


def test_build_answer_provider_returns_mock_provider() -> None:
    provider = build_answer_provider("mock")

    assert isinstance(provider, MockLlmProvider)
    assert provider.provider_name == "mock"


def test_build_answer_provider_returns_ollama_provider_without_runtime_call() -> None:
    provider = build_answer_provider("ollama")

    assert isinstance(provider, OllamaProvider)
    assert provider.provider_name == "ollama"


def test_build_answer_provider_rejects_unknown_provider() -> None:
    with pytest.raises(AnswerServiceError) as raised:
        build_answer_provider("openai")

    assert raised.value.reason == "unsupported_provider"
    assert "Unsupported LLM provider" in raised.value.detail
    assert str(raised.value) == "The answer provider could not complete the request."


def test_answer_from_retrieval_response_handles_empty_evidence() -> None:
    provider = StaticProvider()
    request = AnswerRequest(query="show Project 9 records")
    retrieval_response = build_empty_retrieval_response()

    response = answer_from_retrieval_response(
        request=request,
        retrieval_response=retrieval_response,
        provider=provider,
    )

    assert response.status == "empty"
    assert response.answer_status == "insufficient_evidence"
    assert response.evidence_count == 0
    assert response.total_results == 0
    assert response.results == []
    assert response.provider_name is None
    assert response.prompt_version == "grounded_answer_v005"
    assert response.answer_metadata["provider_called"] is False
    assert provider.requests == []


def test_answer_with_local_index_retrieves_then_generates_grounded_answer() -> None:
    provider = StaticProvider()

    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[build_record()])),
            stderr="",
        )

    response = answer_with_local_index(
        request=AnswerRequest(
            query="show Real-time-personalization-pipeline streaming events",
            debug=True,
        ),
        context=ApiRequestContext(
            request_id="req_answer_001",
            trace_id="trace_answer_001",
        ),
        command_runner=fake_runner,
        provider=provider,
    )

    assert response.status == "ok"
    assert response.answer_status == "ok"
    assert response.answer == (
        "According to [1], Real-time-personalization-pipeline recorded evt_sample_001."
    )
    assert response.request_id == "req_answer_001"
    assert response.trace_id == "trace_answer_001"
    assert response.total_results == 1
    assert len(response.results) == 1
    assert response.results[0].citation.source_record_id == "evt_sample_001"
    assert response.evidence_count == 1
    assert response.citations == ["[1]"]
    assert response.provider_name == "static"
    assert response.model_name == "static-model"
    assert response.prompt_version == "grounded_answer_v005"
    assert response.usage["total_tokens"] == 33
    assert response.generation_latency_ms == 4.5
    assert response.answer_metadata["retrieval_total_results"] == 1
    assert response.answer_metadata["evidence_document_ids"] == [
        "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    ]
    assert response.debug_trace is not None
    assert response.debug_trace.details["implementation"] == "local_cli_adapter"

    assert len(provider.requests) == 1
    assert provider.requests[0].metadata["trace_id"] == "trace_answer_001"


def test_answer_with_local_index_can_hide_evidence_but_keep_citations() -> None:
    provider = StaticProvider()

    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[build_record()])),
            stderr="",
        )

    response = answer_with_local_index(
        request=AnswerRequest(
            query="show Real-time-personalization-pipeline streaming events",
            include_evidence=False,
        ),
        context=ApiRequestContext(
            request_id="req_answer_hidden",
            trace_id="trace_answer_hidden",
        ),
        command_runner=fake_runner,
        provider=provider,
    )

    assert response.status == "ok"
    assert response.total_results == 1
    assert response.results == []
    assert response.evidence_count == 1
    assert response.citations == ["[1]"]


def test_answer_from_retrieval_response_wraps_provider_failures() -> None:
    provider = StaticProvider(fail_generation=True)
    request = AnswerRequest(query="show Real-time-personalization-pipeline streaming events")
    retrieval_response = RetrieveResponse(
        status="ok",
        query=request.query,
        request_id="req_fail",
        trace_id="trace_fail",
        total_results=1,
        results=[build_retrieved_document()],
    )

    with pytest.raises(AnswerServiceError) as raised:
        answer_from_retrieval_response(
            request=request,
            retrieval_response=retrieval_response,
            provider=provider,
        )

    assert raised.value.reason == "generation_failed"
    assert "LLM generation failed" in raised.value.detail
    assert str(raised.value) == "The answer provider could not complete the request."
