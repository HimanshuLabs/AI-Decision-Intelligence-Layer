"""Tests for grounded answer-generation service."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import pytest

from project5_ai.api.schemas import ApiCitation, RetrievedDocument, RetrieveResponse
from project5_ai.llm import (
    DEFAULT_ANSWER_PROMPT_CONFIG_PATH,
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    GroundedAnswerResult,
    GroundedAnswerServiceError,
    GroundedAnswerStatus,
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderError,
    LlmTokenUsage,
    PromptTemplate,
    build_prompt_evidence,
    citation_label,
    generate_grounded_answer,
    retrieved_document_to_prompt_evidence,
)
from project5_ai.llm.answer_service import WITHHELD_ANSWER_MESSAGE


class RecordingLlmProvider(LlmProvider):
    """Deterministic provider for answer-service tests."""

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
        return "recording"

    @property
    def model_name(self) -> str:
        return "recording-grounded-model"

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
            content="According to [1], Real-time-personalization-pipeline recorded evt_sample_001 "
                "for sku_001.",
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=101, output_tokens=12),
            latency_ms=12.5,
            metadata={
                "recording": True,
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
            },
        )


class UnsupportedClaimLlmProvider(RecordingLlmProvider):
    """Provider that returns a cited but unsupported answer."""

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        self.requests.append(request)

        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content="According to [1], AI-Decision-Intelligence-Layer is deployed on a managed "
                "cloud cluster.",
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=101, output_tokens=12),
            latency_ms=12.5,
            metadata={"recording": True},
        )


def build_document(**overrides: Any) -> RetrievedDocument:
    payload = {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": "Real-time-personalization-pipeline streaming event record evt_sample_001 for "
            "sku_001.",
        "score": 0.91,
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "streaming_events",
        },
        "citation": ApiCitation(
            document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
            source_project="project1",
            source_system="local_file",
            source_entity="events_sample",
            source_record_id="evt_sample_001",
            chunk_hash="a" * 64,
            event_timestamp=datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        ),
        "rerank_score": 0.95,
        "rerank_explanation": {
            "matched_keywords": ["project", "streaming", "sku_001"],
        },
    }
    payload.update(overrides)
    return RetrievedDocument(**payload)


def build_retrieval_response(
    *,
    results: list[RetrievedDocument] | None = None,
    status: str = "ok",
) -> RetrieveResponse:
    documents = results if results is not None else [build_document()]

    return RetrieveResponse(
        status=status,
        query="show Real-time-personalization-pipeline streaming events",
        request_id="req_answer_001",
        trace_id="trace_answer_001",
        total_results=len(documents),
        results=documents,
    )


def test_answer_service_default_prompt_config_path_is_local_config() -> None:
    assert DEFAULT_ANSWER_PROMPT_CONFIG_PATH.name == "prompts.yaml"
    assert str(DEFAULT_ANSWER_PROMPT_CONFIG_PATH) == "config/prompts.yaml"


def test_citation_label_is_stable_and_rejects_invalid_indices() -> None:
    assert citation_label(1) == "[1]"
    assert citation_label(2) == "[2]"

    with pytest.raises(ValueError, match="positive integer"):
        citation_label(0)


def test_retrieved_document_to_prompt_evidence_preserves_lineage() -> None:
    document = build_document()

    evidence = retrieved_document_to_prompt_evidence(document=document, index=1)

    assert evidence.document_id == document.document_id
    assert evidence.citation == "[1]"
    assert evidence.text == document.text
    assert evidence.score == 0.95
    assert evidence.metadata["source_project"] == "project1"
    assert evidence.metadata["source_system"] == "local_file"
    assert evidence.metadata["source_entity"] == "events_sample"
    assert evidence.metadata["source_record_id"] == "evt_sample_001"
    assert evidence.metadata["chunk_hash"] == "a" * 64
    assert evidence.metadata["event_timestamp"] == "2026-06-17T08:30:00+00:00"
    assert evidence.metadata["rerank_score"] == 0.95
    assert evidence.metadata["rerank_explanation"]["matched_keywords"] == [
        "project",
        "streaming",
        "sku_001",
    ]


def test_build_prompt_evidence_assigns_ordered_citation_labels() -> None:
    first = build_document(document_id="doc_1")
    second = build_document(
        document_id="doc_2",
        citation=ApiCitation(document_id="doc_2", source_record_id="evt_sample_002"),
    )

    evidence = build_prompt_evidence([first, second])

    assert [record.citation for record in evidence] == ["[1]", "[2]"]
    assert [record.document_id for record in evidence] == ["doc_1", "doc_2"]


def test_generate_grounded_answer_returns_insufficient_evidence_without_provider_call() -> None:
    provider = RecordingLlmProvider()
    retrieval_response = build_retrieval_response(results=[], status="empty")

    result = generate_grounded_answer(
        retrieval_response=retrieval_response,
        provider=provider,
    )

    assert result.status is GroundedAnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.has_answer is False
    assert result.answer == DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.evidence_count == 0
    assert result.citations == ()
    assert result.prompt_version == "grounded_answer_v005"
    assert result.metadata["provider_called"] is False
    assert result.metadata["reason"] == "empty_retrieval"
    assert provider.requests == []


def test_generate_grounded_answer_invokes_provider_with_retrieved_context() -> None:
    provider = RecordingLlmProvider()
    retrieval_response = build_retrieval_response()

    result = generate_grounded_answer(
        retrieval_response=retrieval_response,
        provider=provider,
    )

    assert result.status is GroundedAnswerStatus.OK
    assert result.has_answer is True
    assert result.answer == (
        "According to [1], Real-time-personalization-pipeline recorded evt_sample_001 for sku_001."
    )
    assert result.request_id == "req_answer_001"
    assert result.trace_id == "trace_answer_001"
    assert result.query == "show Real-time-personalization-pipeline streaming events"
    assert result.evidence_count == 1
    assert result.citations == ("[1]",)
    assert result.provider_name == "recording"
    assert result.model_name == "recording-grounded-model"
    assert result.model_version == "test-v001"
    assert result.prompt_version == "grounded_answer_v005"
    assert result.finish_reason == "stop"
    assert result.usage == {
        "input_tokens": 101,
        "output_tokens": 12,
        "total_tokens": 113,
    }
    assert result.generation_latency_ms == 12.5
    assert result.metadata["retrieval_status"] == "ok"
    assert result.metadata["retrieval_total_results"] == 1
    assert result.metadata["evidence_document_ids"] == [
        "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    ]

    assert len(provider.requests) == 1
    request = provider.requests[0]
    assert request.request_id == "req_answer_001"
    assert request.prompt_version == "grounded_answer_v005"
    assert request.temperature == 0.0
    assert request.max_output_tokens == 512
    assert request.metadata["trace_id"] == "trace_answer_001"
    assert request.metadata["evidence_count"] == 1
    assert "Retrieval is the source of truth" in request.messages[0].content
    assert "evt_sample_001" in request.messages[1].content
    assert "sku_001" in request.messages[1].content
    assert "[1]" in request.messages[1].content


def test_generate_grounded_answer_accepts_injected_prompt_template() -> None:
    template = PromptTemplate(
        name="unit_test_answer",
        version="unit_test_answer_v001",
        system_template="Use only context. {insufficient_evidence_message}",
        user_template="Q={question}\nN={evidence_count}\nCTX={context}",
        temperature=0.0,
        max_output_tokens=64,
        max_context_chars=2_000,
        insufficient_evidence_message="Insufficient evidence for unit test.",
    )
    provider = RecordingLlmProvider()
    retrieval_response = build_retrieval_response()

    result = generate_grounded_answer(
        retrieval_response=retrieval_response,
        provider=provider,
        prompt_template=template,
    )

    assert result.prompt_version == "unit_test_answer_v001"
    assert provider.requests[0].prompt_version == "unit_test_answer_v001"
    assert provider.requests[0].max_output_tokens == 64


def test_generate_grounded_answer_raises_when_provider_unavailable() -> None:
    provider = RecordingLlmProvider(available=False)
    retrieval_response = build_retrieval_response()

    with pytest.raises(GroundedAnswerServiceError, match="LLM provider is unavailable"):
        generate_grounded_answer(
            retrieval_response=retrieval_response,
            provider=provider,
        )


def test_generate_grounded_answer_wraps_provider_generation_failure() -> None:
    provider = RecordingLlmProvider(fail_generation=True)
    retrieval_response = build_retrieval_response()

    with pytest.raises(GroundedAnswerServiceError, match="LLM generation failed"):
        generate_grounded_answer(
            retrieval_response=retrieval_response,
            provider=provider,
        )


def test_generate_grounded_answer_withholds_unsupported_provider_output() -> None:
    provider = UnsupportedClaimLlmProvider()
    retrieval_response = build_retrieval_response()

    result = generate_grounded_answer(
        retrieval_response=retrieval_response,
        provider=provider,
    )
    validation = result.metadata["grounding_validation"]

    assert result.status is GroundedAnswerStatus.ERROR
    assert result.has_answer is False
    assert result.answer == WITHHELD_ANSWER_MESSAGE
    assert result.citations == ()
    assert result.available_citations == ("[1]",)
    assert result.evidence_count == 1
    assert result.provider_name == "recording"
    assert result.usage == {"input_tokens": 101, "output_tokens": 12, "total_tokens": 113}
    assert result.metadata["provider_called"] is True
    assert result.metadata["reason"] == "grounding_rejected"
    assert validation["is_supported"] is False
    assert validation["unsupported_reasons"] == [
        "unsupported_name:[1]",
        "no_specific_support:[1]",
    ]
    assert validation["matched_evidence_markers"] == []
    assert "managed cloud" not in json.dumps(result.to_dict())


def test_grounded_answer_result_serializes_traceable_payload() -> None:
    result = GroundedAnswerResult(
        request_id="req_result",
        trace_id="trace_result",
        query="show Real-time-personalization-pipeline events",
        status=GroundedAnswerStatus.OK,
        answer="According to [1], Real-time-personalization-pipeline has evidence.",
        evidence_count=1,
        citations=("[1]",),
        provider_name="recording",
        model_name="recording-model",
        model_version="test-v001",
        prompt_version="grounded_answer_v001",
        finish_reason="stop",
        usage={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        generation_latency_ms=3.5,
        metadata={"source": "unit_test"},
    )

    payload = result.to_dict()

    assert payload == {
        "request_id": "req_result",
        "trace_id": "trace_result",
        "query": "show Real-time-personalization-pipeline events",
        "status": "ok",
        "answer": "According to [1], Real-time-personalization-pipeline has evidence.",
        "evidence_count": 1,
        "citations": ["[1]"],
        "available_citations": [],
        "provider_name": "recording",
        "model_name": "recording-model",
        "model_version": "test-v001",
        "prompt_version": "grounded_answer_v001",
        "finish_reason": "stop",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 5,
            "total_tokens": 15,
        },
        "generation_latency_ms": 3.5,
        "metadata": {"source": "unit_test"},
    }


class DecliningLlmProvider(RecordingLlmProvider):
    """Provider that replies with the insufficient-evidence message plus a stray claim."""

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        self.requests.append(request)

        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE + " Possibly evt_sample_999.",
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=101, output_tokens=12),
            latency_ms=12.5,
            metadata={"recording": True},
        )


def test_generate_grounded_answer_returns_the_fixed_sentence_when_provider_declines() -> None:
    result = generate_grounded_answer(
        retrieval_response=build_retrieval_response(),
        provider=DecliningLlmProvider(),
    )

    assert result.status is GroundedAnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.answer == DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.citations == ()
    assert result.available_citations == ("[1]",)
    assert result.evidence_count == 1
    assert result.provider_name == "recording"
    assert result.metadata["provider_called"] is True
    assert result.metadata["reason"] == "provider_declined"
    assert result.metadata["grounding_validation"]["outcome"] == "insufficient_evidence"
    assert "evt_sample_999" not in json.dumps(result.to_dict())


def test_generate_grounded_answer_returns_only_the_labels_the_answer_used() -> None:
    second_id = "chunk_ragdoc_project1_events_sample_evt_sample_002_0000"
    second = build_document(
        document_id=second_id,
        text="Real-time-personalization-pipeline streaming event record evt_sample_002 for "
            "sku_009.",
        citation=ApiCitation(document_id=second_id, source_record_id="evt_sample_002"),
    )

    result = generate_grounded_answer(
        retrieval_response=build_retrieval_response(results=[build_document(), second]),
        provider=RecordingLlmProvider(),
    )

    assert result.status is GroundedAnswerStatus.OK
    assert result.evidence_count == 2
    assert result.citations == ("[1]",)
    assert result.available_citations == ("[1]", "[2]")
