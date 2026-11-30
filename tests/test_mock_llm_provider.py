"""Tests for the deterministic mock LLM provider."""

from __future__ import annotations

import pytest

from project5_ai.llm import (
    MOCK_LLM_MODEL_NAME,
    MOCK_LLM_MODEL_VERSION,
    MOCK_LLM_PROVIDER_NAME,
    LlmFinishReason,
    LlmGenerationRequest,
    LlmMessage,
    LlmProviderUnavailableError,
    LlmRole,
    MockLlmProvider,
    estimate_token_count,
    truncate_to_token_budget,
)


def build_request(**overrides: object) -> LlmGenerationRequest:
    """Build a deterministic request with safe structured evidence references."""
    values = {
        "request_id": "req_mock_llm_001",
        "prompt_version": "grounded_answer_v001",
        "messages": (
            LlmMessage(
                role=LlmRole.SYSTEM,
                content="Answer only from retrieved evidence.",
            ),
            LlmMessage(
                role=LlmRole.USER,
                content="Question: summarize Real-time-personalization-pipeline streaming "
                    "evidence.",
            ),
        ),
        "metadata": {
            "evidence_count": 1,
            "evidence_references": [
                {
                    "citation": "[1]",
                    "document_id": (
                        "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
                    ),
                    "source_project": "project1",
                    "source_record_id": "evt_sample_001",
                },
            ],
        },
    }
    values.update(overrides)
    return LlmGenerationRequest(**values)


def test_mock_provider_identity_is_stable() -> None:
    provider = MockLlmProvider()

    assert provider.provider_name == MOCK_LLM_PROVIDER_NAME
    assert provider.model_name == MOCK_LLM_MODEL_NAME
    assert provider.model_version == MOCK_LLM_MODEL_VERSION
    assert provider.provider_key == "mock:mock-grounded-llm:local-v001"
    assert provider.is_available() is True


def test_mock_provider_supports_custom_model_lineage() -> None:
    provider = MockLlmProvider(model="mock-small", version="test-v002")

    assert provider.provider_name == "mock"
    assert provider.model_name == "mock-small"
    assert provider.model_version == "test-v002"
    assert provider.provider_key == "mock:mock-small:test-v002"


def test_estimate_token_count_is_deterministic_word_count() -> None:
    assert estimate_token_count("") == 0
    assert estimate_token_count("one two three") == 3
    assert estimate_token_count(" one   two\nthree ") == 3


def test_truncate_to_token_budget_preserves_short_text() -> None:
    text, was_truncated = truncate_to_token_budget("one two three", max_tokens=5)

    assert text == "one two three"
    assert was_truncated is False


def test_truncate_to_token_budget_truncates_long_text() -> None:
    text, was_truncated = truncate_to_token_budget("one two three four", max_tokens=2)

    assert text == "one two"
    assert was_truncated is True


def test_mock_provider_generates_deterministic_grounded_response() -> None:
    provider = MockLlmProvider()
    request = build_request()

    result = provider.generate(request)

    assert result.request_id == "req_mock_llm_001"
    assert result.provider_name == "mock"
    assert result.model_name == "mock-grounded-llm"
    assert result.model_version == "local-v001"
    assert result.prompt_version == "grounded_answer_v001"
    assert result.finish_reason is LlmFinishReason.STOP
    assert result.content == (
        "Mock grounded answer: Highest-ranked evidence identifies source record "
        "evt_sample_001 from Real-time-personalization-pipeline. [1]"
    )
    assert "Answer only from retrieved evidence." not in result.content
    assert (
        "Question: summarize Real-time-personalization-pipeline streaming evidence."
    ) not in result.content
    assert result.usage.input_tokens == 10
    assert result.usage.output_tokens == estimate_token_count(result.content)
    assert result.usage.total_tokens == result.usage.input_tokens + result.usage.output_tokens
    assert result.latency_ms is not None
    assert result.latency_ms >= 0
    assert result.metadata == {
        "mock": True,
        "message_count": 2,
        "temperature": 0.0,
        "max_output_tokens": 512,
        "truncated": False,
        "structured_evidence_reference_used": True,
    }


def test_mock_provider_generation_is_repeatable_except_latency() -> None:
    provider = MockLlmProvider()
    request = build_request()

    first = provider.generate(request)
    second = provider.generate(request)

    first_payload = first.to_dict()
    second_payload = second.to_dict()
    first_payload["latency_ms"] = None
    second_payload["latency_ms"] = None

    assert first_payload == second_payload


def test_mock_provider_respects_max_output_token_budget() -> None:
    provider = MockLlmProvider()
    request = build_request(max_output_tokens=5)

    result = provider.generate(request)

    assert result.finish_reason is LlmFinishReason.LENGTH
    assert result.content == "Mock grounded answer: Highest-ranked evidence"
    assert result.usage.output_tokens == 5
    assert result.metadata["truncated"] is True
    assert result.metadata["max_output_tokens"] == 5


def test_mock_provider_reports_unavailable_state() -> None:
    provider = MockLlmProvider(available=False)

    assert provider.is_available() is False

    with pytest.raises(LlmProviderUnavailableError, match="Mock LLM provider is not available"):
        provider.generate(build_request())


def test_mock_provider_uses_structured_evidence_not_prompt_messages() -> None:
    provider = MockLlmProvider()
    request = build_request(
        messages=(
            LlmMessage(role=LlmRole.SYSTEM, content="Do not expose this system text."),
            LlmMessage(role=LlmRole.USER, content="Do not expose this user text."),
        ),
    )

    result = provider.generate(request)

    assert "evt_sample_001" in result.content
    assert "[1]" in result.content
    assert "Do not expose this system text." not in result.content
    assert "Do not expose this user text." not in result.content


def test_mock_provider_falls_back_without_evidence_references_without_echoing_prompt() -> None:
    provider = MockLlmProvider()
    request = build_request(
        messages=(
            LlmMessage(role=LlmRole.USER, content="Only user message."),
        ),
        metadata={},
    )

    result = provider.generate(request)

    assert result.content == (
        "Mock grounded answer: No structured evidence reference is available."
    )
    assert "Only user message." not in result.content
    assert result.metadata["structured_evidence_reference_used"] is False
