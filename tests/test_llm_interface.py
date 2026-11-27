"""Tests for provider-neutral LLM interface contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from project5_ai.llm import (
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmMessage,
    LlmProvider,
    LlmProviderError,
    LlmProviderUnavailableError,
    LlmRole,
    LlmTokenUsage,
    LlmValidationError,
)


class FakeLlmProvider(LlmProvider):
    """Tiny provider implementation for interface tests."""

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-local-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content="Grounded answer from fake provider.",
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=10, output_tokens=6),
            latency_ms=1.5,
            metadata={"test_provider": True},
        )


def build_request(**overrides) -> LlmGenerationRequest:
    values = {
        "request_id": "req_llm_001",
        "prompt_version": "grounded_answer_v001",
        "messages": (
            LlmMessage(
                role=LlmRole.SYSTEM,
                content="Answer only from retrieved evidence.",
            ),
            LlmMessage(
                role=LlmRole.USER,
                content="Question: what changed in ML-Pipeline-Anomaly-Detection?",
            ),
        ),
        "metadata": {"retrieval_status": "ok"},
    }
    values.update(overrides)
    return LlmGenerationRequest(**values)


def test_llm_roles_and_finish_reasons_are_explicit() -> None:
    assert LlmRole.SYSTEM == "system"
    assert LlmRole.USER == "user"
    assert LlmRole.ASSISTANT == "assistant"
    assert LlmFinishReason.STOP == "stop"
    assert LlmFinishReason.LENGTH == "length"
    assert LlmFinishReason.ERROR == "error"


def test_llm_message_serializes_role_and_content() -> None:
    message = LlmMessage(role=LlmRole.SYSTEM, content="Use retrieved context only.")

    assert message.to_dict() == {
        "role": "system",
        "content": "Use retrieved context only.",
    }


def test_llm_message_rejects_blank_content() -> None:
    with pytest.raises(LlmValidationError, match="content must not be empty"):
        LlmMessage(role=LlmRole.USER, content="   ")


def test_generation_request_defaults_are_low_cost_and_low_temperature() -> None:
    request = build_request()

    assert request.temperature == DEFAULT_LLM_TEMPERATURE
    assert request.temperature == 0.0
    assert request.max_output_tokens == DEFAULT_LLM_MAX_OUTPUT_TOKENS
    assert request.max_output_tokens == 512
    assert request.metadata == {"retrieval_status": "ok"}


def test_generation_request_serializes_prompt_and_messages() -> None:
    request = build_request()

    payload = request.to_dict()

    assert payload["request_id"] == "req_llm_001"
    assert payload["prompt_version"] == "grounded_answer_v001"
    assert payload["temperature"] == 0.0
    assert payload["max_output_tokens"] == 512
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][0]["content"] == "Answer only from retrieved evidence."
    assert payload["metadata"] == {"retrieval_status": "ok"}


@pytest.mark.parametrize("field_name", ("request_id", "prompt_version"))
def test_generation_request_rejects_blank_required_fields(field_name: str) -> None:
    with pytest.raises(LlmValidationError, match=f"{field_name} must not be empty"):
        build_request(**{field_name: "   "})


def test_generation_request_rejects_empty_messages() -> None:
    with pytest.raises(LlmValidationError, match="messages must not be empty"):
        build_request(messages=())


def test_generation_request_rejects_non_message_records() -> None:
    with pytest.raises(LlmValidationError, match="messages must contain LlmMessage records"):
        build_request(messages=("not-a-message",))  # type: ignore[arg-type]


@pytest.mark.parametrize("temperature", (-0.1, 1.1))
def test_generation_request_rejects_temperature_outside_guardrail(
    temperature: float,
) -> None:
    with pytest.raises(LlmValidationError, match="temperature must be between"):
        build_request(temperature=temperature)


@pytest.mark.parametrize("max_output_tokens", (0, -1, 4097))
def test_generation_request_rejects_invalid_max_output_tokens(
    max_output_tokens: int,
) -> None:
    with pytest.raises(LlmValidationError, match="max_output_tokens"):
        build_request(max_output_tokens=max_output_tokens)


def test_generation_request_is_immutable() -> None:
    request = build_request()

    with pytest.raises(FrozenInstanceError):
        request.request_id = "changed"  # type: ignore[misc]


def test_token_usage_computes_total_tokens() -> None:
    usage = LlmTokenUsage(input_tokens=11, output_tokens=7)

    assert usage.total_tokens == 18
    assert usage.to_dict() == {
        "input_tokens": 11,
        "output_tokens": 7,
        "total_tokens": 18,
    }


@pytest.mark.parametrize(
    ("field_name", "kwargs"),
    (
        ("input_tokens", {"input_tokens": -1}),
        ("output_tokens", {"output_tokens": -1}),
    ),
)
def test_token_usage_rejects_negative_counts(
    field_name: str,
    kwargs: dict[str, int],
) -> None:
    with pytest.raises(LlmValidationError, match=f"{field_name} must be"):
        LlmTokenUsage(**kwargs)


def test_generation_result_preserves_provider_model_prompt_and_usage_lineage() -> None:
    result = LlmGenerationResult(
        request_id="req_llm_001",
        provider_name="fake",
        model_name="fake-local-model",
        model_version="test-v001",
        prompt_version="grounded_answer_v001",
        content="Grounded answer from retrieved context.",
        finish_reason=LlmFinishReason.STOP,
        usage=LlmTokenUsage(input_tokens=20, output_tokens=8),
        latency_ms=3.25,
        metadata={"evidence_count": 2},
    )

    payload = result.to_dict()

    assert payload["request_id"] == "req_llm_001"
    assert payload["provider_name"] == "fake"
    assert payload["model_name"] == "fake-local-model"
    assert payload["model_version"] == "test-v001"
    assert payload["prompt_version"] == "grounded_answer_v001"
    assert payload["content"] == "Grounded answer from retrieved context."
    assert payload["finish_reason"] == "stop"
    assert payload["usage"]["total_tokens"] == 28
    assert payload["latency_ms"] == 3.25
    assert payload["metadata"] == {"evidence_count": 2}


@pytest.mark.parametrize(
    "field_name",
    (
        "request_id",
        "provider_name",
        "model_name",
        "model_version",
        "prompt_version",
        "content",
    ),
)
def test_generation_result_rejects_blank_required_fields(field_name: str) -> None:
    values = {
        "request_id": "req_llm_001",
        "provider_name": "fake",
        "model_name": "fake-local-model",
        "model_version": "test-v001",
        "prompt_version": "grounded_answer_v001",
        "content": "Grounded answer.",
        "finish_reason": LlmFinishReason.STOP,
    }
    values[field_name] = "   "

    with pytest.raises(LlmValidationError, match=f"{field_name} must not be empty"):
        LlmGenerationResult(**values)


def test_generation_result_rejects_negative_latency() -> None:
    with pytest.raises(LlmValidationError, match="latency_ms must be non-negative"):
        LlmGenerationResult(
            request_id="req_llm_001",
            provider_name="fake",
            model_name="fake-local-model",
            model_version="test-v001",
            prompt_version="grounded_answer_v001",
            content="Grounded answer.",
            finish_reason=LlmFinishReason.STOP,
            latency_ms=-1.0,
        )


def test_llm_provider_contract_exposes_provider_key_and_generation() -> None:
    provider = FakeLlmProvider()
    request = build_request()

    result = provider.generate(request)

    assert provider.provider_key == "fake:fake-local-model:test-v001"
    assert provider.is_available() is True
    assert result.request_id == "req_llm_001"
    assert result.provider_name == "fake"
    assert result.model_name == "fake-local-model"
    assert result.model_version == "test-v001"
    assert result.prompt_version == "grounded_answer_v001"
    assert result.content == "Grounded answer from fake provider."
    assert result.usage.total_tokens == 16


def test_llm_error_types_are_distinct() -> None:
    assert issubclass(LlmValidationError, ValueError)
    assert issubclass(LlmProviderError, RuntimeError)
    assert issubclass(LlmProviderUnavailableError, LlmProviderError)
