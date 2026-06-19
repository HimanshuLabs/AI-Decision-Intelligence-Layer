"""Deterministic local LLM provider for tests and offline development.

This provider is intentionally simple. It does not call a model backend, network
service, paid API, or local model server. It exists so the grounded answer layer
can be tested without OpenAI, Ollama, Hugging Face, or any external dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from project5_ai.llm.base import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderUnavailableError,
    LlmRole,
    LlmTokenUsage,
)

MOCK_LLM_PROVIDER_NAME = "mock"
MOCK_LLM_MODEL_NAME = "mock-grounded-llm"
MOCK_LLM_MODEL_VERSION = "local-v001"


def estimate_token_count(text: str) -> int:
    """Return a deterministic lightweight token estimate.

    This is not a tokenizer. It is a stable approximation for local tests,
    cost-control smoke checks, and usage metadata.
    """
    return len(text.split())


def truncate_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    """Truncate text to a simple word budget."""
    words = text.split()

    if len(words) <= max_tokens:
        return text, False

    return " ".join(words[:max_tokens]), True


@dataclass(frozen=True, slots=True)
class MockLlmProvider(LlmProvider):
    """Deterministic provider used by tests and local no-cost development."""

    model: str = MOCK_LLM_MODEL_NAME
    version: str = MOCK_LLM_MODEL_VERSION
    available: bool = True

    @property
    def provider_name(self) -> str:
        """Return provider name."""
        return MOCK_LLM_PROVIDER_NAME

    @property
    def model_name(self) -> str:
        """Return mock model name."""
        return self.model

    @property
    def model_version(self) -> str:
        """Return mock model version."""
        return self.version

    def is_available(self) -> bool:
        """Return whether this mock provider is enabled."""
        return self.available

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        """Return a deterministic local generation result."""
        if not self.available:
            raise LlmProviderUnavailableError("Mock LLM provider is not available.")

        started_at = perf_counter()
        system_messages = [
            message.content for message in request.messages if message.role is LlmRole.SYSTEM
        ]
        user_messages = [
            message.content for message in request.messages if message.role is LlmRole.USER
        ]

        system_instruction = system_messages[-1] if system_messages else "No system instruction."
        user_prompt = user_messages[-1] if user_messages else request.messages[-1].content

        raw_content = (
            "Mock grounded answer. "
            f"Prompt version: {request.prompt_version}. "
            f"System instruction: {system_instruction} "
            f"User request: {user_prompt}"
        )

        content, was_truncated = truncate_to_token_budget(
            text=raw_content,
            max_tokens=request.max_output_tokens,
        )

        input_tokens = sum(estimate_token_count(message.content) for message in request.messages)
        output_tokens = estimate_token_count(content)
        finish_reason = LlmFinishReason.LENGTH if was_truncated else LlmFinishReason.STOP
        latency_ms = (perf_counter() - started_at) * 1000

        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=content,
            finish_reason=finish_reason,
            usage=LlmTokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            latency_ms=latency_ms,
            metadata={
                "mock": True,
                "message_count": len(request.messages),
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
                "truncated": was_truncated,
            },
        )
