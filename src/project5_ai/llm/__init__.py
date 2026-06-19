"""LLM provider contracts for optional grounded answer generation."""

from project5_ai.llm.base import (
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
    MAX_LLM_OUTPUT_TOKENS,
    MAX_LLM_TEMPERATURE,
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
from project5_ai.llm.mock_provider import (
    MOCK_LLM_MODEL_NAME,
    MOCK_LLM_MODEL_VERSION,
    MOCK_LLM_PROVIDER_NAME,
    MockLlmProvider,
    estimate_token_count,
    truncate_to_token_budget,
)

__all__ = [
    "MOCK_LLM_MODEL_NAME",
    "MOCK_LLM_MODEL_VERSION",
    "MOCK_LLM_PROVIDER_NAME",
    "MockLlmProvider",
    "estimate_token_count",
    "truncate_to_token_budget",
    "DEFAULT_LLM_MAX_OUTPUT_TOKENS",
    "DEFAULT_LLM_TEMPERATURE",
    "MAX_LLM_OUTPUT_TOKENS",
    "MAX_LLM_TEMPERATURE",
    "LlmFinishReason",
    "LlmGenerationRequest",
    "LlmGenerationResult",
    "LlmMessage",
    "LlmProvider",
    "LlmProviderError",
    "LlmProviderUnavailableError",
    "LlmRole",
    "LlmTokenUsage",
    "LlmValidationError",
]
