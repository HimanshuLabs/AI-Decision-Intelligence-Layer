"""Provider-neutral LLM contracts.

This module defines the LLM boundary only. It does not call OpenAI, Ollama,
Hugging Face, Anthropic, or any other model backend.

The LLM layer is answer-generation infrastructure. It must run after retrieval
and must receive prompts built from retrieved evidence only.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

DEFAULT_LLM_TEMPERATURE = 0.0
DEFAULT_LLM_MAX_OUTPUT_TOKENS = 512
MAX_LLM_TEMPERATURE = 1.0
MAX_LLM_OUTPUT_TOKENS = 4096


class LlmRole(StrEnum):
    """Supported chat message roles."""

    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"


class LlmFinishReason(StrEnum):
    """Normalized finish reasons returned by LLM providers."""

    STOP = "stop"
    LENGTH = "length"
    ERROR = "error"


class LlmProviderError(RuntimeError):
    """Base error for LLM provider failures."""


class LlmValidationError(ValueError):
    """Raised when LLM request or response data is invalid."""


class LlmProviderUnavailableError(LlmProviderError):
    """Raised when an optional LLM provider is not configured or unavailable."""


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise LlmValidationError(f"{field_name} must not be empty.")
    return normalized


def _validate_temperature(value: float) -> float:
    temperature = float(value)
    if not 0.0 <= temperature <= MAX_LLM_TEMPERATURE:
        raise LlmValidationError(
            f"temperature must be between 0.0 and {MAX_LLM_TEMPERATURE}."
        )
    return temperature


def _validate_max_output_tokens(value: int) -> int:
    if isinstance(value, bool) or value <= 0:
        raise LlmValidationError("max_output_tokens must be a positive integer.")
    if value > MAX_LLM_OUTPUT_TOKENS:
        raise LlmValidationError(
            f"max_output_tokens must be <= {MAX_LLM_OUTPUT_TOKENS}."
        )
    return value


def _validate_token_count(value: int, field_name: str) -> int:
    if isinstance(value, bool) or value < 0:
        raise LlmValidationError(f"{field_name} must be a non-negative integer.")
    return value


@dataclass(frozen=True, slots=True)
class LlmMessage:
    """One provider-neutral chat message."""

    role: LlmRole
    content: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "role", LlmRole(self.role))
        object.__setattr__(self, "content", _require_non_empty(self.content, "content"))

    def to_dict(self) -> dict[str, str]:
        """Return a JSON-serializable message payload."""
        return {
            "role": self.role.value,
            "content": self.content,
        }


@dataclass(frozen=True, slots=True)
class LlmTokenUsage:
    """Token usage reported by an LLM provider."""

    input_tokens: int = 0
    output_tokens: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "input_tokens",
            _validate_token_count(self.input_tokens, "input_tokens"),
        )
        object.__setattr__(
            self,
            "output_tokens",
            _validate_token_count(self.output_tokens, "output_tokens"),
        )

    @property
    def total_tokens(self) -> int:
        """Return total tokens used by the generation call."""
        return self.input_tokens + self.output_tokens

    def to_dict(self) -> dict[str, int]:
        """Return a JSON-serializable usage payload."""
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass(frozen=True, slots=True)
class LlmGenerationRequest:
    """Provider-neutral LLM generation request."""

    request_id: str
    prompt_version: str
    messages: Sequence[LlmMessage]
    max_output_tokens: int = DEFAULT_LLM_MAX_OUTPUT_TOKENS
    temperature: float = DEFAULT_LLM_TEMPERATURE
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _require_non_empty(self.request_id, "request_id"))
        object.__setattr__(
            self,
            "prompt_version",
            _require_non_empty(self.prompt_version, "prompt_version"),
        )

        messages = tuple(self.messages)
        if not messages:
            raise LlmValidationError("messages must not be empty.")

        for message in messages:
            if not isinstance(message, LlmMessage):
                raise LlmValidationError("messages must contain LlmMessage records.")

        object.__setattr__(self, "messages", messages)
        object.__setattr__(
            self,
            "max_output_tokens",
            _validate_max_output_tokens(self.max_output_tokens),
        )
        object.__setattr__(self, "temperature", _validate_temperature(self.temperature))
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable request payload."""
        return {
            "request_id": self.request_id,
            "prompt_version": self.prompt_version,
            "messages": [message.to_dict() for message in self.messages],
            "max_output_tokens": self.max_output_tokens,
            "temperature": self.temperature,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class LlmGenerationResult:
    """Provider-neutral LLM generation result."""

    request_id: str
    provider_name: str
    model_name: str
    model_version: str
    prompt_version: str
    content: str
    finish_reason: LlmFinishReason
    usage: LlmTokenUsage = field(default_factory=LlmTokenUsage)
    latency_ms: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _require_non_empty(self.request_id, "request_id"))
        object.__setattr__(
            self,
            "provider_name",
            _require_non_empty(self.provider_name, "provider_name"),
        )
        object.__setattr__(self, "model_name", _require_non_empty(self.model_name, "model_name"))
        object.__setattr__(
            self,
            "model_version",
            _require_non_empty(self.model_version, "model_version"),
        )
        object.__setattr__(
            self,
            "prompt_version",
            _require_non_empty(self.prompt_version, "prompt_version"),
        )
        object.__setattr__(self, "content", _require_non_empty(self.content, "content"))
        object.__setattr__(self, "finish_reason", LlmFinishReason(self.finish_reason))

        if self.latency_ms is not None and self.latency_ms < 0:
            raise LlmValidationError("latency_ms must be non-negative when provided.")

        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable result payload."""
        return {
            "request_id": self.request_id,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "prompt_version": self.prompt_version,
            "content": self.content,
            "finish_reason": self.finish_reason.value,
            "usage": self.usage.to_dict(),
            "latency_ms": self.latency_ms,
            "metadata": dict(self.metadata),
        }


class LlmProvider(ABC):
    """Abstract interface for optional LLM providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return provider name, for example mock or openai_compatible."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return model name."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Return model or provider version."""

    @property
    def provider_key(self) -> str:
        """Return stable provider identity for logs and traces."""
        return f"{self.provider_name}:{self.model_name}:{self.model_version}"

    def is_available(self) -> bool:
        """Return whether this provider is currently configured and usable."""
        return True

    @abstractmethod
    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        """Generate an answer from an already-built grounded prompt."""
