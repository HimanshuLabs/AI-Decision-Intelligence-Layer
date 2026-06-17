"""Embedding request/result models and validation errors.

This module is intentionally provider-neutral. It must not import OpenAI,
Hugging Face, Chroma, FAISS, Pinecone, or any paid/cloud SDK.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class EmbeddingProviderError(RuntimeError):
    """Base error for embedding provider failures."""


class EmbeddingProviderUnavailableError(EmbeddingProviderError):
    """Raised when a configured embedding provider cannot be used."""


class EmbeddingValidationError(ValueError):
    """Raised when embedding inputs or outputs fail validation."""


def current_utc_timestamp() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise EmbeddingValidationError(f"{field_name} must not be empty.")
    return normalized


def _require_timezone_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise EmbeddingValidationError(f"{field_name} must be timezone-aware.")
    return value


def _stable_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _validate_vector(vector: Sequence[float], expected_dimension: int) -> tuple[float, ...]:
    if expected_dimension <= 0:
        raise EmbeddingValidationError("dimension must be greater than zero.")

    normalized = tuple(float(value) for value in vector)

    if not normalized:
        raise EmbeddingValidationError("vector must not be empty.")

    if len(normalized) != expected_dimension:
        raise EmbeddingValidationError(
            "dimension must match vector length: "
            f"dimension={expected_dimension}, vector_length={len(normalized)}."
        )

    for value in normalized:
        if not math.isfinite(value):
            raise EmbeddingValidationError("vector must contain only finite values.")

    return normalized


@dataclass(frozen=True, slots=True)
class EmbeddingRequest:
    """Provider-neutral text embedding request."""

    input_id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_id", _require_non_empty(self.input_id, "input_id"))
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def text_hash(self) -> str:
        """Return a deterministic SHA-256 hash of the request text."""
        return _stable_text_hash(self.text)

    def to_dict(self) -> dict[str, Any]:
        """Return request as a JSON-serializable dictionary."""
        return {
            "input_id": self.input_id,
            "text": self.text,
            "text_hash": self.text_hash,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True, slots=True)
class EmbeddingResult:
    """Validated embedding vector returned by an embedding provider."""

    input_id: str
    vector: Sequence[float]
    dimension: int
    provider_name: str
    model_name: str
    model_version: str
    text_hash: str
    created_at: datetime = field(default_factory=current_utc_timestamp)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "input_id", _require_non_empty(self.input_id, "input_id"))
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
        object.__setattr__(self, "text_hash", _require_non_empty(self.text_hash, "text_hash"))
        object.__setattr__(self, "vector", _validate_vector(self.vector, self.dimension))
        object.__setattr__(
            self,
            "created_at",
            _require_timezone_aware(self.created_at, "created_at"),
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_dict(self) -> dict[str, Any]:
        """Return result as a JSON-serializable dictionary."""
        return {
            "input_id": self.input_id,
            "vector": list(self.vector),
            "dimension": self.dimension,
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "text_hash": self.text_hash,
            "created_at": self.created_at.isoformat(),
            "metadata": dict(self.metadata),
        }
