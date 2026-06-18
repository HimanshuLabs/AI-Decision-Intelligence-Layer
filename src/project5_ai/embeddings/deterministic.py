"""Deterministic local embedding provider.

This provider is intended for tests, local demos, retrieval plumbing, and
no-paid-key validation. It is not a production semantic embedding model.

The implementation uses stable feature hashing over normalized text features.
Given the same text, dimension, model name, and model version, it returns the
same vector across runs without relying on Python's randomized hash function.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass
from typing import Final

from project5_ai.embeddings.base import EmbeddingProvider
from project5_ai.embeddings.models import (
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingValidationError,
)

DETERMINISTIC_PROVIDER_NAME: Final[str] = "deterministic"
DETERMINISTIC_MODEL_NAME: Final[str] = "deterministic-hash-embedding"
DETERMINISTIC_MODEL_VERSION: Final[str] = "local-v001"
DEFAULT_DETERMINISTIC_DIMENSION: Final[int] = 64

_TOKEN_PATTERN: Final[re.Pattern[str]] = re.compile(r"[a-z0-9_]+")


def _require_positive_dimension(dimension: int) -> int:
    if dimension <= 0:
        raise EmbeddingValidationError("dimension must be greater than zero.")
    return dimension


def _normalize_text(text: str) -> str:
    return " ".join(text.casefold().split())


def _stable_hash_bytes(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _stable_bucket(feature: str, dimension: int) -> int:
    digest = _stable_hash_bytes(feature)
    return int.from_bytes(digest[:8], byteorder="big", signed=False) % dimension


def _stable_weight(feature: str) -> float:
    digest = _stable_hash_bytes(feature)
    raw = int.from_bytes(digest[8:16], byteorder="big", signed=False)
    magnitude = ((raw % 1000) + 1) / 1000.0
    sign = -1.0 if digest[16] % 2 else 1.0
    return sign * magnitude


def _text_features(text: str) -> list[str]:
    normalized = _normalize_text(text)
    tokens = _TOKEN_PATTERN.findall(normalized)

    features: list[str] = [f"text:{normalized}"]

    features.extend(f"token:{token}" for token in tokens)

    features.extend(
        f"bigram:{left}:{right}"
        for left, right in zip(tokens, tokens[1:], strict=False)
    )

    compact = normalized.replace(" ", "_")
    if len(compact) >= 3:
        features.extend(
            f"char3:{compact[index:index + 3]}"
            for index in range(len(compact) - 2)
        )

    return features


def deterministic_text_embedding(
    text: str,
    *,
    dimension: int = DEFAULT_DETERMINISTIC_DIMENSION,
    model_version: str = DETERMINISTIC_MODEL_VERSION,
) -> tuple[float, ...]:
    """Return a deterministic L2-normalized embedding vector for text."""
    checked_dimension = _require_positive_dimension(dimension)
    vector = [0.0] * checked_dimension

    features = _text_features(text)
    if not features:
        raise EmbeddingValidationError("text must not be empty.")

    for feature in features:
        versioned_feature = f"{model_version}:{feature}"
        bucket = _stable_bucket(versioned_feature, checked_dimension)
        vector[bucket] += _stable_weight(versioned_feature)

    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        vector[0] = 1.0
        return tuple(vector)

    return tuple(round(value / norm, 12) for value in vector)


@dataclass(frozen=True, slots=True)
class DeterministicEmbeddingProvider(EmbeddingProvider):
    """Local deterministic embedding provider for tests and demos."""

    vector_dimension: int = DEFAULT_DETERMINISTIC_DIMENSION
    version: str = DETERMINISTIC_MODEL_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "vector_dimension",
            _require_positive_dimension(self.vector_dimension),
        )
        if not self.version.strip():
            raise EmbeddingValidationError("model_version must not be empty.")

    @property
    def provider_name(self) -> str:
        return DETERMINISTIC_PROVIDER_NAME

    @property
    def model_name(self) -> str:
        return DETERMINISTIC_MODEL_NAME

    @property
    def model_version(self) -> str:
        return self.version

    @property
    def dimension(self) -> int:
        return self.vector_dimension

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        vector = deterministic_text_embedding(
            request.text,
            dimension=self.dimension,
            model_version=self.model_version,
        )

        return EmbeddingResult(
            input_id=request.input_id,
            vector=vector,
            dimension=self.dimension,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            text_hash=request.text_hash,
            metadata={
                **dict(request.metadata),
                "embedding_algorithm": "signed_feature_hashing_l2",
            },
        )
