"""Provider-neutral embedding interface.

The embedding interface is deliberately small and SDK-free. Concrete providers
may be deterministic/local, local model backed, or paid API backed later, but
tests and core validation must not require external services.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from project5_ai.embeddings.models import EmbeddingRequest, EmbeddingResult


class EmbeddingProvider(ABC):
    """Abstract interface implemented by all embedding providers."""

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """Return a stable provider name used for config and lineage."""

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Return the embedding model name used for lineage."""

    @property
    @abstractmethod
    def model_version(self) -> str:
        """Return the embedding model version used for lineage."""

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the vector dimension produced by this provider."""

    @property
    def provider_key(self) -> str:
        """Return a stable provider/model identifier for logs and registry use."""
        return (
            f"{self.provider_name}:"
            f"{self.model_name}:"
            f"{self.model_version}:"
            f"{self.dimension}"
        )

    @abstractmethod
    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        """Embed a single request and return a validated embedding result."""

    def embed_batch(self, requests: Sequence[EmbeddingRequest]) -> list[EmbeddingResult]:
        """Embed multiple requests using the provider's single-record method.

        Providers may override this for efficient batching. The default keeps the
        interface usable for deterministic/local test providers.
        """
        return [self.embed(request) for request in requests]
