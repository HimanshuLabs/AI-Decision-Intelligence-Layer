"""Embedding provider contracts, models, and registry utilities."""

from project5_ai.embeddings.base import EmbeddingProvider
from project5_ai.embeddings.models import (
    EmbeddingProviderError,
    EmbeddingProviderUnavailableError,
    EmbeddingRequest,
    EmbeddingResult,
    EmbeddingValidationError,
)
from project5_ai.embeddings.registry import (
    EmbeddingProviderRegistry,
    clear_embedding_provider_registry,
    get_embedding_provider,
    list_embedding_providers,
    register_embedding_provider,
)

__all__ = [
    "EmbeddingProvider",
    "EmbeddingProviderError",
    "EmbeddingProviderRegistry",
    "EmbeddingProviderUnavailableError",
    "EmbeddingRequest",
    "EmbeddingResult",
    "EmbeddingValidationError",
    "clear_embedding_provider_registry",
    "get_embedding_provider",
    "list_embedding_providers",
    "register_embedding_provider",
]
