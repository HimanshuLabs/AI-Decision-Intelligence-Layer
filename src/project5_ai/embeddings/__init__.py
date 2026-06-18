"""Embedding provider contracts, models, and registry utilities."""

from project5_ai.embeddings.base import EmbeddingProvider
from project5_ai.embeddings.deterministic import (
    DEFAULT_DETERMINISTIC_DIMENSION,
    DETERMINISTIC_MODEL_NAME,
    DETERMINISTIC_MODEL_VERSION,
    DETERMINISTIC_PROVIDER_NAME,
    DeterministicEmbeddingProvider,
    deterministic_text_embedding,
)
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
    "deterministic_text_embedding",
    "DeterministicEmbeddingProvider",
    "DETERMINISTIC_PROVIDER_NAME",
    "DETERMINISTIC_MODEL_VERSION",
    "DETERMINISTIC_MODEL_NAME",
    "DEFAULT_DETERMINISTIC_DIMENSION",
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
