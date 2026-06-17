"""Embedding provider registry.

The registry maps config-facing provider names to concrete provider instances.
It intentionally imports only local embedding contracts, so paid/cloud SDKs are
never imported by default.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from project5_ai.embeddings.base import EmbeddingProvider
from project5_ai.embeddings.models import (
    EmbeddingProviderUnavailableError,
    EmbeddingValidationError,
)


def _normalize_provider_name(provider_name: str) -> str:
    normalized = provider_name.strip()
    if not normalized:
        raise EmbeddingValidationError("provider_name must not be empty.")
    return normalized


@dataclass(slots=True)
class EmbeddingProviderRegistry:
    """In-memory registry for embedding providers."""

    _providers: dict[str, EmbeddingProvider] = field(default_factory=dict)

    def register(self, provider: EmbeddingProvider, *, replace: bool = False) -> None:
        """Register an embedding provider by its stable provider name."""
        provider_name = _normalize_provider_name(provider.provider_name)

        if provider_name in self._providers and not replace:
            raise EmbeddingProviderUnavailableError(
                f"Embedding provider already registered: {provider_name}."
            )

        self._providers[provider_name] = provider

    def get(self, provider_name: str) -> EmbeddingProvider:
        """Return a registered embedding provider by provider name."""
        normalized_provider_name = _normalize_provider_name(provider_name)

        try:
            return self._providers[normalized_provider_name]
        except KeyError:
            raise EmbeddingProviderUnavailableError(
                f"Embedding provider is not registered: {normalized_provider_name}."
            ) from None

    def names(self) -> list[str]:
        """Return registered provider names in deterministic order."""
        return sorted(self._providers)

    def clear(self) -> None:
        """Remove all registered providers from this registry."""
        self._providers.clear()


_DEFAULT_REGISTRY = EmbeddingProviderRegistry()


def register_embedding_provider(
    provider: EmbeddingProvider,
    *,
    replace: bool = False,
    registry: EmbeddingProviderRegistry | None = None,
) -> None:
    """Register a provider in the supplied or default registry."""
    active_registry = registry or _DEFAULT_REGISTRY
    active_registry.register(provider, replace=replace)


def get_embedding_provider(
    provider_name: str,
    *,
    registry: EmbeddingProviderRegistry | None = None,
) -> EmbeddingProvider:
    """Return a provider from the supplied or default registry."""
    active_registry = registry or _DEFAULT_REGISTRY
    return active_registry.get(provider_name)


def list_embedding_providers(
    *,
    registry: EmbeddingProviderRegistry | None = None,
) -> list[str]:
    """Return provider names from the supplied or default registry."""
    active_registry = registry or _DEFAULT_REGISTRY
    return active_registry.names()


def clear_embedding_provider_registry(
    *,
    registry: EmbeddingProviderRegistry | None = None,
) -> None:
    """Clear the supplied or default registry.

    This is primarily useful for tests and local process reset behavior.
    """
    active_registry = registry or _DEFAULT_REGISTRY
    active_registry.clear()
