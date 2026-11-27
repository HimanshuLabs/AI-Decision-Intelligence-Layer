"""Tests for provider-neutral embedding request and result models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

import project5_ai.embeddings as embeddings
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


def build_request(**overrides) -> EmbeddingRequest:
    values = {
        "input_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": "Real-time-personalization-pipeline streaming event record evt_sample_001.",
        "metadata": {"source_project": "project1", "domain_tag": "streaming_events"},
    }
    values.update(overrides)
    return EmbeddingRequest(**values)


def build_result(**overrides) -> EmbeddingResult:
    request = build_request()
    values = {
        "input_id": request.input_id,
        "vector": [0.1, 0.2, 0.3, 0.4],
        "dimension": 4,
        "provider_name": "deterministic",
        "model_name": "deterministic-hash-embedding",
        "model_version": "test-v001",
        "text_hash": request.text_hash,
        "created_at": datetime(2026, 6, 17, 17, 0, tzinfo=UTC),
        "metadata": {"source_project": "project1", "domain_tag": "streaming_events"},
    }
    values.update(overrides)
    return EmbeddingResult(**values)


def test_embedding_errors_share_provider_error_base() -> None:
    assert issubclass(EmbeddingProviderUnavailableError, EmbeddingProviderError)


def test_embedding_request_serializes_with_stable_text_hash() -> None:
    request = build_request()
    same = build_request()
    changed = build_request(text="Changed text.")

    payload = request.to_dict()

    assert payload["input_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert payload["text"] == (
        "Real-time-personalization-pipeline streaming event record evt_sample_001."
    )
    assert len(payload["text_hash"]) == 64
    assert request.text_hash == same.text_hash
    assert request.text_hash != changed.text_hash
    assert payload["metadata"] == {
        "source_project": "project1",
        "domain_tag": "streaming_events",
    }


@pytest.mark.parametrize("field_name", ("input_id", "text"))
def test_embedding_request_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(EmbeddingValidationError, match=f"{field_name} must not be empty"):
        build_request(**{field_name: "   "})


def test_embedding_request_is_immutable() -> None:
    request = build_request()

    with pytest.raises(FrozenInstanceError):
        request.text = "changed"  # type: ignore[misc]


def test_embedding_result_serializes_validated_vector_and_model_lineage() -> None:
    result = build_result()

    payload = result.to_dict()

    assert payload["input_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert payload["vector"] == [0.1, 0.2, 0.3, 0.4]
    assert payload["dimension"] == 4
    assert payload["provider_name"] == "deterministic"
    assert payload["model_name"] == "deterministic-hash-embedding"
    assert payload["model_version"] == "test-v001"
    assert payload["created_at"] == "2026-06-17T17:00:00+00:00"
    assert len(payload["text_hash"]) == 64
    assert payload["metadata"]["source_project"] == "project1"


@pytest.mark.parametrize(
    "field_name",
    ("input_id", "provider_name", "model_name", "model_version", "text_hash"),
)
def test_embedding_result_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(EmbeddingValidationError, match=f"{field_name} must not be empty"):
        build_result(**{field_name: "   "})


def test_embedding_result_rejects_empty_vector() -> None:
    with pytest.raises(EmbeddingValidationError, match="vector must not be empty"):
        build_result(vector=[], dimension=4)


def test_embedding_result_rejects_dimension_mismatch() -> None:
    with pytest.raises(EmbeddingValidationError, match="dimension must match vector length"):
        build_result(vector=[0.1, 0.2], dimension=4)


@pytest.mark.parametrize("bad_value", (float("nan"), float("inf"), float("-inf")))
def test_embedding_result_rejects_non_finite_vector_values(bad_value: float) -> None:
    with pytest.raises(EmbeddingValidationError, match="vector must contain only finite values"):
        build_result(vector=[0.1, bad_value, 0.3, 0.4], dimension=4)


def test_embedding_result_rejects_non_positive_dimension() -> None:
    with pytest.raises(EmbeddingValidationError, match="dimension must be greater than zero"):
        build_result(vector=[0.1, 0.2], dimension=0)


def test_embedding_result_rejects_naive_created_at() -> None:
    with pytest.raises(EmbeddingValidationError, match="created_at must be timezone-aware"):
        build_result(created_at=datetime(2026, 6, 17, 17, 0))


def test_embedding_result_is_immutable() -> None:
    result = build_result()

    with pytest.raises(FrozenInstanceError):
        result.dimension = 8  # type: ignore[misc]

class FakeEmbeddingProvider(EmbeddingProvider):
    """Minimal test provider proving the base interface is SDK-free."""

    @property
    def provider_name(self) -> str:
        return "fake"

    @property
    def model_name(self) -> str:
        return "fake-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    @property
    def dimension(self) -> int:
        return 4

    def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        return EmbeddingResult(
            input_id=request.input_id,
            vector=[1.0, 0.0, 0.0, 0.0],
            dimension=self.dimension,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            text_hash=request.text_hash,
            created_at=datetime(2026, 6, 17, 17, 30, tzinfo=UTC),
            metadata=request.metadata,
        )


def test_embedding_provider_exposes_required_lineage_properties() -> None:
    provider = FakeEmbeddingProvider()

    assert provider.provider_name == "fake"
    assert provider.model_name == "fake-model"
    assert provider.model_version == "test-v001"
    assert provider.dimension == 4
    assert provider.provider_key == "fake:fake-model:test-v001:4"


def test_embedding_provider_default_batch_uses_single_embed_contract() -> None:
    provider = FakeEmbeddingProvider()
    requests = [
        build_request(input_id="chunk_001", text="first chunk"),
        build_request(input_id="chunk_002", text="second chunk"),
    ]

    results = provider.embed_batch(requests)

    assert [result.input_id for result in results] == ["chunk_001", "chunk_002"]
    assert all(result.provider_name == "fake" for result in results)
    assert all(result.dimension == 4 for result in results)
    assert all(result.vector == (1.0, 0.0, 0.0, 0.0) for result in results)


def test_embedding_provider_default_batch_handles_empty_request_list() -> None:
    provider = FakeEmbeddingProvider()

    assert provider.embed_batch([]) == []


def test_embedding_provider_cannot_be_instantiated_directly() -> None:
    with pytest.raises(TypeError):
        EmbeddingProvider()  # type: ignore[abstract]

class ReplacementFakeEmbeddingProvider(FakeEmbeddingProvider):
    """Second fake provider instance for replacement tests."""

    @property
    def model_version(self) -> str:
        return "test-v002"


def test_embedding_provider_registry_registers_and_returns_provider_by_name() -> None:
    registry = EmbeddingProviderRegistry()
    provider = FakeEmbeddingProvider()

    registry.register(provider)

    assert registry.get("fake") is provider
    assert registry.names() == ["fake"]


def test_embedding_provider_registry_rejects_unknown_provider() -> None:
    registry = EmbeddingProviderRegistry()

    with pytest.raises(EmbeddingProviderUnavailableError, match="not registered"):
        registry.get("missing")


def test_embedding_provider_registry_rejects_duplicate_provider_without_replace() -> None:
    registry = EmbeddingProviderRegistry()
    provider = FakeEmbeddingProvider()

    registry.register(provider)

    with pytest.raises(EmbeddingProviderUnavailableError, match="already registered"):
        registry.register(provider)


def test_embedding_provider_registry_can_replace_registered_provider() -> None:
    registry = EmbeddingProviderRegistry()
    original = FakeEmbeddingProvider()
    replacement = ReplacementFakeEmbeddingProvider()

    registry.register(original)
    registry.register(replacement, replace=True)

    assert registry.get("fake") is replacement
    assert registry.get("fake").model_version == "test-v002"


def test_embedding_provider_registry_rejects_empty_provider_name_lookup() -> None:
    registry = EmbeddingProviderRegistry()

    with pytest.raises(EmbeddingValidationError, match="provider_name must not be empty"):
        registry.get("   ")


def test_default_embedding_provider_registry_supports_config_driven_lookup() -> None:
    clear_embedding_provider_registry()
    provider = FakeEmbeddingProvider()

    register_embedding_provider(provider)

    assert list_embedding_providers() == ["fake"]
    assert get_embedding_provider("fake") is provider

    clear_embedding_provider_registry()
    assert list_embedding_providers() == []

def test_embedding_package_exports_public_contracts() -> None:
    assert embeddings.EmbeddingProvider is EmbeddingProvider
    assert embeddings.EmbeddingRequest is EmbeddingRequest
    assert embeddings.EmbeddingResult is EmbeddingResult
    assert embeddings.EmbeddingProviderRegistry is EmbeddingProviderRegistry
    assert embeddings.EmbeddingProviderError is EmbeddingProviderError
    assert embeddings.EmbeddingProviderUnavailableError is EmbeddingProviderUnavailableError
    assert embeddings.EmbeddingValidationError is EmbeddingValidationError
    assert embeddings.get_embedding_provider is get_embedding_provider
    assert embeddings.register_embedding_provider is register_embedding_provider
    assert embeddings.list_embedding_providers is list_embedding_providers
    assert embeddings.clear_embedding_provider_registry is clear_embedding_provider_registry

