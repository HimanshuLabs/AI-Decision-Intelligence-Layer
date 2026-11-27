"""Tests for deterministic local embedding provider."""

from __future__ import annotations

import math

import pytest

import project5_ai.embeddings as embeddings
from project5_ai.embeddings.deterministic import (
    DEFAULT_DETERMINISTIC_DIMENSION,
    DETERMINISTIC_MODEL_NAME,
    DETERMINISTIC_MODEL_VERSION,
    DETERMINISTIC_PROVIDER_NAME,
    DeterministicEmbeddingProvider,
    deterministic_text_embedding,
)
from project5_ai.embeddings.models import EmbeddingRequest, EmbeddingValidationError


def build_request(**overrides) -> EmbeddingRequest:
    values = {
        "input_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": (
            "Real-time-personalization-pipeline streaming event record evt_sample_001. "
            "User user_001 performed product_view for product sku_001."
        ),
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "streaming_events",
        },
    }
    values.update(overrides)
    return EmbeddingRequest(**values)


def vector_norm(vector: tuple[float, ...]) -> float:
    return math.sqrt(sum(value * value for value in vector))


def test_deterministic_provider_exposes_stable_lineage_properties() -> None:
    provider = DeterministicEmbeddingProvider()

    assert provider.provider_name == DETERMINISTIC_PROVIDER_NAME
    assert provider.model_name == DETERMINISTIC_MODEL_NAME
    assert provider.model_version == DETERMINISTIC_MODEL_VERSION
    assert provider.dimension == DEFAULT_DETERMINISTIC_DIMENSION
    assert provider.provider_key == (
        "deterministic:deterministic-hash-embedding:local-v001:64"
    )


def test_deterministic_text_embedding_is_stable_for_same_text() -> None:
    first = deterministic_text_embedding("same text", dimension=8)
    second = deterministic_text_embedding("same text", dimension=8)

    assert first == second
    assert len(first) == 8
    assert vector_norm(first) == pytest.approx(1.0)


def test_deterministic_text_embedding_changes_when_text_changes() -> None:
    first = deterministic_text_embedding("Real-time-personalization-pipeline product view "
        "event.", dimension=16)
    changed = deterministic_text_embedding("ML-Pipeline-Anomaly-Detection anomaly "
        "event.", dimension=16)

    assert first != changed


def test_deterministic_text_embedding_changes_when_model_version_changes() -> None:
    first = deterministic_text_embedding("same text", dimension=16, model_version="local-v001")
    changed = deterministic_text_embedding("same text", dimension=16, model_version="local-v002")

    assert first != changed


def test_deterministic_provider_returns_valid_embedding_result() -> None:
    provider = DeterministicEmbeddingProvider(vector_dimension=16)
    request = build_request()

    result = provider.embed(request)

    assert result.input_id == request.input_id
    assert result.dimension == 16
    assert len(result.vector) == 16
    assert vector_norm(result.vector) == pytest.approx(1.0)
    assert result.provider_name == "deterministic"
    assert result.model_name == "deterministic-hash-embedding"
    assert result.model_version == "local-v001"
    assert result.text_hash == request.text_hash
    assert result.metadata["source_project"] == "project1"
    assert result.metadata["source_record_id"] == "evt_sample_001"
    assert result.metadata["embedding_algorithm"] == "signed_feature_hashing_l2"


def test_deterministic_provider_is_repeatable_for_same_request() -> None:
    provider = DeterministicEmbeddingProvider(vector_dimension=32)
    request = build_request()

    first = provider.embed(request)
    second = provider.embed(request)

    assert first.vector == second.vector
    assert first.text_hash == second.text_hash


def test_deterministic_provider_different_requests_produce_different_vectors() -> None:
    provider = DeterministicEmbeddingProvider(vector_dimension=32)

    project1 = provider.embed(build_request(text="Real-time-personalization-pipeline product view "
        "event."))
    project4 = provider.embed(build_request(text="ML-Pipeline-Anomaly-Detection anomaly prediction "
        "event."))

    assert project1.vector != project4.vector


def test_deterministic_provider_batch_uses_base_contract() -> None:
    provider = DeterministicEmbeddingProvider(vector_dimension=8)
    requests = [
        build_request(input_id="chunk_001", text="Real-time-personalization-pipeline event."),
        build_request(input_id="chunk_002", text="ML-Pipeline-Anomaly-Detection anomaly."),
    ]

    results = provider.embed_batch(requests)

    assert [result.input_id for result in results] == ["chunk_001", "chunk_002"]
    assert all(result.dimension == 8 for result in results)
    assert results[0].vector != results[1].vector


@pytest.mark.parametrize("dimension", (0, -1))
def test_deterministic_provider_rejects_non_positive_dimension(dimension: int) -> None:
    with pytest.raises(EmbeddingValidationError, match="dimension must be greater than zero"):
        DeterministicEmbeddingProvider(vector_dimension=dimension)


def test_deterministic_provider_rejects_empty_model_version() -> None:
    with pytest.raises(EmbeddingValidationError, match="model_version must not be empty"):
        DeterministicEmbeddingProvider(version="   ")


def test_deterministic_text_embedding_rejects_non_positive_dimension() -> None:
    with pytest.raises(EmbeddingValidationError, match="dimension must be greater than zero"):
        deterministic_text_embedding("valid text", dimension=0)


def test_embedding_package_exports_deterministic_provider() -> None:
    assert embeddings.DeterministicEmbeddingProvider is DeterministicEmbeddingProvider
    assert embeddings.deterministic_text_embedding is deterministic_text_embedding
    assert embeddings.DEFAULT_DETERMINISTIC_DIMENSION == 64
    assert embeddings.DETERMINISTIC_PROVIDER_NAME == "deterministic"
