"""Tests for vector store model contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from project5_ai.vector_store import (
    MetadataFilter,
    VectorDeleteResult,
    VectorDistanceMetric,
    VectorDocument,
    VectorFilterOperator,
    VectorSearchRequest,
    VectorSearchResult,
    VectorStore,
    VectorStoreFilter,
    VectorStoreHealth,
    VectorStoreSnapshotStatus,
    VectorStoreStatus,
    VectorUpsertResult,
)


def build_metadata(**overrides) -> dict[str, object]:
    values: dict[str, object] = {
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
        "schema_version": "source_schema_v001",
        "source_document_hash": "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546",
        "chunk_hash": "498f2e7bda2dc7fc2638282858bf5240cf727320dbb8156b521507bfb5a0bfb7",
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "domain_tag": "streaming_events",
        "pipeline_run_id": "local_project1_adapter",
    }
    values.update(overrides)
    return values


def test_vector_enum_values_are_explicit() -> None:
    assert VectorDistanceMetric.COSINE == "cosine"
    assert VectorDistanceMetric.DOT_PRODUCT == "dot_product"
    assert VectorDistanceMetric.EUCLIDEAN == "euclidean"

    assert VectorFilterOperator.EQ == "eq"
    assert VectorFilterOperator.NE == "ne"
    assert VectorFilterOperator.IN == "in"
    assert VectorFilterOperator.NOT_IN == "not_in"
    assert VectorFilterOperator.GT == "gt"
    assert VectorFilterOperator.GTE == "gte"
    assert VectorFilterOperator.LT == "lt"
    assert VectorFilterOperator.LTE == "lte"

    assert VectorStoreStatus.AVAILABLE == "available"
    assert VectorStoreStatus.DEGRADED == "degraded"
    assert VectorStoreStatus.UNAVAILABLE == "unavailable"


def test_vector_document_preserves_vector_text_and_lineage_metadata() -> None:
    document = VectorDocument(
        document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        vector=[0.1, -0.2, 0.3],
        text="Real-time-personalization-pipeline streaming event record.",
        metadata=build_metadata(),
    )

    assert document.document_id == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert document.vector == (0.1, -0.2, 0.3)
    assert document.dimension == 3
    assert document.text == "Real-time-personalization-pipeline streaming event record."
    assert document.metadata["source_project"] == "project1"
    assert document.metadata["source_record_id"] == "evt_sample_001"
    assert document.metadata["embedding_model"] == "deterministic-hash-embedding"


def test_vector_document_is_immutable() -> None:
    document = VectorDocument(
        document_id="chunk_001",
        vector=[0.1, 0.2],
        metadata=build_metadata(),
    )

    with pytest.raises(FrozenInstanceError):
        document.document_id = "changed"  # type: ignore[misc]


@pytest.mark.parametrize("bad_vector", ([], [float("nan")], [float("inf")], [True]))
def test_vector_document_rejects_invalid_vectors(bad_vector: list[float]) -> None:
    with pytest.raises(ValueError):
        VectorDocument(
            document_id="chunk_001",
            vector=bad_vector,
            metadata=build_metadata(),
        )


def test_vector_document_rejects_missing_required_metadata() -> None:
    metadata = build_metadata()
    metadata.pop("source_record_id")

    with pytest.raises(ValueError, match="metadata missing required fields"):
        VectorDocument(
            document_id="chunk_001",
            vector=[0.1, 0.2],
            metadata=metadata,
        )


def test_metadata_filter_rejects_empty_field_name() -> None:
    with pytest.raises(ValueError, match="field_name must not be empty"):
        MetadataFilter(
            field_name=" ",
            operator=VectorFilterOperator.EQ,
            value="project1",
        )


def test_metadata_filter_rejects_none_value() -> None:
    with pytest.raises(ValueError, match="filter value must not be None"):
        MetadataFilter(
            field_name="source_project",
            operator=VectorFilterOperator.EQ,
            value=None,
        )


@pytest.mark.parametrize("bad_value", ("project1", []))
def test_metadata_filter_requires_sequence_for_in_filters(bad_value: object) -> None:
    with pytest.raises(ValueError, match="non-empty sequence"):
        MetadataFilter(
            field_name="source_project",
            operator=VectorFilterOperator.IN,
            value=bad_value,
        )


def test_vector_store_filter_builds_equality_filters_from_mapping() -> None:
    filters = VectorStoreFilter.from_mapping(
        {
            "source_project": "project1",
            "domain_tag": "streaming_events",
        }
    )

    assert len(filters.conditions) == 2
    assert filters.conditions[0].field_name == "source_project"
    assert filters.conditions[0].operator is VectorFilterOperator.EQ
    assert filters.conditions[0].value == "project1"


def test_vector_search_request_normalizes_query_vector_and_defaults() -> None:
    request = VectorSearchRequest(query_vector=[0.1, 0.2], top_k=5)

    assert request.query_vector == (0.1, 0.2)
    assert request.top_k == 5
    assert request.metric is VectorDistanceMetric.COSINE
    assert request.filters == VectorStoreFilter()
    assert request.include_vectors is False


@pytest.mark.parametrize("top_k", (0, -1))
def test_vector_search_request_rejects_invalid_top_k(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        VectorSearchRequest(query_vector=[0.1, 0.2], top_k=top_k)


def test_vector_search_result_preserves_score_and_metadata() -> None:
    result = VectorSearchResult(
        document_id="chunk_001",
        score=0.91,
        metadata=build_metadata(),
        text="Relevant chunk.",
        vector=[0.1, 0.2],
    )

    assert result.document_id == "chunk_001"
    assert result.score == 0.91
    assert result.text == "Relevant chunk."
    assert result.vector == (0.1, 0.2)
    assert result.metadata["domain_tag"] == "streaming_events"


def test_vector_search_result_rejects_non_finite_score() -> None:
    with pytest.raises(ValueError, match="score must be finite"):
        VectorSearchResult(
            document_id="chunk_001",
            score=float("nan"),
            metadata=build_metadata(),
        )


def test_vector_upsert_result_validates_count_accounting() -> None:
    result = VectorUpsertResult(
        requested_count=3,
        upserted_count=2,
        skipped_count=1,
        failed_count=0,
    )

    assert result.requested_count == 3
    assert result.upserted_count == 2


def test_vector_delete_result_validates_count_accounting() -> None:
    result = VectorDeleteResult(
        requested_count=3,
        deleted_count=1,
        missing_count=1,
        failed_count=1,
    )

    assert result.requested_count == 3
    assert result.deleted_count == 1


@pytest.mark.parametrize(
    "result",
    (
        lambda: VectorUpsertResult(requested_count=2, upserted_count=2, failed_count=1),
        lambda: VectorDeleteResult(requested_count=2, deleted_count=2, failed_count=1),
    ),
)
def test_vector_operation_results_reject_invalid_count_totals(result) -> None:
    with pytest.raises(ValueError, match="sum to requested_count"):
        result()


def test_vector_store_snapshot_status_preserves_index_state() -> None:
    snapshot = VectorStoreSnapshotStatus(
        collection_name="project5_local",
        vector_count=2,
        dimension=64,
        last_updated_at=datetime(2026, 6, 18, 3, 30, tzinfo=UTC),
        metadata={"backend": "local"},
    )

    assert snapshot.collection_name == "project5_local"
    assert snapshot.vector_count == 2
    assert snapshot.dimension == 64
    assert snapshot.metadata == {"backend": "local"}


def test_vector_store_health_marks_available_backend_as_healthy() -> None:
    health = VectorStoreHealth(
        backend_name="in_memory",
        collection_name="project5_local",
        status=VectorStoreStatus.AVAILABLE,
        checked_at=datetime(2026, 6, 18, 3, 30, tzinfo=UTC),
        message="ok",
        details={"vector_count": 2},
    )

    assert health.is_healthy is True
    assert health.message == "ok"
    assert health.details == {"vector_count": 2}


def test_vector_store_health_marks_degraded_backend_as_not_healthy() -> None:
    health = VectorStoreHealth(
        backend_name="in_memory",
        collection_name="project5_local",
        status=VectorStoreStatus.DEGRADED,
        checked_at=datetime(2026, 6, 18, 3, 30, tzinfo=UTC),
    )

    assert health.is_healthy is False


def test_vector_store_base_class_cannot_be_instantiated_directly() -> None:
    from project5_ai.vector_store import VectorStore

    with pytest.raises(TypeError):
        VectorStore()  # type: ignore[abstract]


class FakeVectorStore(VectorStore):
    def __init__(self) -> None:
        self.upserted_documents: list[VectorDocument] = []
        self.deleted_document_ids: list[str] = []

    @property
    def backend_name(self) -> str:
        return "fake"

    @property
    def collection_name(self) -> str:
        return "test_collection"

    def upsert(self, documents) -> VectorUpsertResult:
        self.upserted_documents.extend(documents)
        return VectorUpsertResult(
            requested_count=len(documents),
            upserted_count=len(documents),
        )

    def search(self, request: VectorSearchRequest) -> list[VectorSearchResult]:
        assert request.top_k > 0
        return [
            VectorSearchResult(
                document_id="chunk_001",
                score=0.95,
                metadata=build_metadata(),
                text="Matched fake document.",
            )
        ]

    def delete(self, document_ids) -> VectorDeleteResult:
        self.deleted_document_ids.extend(document_ids)
        return VectorDeleteResult(
            requested_count=len(document_ids),
            deleted_count=len(document_ids),
        )

    def snapshot_status(self) -> VectorStoreSnapshotStatus:
        return VectorStoreSnapshotStatus(
            collection_name=self.collection_name,
            vector_count=len(self.upserted_documents),
            dimension=64,
        )

    def health_check(self) -> VectorStoreHealth:
        return VectorStoreHealth(
            backend_name=self.backend_name,
            collection_name=self.collection_name,
            status=VectorStoreStatus.AVAILABLE,
            message="fake backend healthy",
        )


def test_vector_store_interface_supports_upsert_search_delete_snapshot_and_health() -> None:
    store = FakeVectorStore()
    document = VectorDocument(
        document_id="chunk_001",
        vector=[0.1, 0.2, 0.3],
        metadata=build_metadata(),
        text="Real-time-personalization-pipeline streaming event record.",
    )

    upsert_result = store.upsert([document])
    search_results = store.search(VectorSearchRequest(query_vector=[0.1, 0.2, 0.3], top_k=1))
    delete_result = store.delete(["chunk_001"])
    snapshot = store.snapshot_status()
    health = store.health_check()

    assert store.backend_name == "fake"
    assert store.collection_name == "test_collection"
    assert upsert_result.upserted_count == 1
    assert search_results[0].document_id == "chunk_001"
    assert search_results[0].score == 0.95
    assert delete_result.deleted_count == 1
    assert snapshot.collection_name == "test_collection"
    assert snapshot.vector_count == 1
    assert health.is_healthy is True
    assert health.message == "fake backend healthy"
