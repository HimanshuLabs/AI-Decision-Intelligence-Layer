"""Tests for the local NumPy vector store backend."""

from __future__ import annotations

import pytest

from project5_ai.vector_store import (
    MetadataFilter,
    VectorDistanceMetric,
    VectorDocument,
    VectorFilterOperator,
    VectorSearchRequest,
    VectorStoreFilter,
    VectorStoreStatus,
)
from project5_ai.vector_store.local_numpy import LocalNumpyVectorStore


def build_metadata(**overrides) -> dict[str, object]:
    values: dict[str, object] = {
        "source_project": "project4",
        "source_system": "local_file",
        "source_entity": "anomaly_predictions",
        "source_record_id": "prediction_001",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
        "schema_version": "source_schema_v001",
        "source_document_hash": "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546",
        "chunk_hash": "498f2e7bda2dc7fc2638282858bf5240cf727320dbb8156b521507bfb5a0bfb7",
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "domain_tag": "ml_anomalies",
        "pipeline_run_id": "local_project4_adapter",
        "score": 0.91,
    }
    values.update(overrides)
    return values


def build_document(
    document_id: str,
    vector: list[float],
    text: str,
    **metadata_overrides,
) -> VectorDocument:
    return VectorDocument(
        document_id=document_id,
        vector=vector,
        text=text,
        metadata=build_metadata(**metadata_overrides),
    )


def test_local_numpy_store_starts_empty_and_healthy() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")

    snapshot = store.snapshot_status()
    health = store.health_check()

    assert store.backend_name == "local_numpy"
    assert store.collection_name == "project5_local"
    assert snapshot.collection_name == "project5_local"
    assert snapshot.vector_count == 0
    assert snapshot.dimension is None
    assert snapshot.last_updated_at is None
    assert snapshot.metadata["backend_name"] == "local_numpy"
    assert health.status is VectorStoreStatus.AVAILABLE
    assert health.is_healthy is True
    assert health.details["vector_count"] == 0


def test_local_numpy_store_upserts_documents_and_reports_snapshot() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    documents = [
        build_document(
            "chunk_anomaly_001",
            [1.0, 0.0, 0.0],
            "ML-Pipeline-Anomaly-Detection detected an anomaly for user activity.",
        ),
        build_document(
            "chunk_stream_001",
            [0.0, 1.0, 0.0],
            "Real-time-personalization-pipeline captured a normal streaming event.",
            source_project="project1",
            domain_tag="streaming_events",
            source_record_id="evt_001",
        ),
    ]

    result = store.upsert(documents)
    snapshot = store.snapshot_status()

    assert result.requested_count == 2
    assert result.upserted_count == 2
    assert result.skipped_count == 0
    assert result.failed_count == 0
    assert snapshot.vector_count == 2
    assert snapshot.dimension == 3
    assert snapshot.last_updated_at is not None
    assert snapshot.last_updated_at.tzinfo is not None


def test_local_numpy_store_returns_top_k_cosine_results_in_score_order() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_anomaly_exact",
                [1.0, 0.0, 0.0],
                "Exact anomaly match from ML-Pipeline-Anomaly-Detection.",
            ),
            build_document(
                "chunk_anomaly_related",
                [0.5, 0.5, 0.0],
                "Related anomaly investigation context.",
                source_record_id="prediction_002",
            ),
            build_document(
                "chunk_stream_unrelated",
                [0.0, 1.0, 0.0],
                "Unrelated streaming event context.",
                source_project="project1",
                domain_tag="streaming_events",
                source_record_id="evt_001",
            ),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=2,
            metric=VectorDistanceMetric.COSINE,
        )
    )

    assert [result.document_id for result in results] == [
        "chunk_anomaly_exact",
        "chunk_anomaly_related",
    ]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.70710678)
    assert results[0].text == "Exact anomaly match from ML-Pipeline-Anomaly-Detection."
    assert results[0].vector is None


def test_local_numpy_store_can_include_vectors_in_search_results() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_anomaly_exact",
                [1.0, 0.0, 0.0],
                "Exact anomaly match from ML-Pipeline-Anomaly-Detection.",
            )
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=1,
            include_vectors=True,
        )
    )

    assert len(results) == 1
    assert results[0].document_id == "chunk_anomaly_exact"
    assert results[0].vector == (1.0, 0.0, 0.0)


def test_local_numpy_store_applies_metadata_filters_before_ranking() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_anomaly_001",
                [1.0, 0.0, 0.0],
                "ML-Pipeline-Anomaly-Detection anomaly context.",
            ),
            build_document(
                "chunk_stream_001",
                [0.99, 0.01, 0.0],
                "Real-time-personalization-pipeline streaming context with similar vector.",
                source_project="project1",
                domain_tag="streaming_events",
                source_record_id="evt_001",
            ),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=VectorStoreFilter.from_mapping({"source_project": "project4"}),
        )
    )

    assert [result.document_id for result in results] == ["chunk_anomaly_001"]
    assert results[0].metadata["source_project"] == "project4"


def test_local_numpy_store_supports_in_and_gte_metadata_filters() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_low_score",
                [1.0, 0.0, 0.0],
                "Low anomaly score.",
                score=0.41,
                source_record_id="prediction_low",
            ),
            build_document(
                "chunk_high_score",
                [0.9, 0.1, 0.0],
                "High anomaly score.",
                score=0.93,
                source_record_id="prediction_high",
            ),
        ]
    )

    filters = VectorStoreFilter(
        conditions=(
            MetadataFilter(
                field_name="domain_tag",
                operator=VectorFilterOperator.IN,
                value=("ml_anomalies",),
            ),
            MetadataFilter(
                field_name="score",
                operator=VectorFilterOperator.GTE,
                value=0.9,
            ),
        )
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=filters,
        )
    )

    assert [result.document_id for result in results] == ["chunk_high_score"]
    assert results[0].metadata["score"] == 0.93


def test_local_numpy_store_replaces_existing_document_on_duplicate_upsert() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")

    store.upsert(
        [
            build_document(
                "chunk_replace_me",
                [0.0, 1.0, 0.0],
                "Old text.",
            )
        ]
    )
    store.upsert(
        [
            build_document(
                "chunk_replace_me",
                [1.0, 0.0, 0.0],
                "New text.",
            )
        ]
    )

    results = store.search(VectorSearchRequest(query_vector=[1.0, 0.0, 0.0], top_k=1))
    snapshot = store.snapshot_status()

    assert snapshot.vector_count == 1
    assert results[0].document_id == "chunk_replace_me"
    assert results[0].text == "New text."
    assert results[0].score == pytest.approx(1.0)


def test_local_numpy_store_delete_reports_deleted_and_missing_counts() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_existing",
                [1.0, 0.0, 0.0],
                "Existing document.",
            )
        ]
    )

    result = store.delete(["chunk_existing", "chunk_missing"])
    snapshot = store.snapshot_status()

    assert result.requested_count == 2
    assert result.deleted_count == 1
    assert result.missing_count == 1
    assert result.failed_count == 0
    assert snapshot.vector_count == 0
    assert snapshot.dimension is None


def test_local_numpy_store_returns_empty_results_when_no_documents_match() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")

    results = store.search(VectorSearchRequest(query_vector=[1.0, 0.0, 0.0], top_k=5))

    assert results == []


def test_local_numpy_store_rejects_query_dimension_mismatch() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_anomaly_001",
                [1.0, 0.0, 0.0],
                "ML-Pipeline-Anomaly-Detection anomaly context.",
            )
        ]
    )

    with pytest.raises(ValueError, match="query vector dimension"):
        store.search(VectorSearchRequest(query_vector=[1.0, 0.0], top_k=1))


def test_local_numpy_store_rejects_upsert_dimension_mismatch() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_anomaly_001",
                [1.0, 0.0, 0.0],
                "ML-Pipeline-Anomaly-Detection anomaly context.",
            )
        ]
    )

    with pytest.raises(ValueError, match="document vector dimension"):
        store.upsert(
            [
                build_document(
                    "chunk_bad_dimension",
                    [1.0, 0.0],
                    "Bad dimension context.",
                )
            ]
        )


def test_local_numpy_store_rejects_unsupported_search_metric() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_document(
                "chunk_anomaly_001",
                [1.0, 0.0, 0.0],
                "ML-Pipeline-Anomaly-Detection anomaly context.",
            )
        ]
    )

    with pytest.raises(ValueError, match="only cosine search is supported"):
        store.search(
            VectorSearchRequest(
                query_vector=[1.0, 0.0, 0.0],
                top_k=1,
                metric=VectorDistanceMetric.DOT_PRODUCT,
            )
        )


def test_local_numpy_store_rejects_empty_collection_name() -> None:
    with pytest.raises(ValueError, match="collection_name must not be empty"):
        LocalNumpyVectorStore(collection_name=" ")


def build_vector_document(
    *,
    document_id: str,
    vector: list[float],
    metadata: dict[str, object],
    text: str = "retrieval evidence text",
) -> VectorDocument:
    """Build a vector document for local vector-store filter tests."""
    return VectorDocument(
        document_id=document_id,
        vector=vector,
        metadata=metadata,
        text=text,
    )


def test_local_numpy_vector_store_applies_domain_tag_in_filter() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_vector_document(
                document_id="chunk_project1_streaming",
                vector=[1.0, 0.0, 0.0],
                metadata=build_metadata(domain_tag="streaming_events"),
            ),
            build_vector_document(
                document_id="chunk_project4_anomaly",
                vector=[0.9, 0.1, 0.0],
                metadata=build_metadata(
                    source_project="project4",
                    source_entity="anomaly_predictions",
                    source_record_id="prediction_001",
                    domain_tag="ml_anomalies",
                ),
            ),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=VectorStoreFilter(
                conditions=(
                    MetadataFilter(
                        field_name="domain_tag",
                        operator=VectorFilterOperator.IN,
                        value=("ml_anomalies",),
                    ),
                )
            ),
        )
    )

    assert [result.document_id for result in results] == ["chunk_project4_anomaly"]


def test_local_numpy_vector_store_applies_event_timestamp_range_filters() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_vector_document(
                document_id="chunk_before_range",
                vector=[1.0, 0.0, 0.0],
                metadata=build_metadata(
                    source_record_id="evt_before",
                    event_timestamp="2026-06-01T00:00:00+00:00",
                ),
            ),
            build_vector_document(
                document_id="chunk_inside_range",
                vector=[0.9, 0.1, 0.0],
                metadata=build_metadata(
                    source_record_id="evt_inside",
                    event_timestamp="2026-06-17T08:30:00+00:00",
                ),
            ),
            build_vector_document(
                document_id="chunk_after_range",
                vector=[0.8, 0.2, 0.0],
                metadata=build_metadata(
                    source_record_id="evt_after",
                    event_timestamp="2026-07-01T00:00:00+00:00",
                ),
            ),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=VectorStoreFilter(
                conditions=(
                    MetadataFilter(
                        field_name="event_timestamp",
                        operator=VectorFilterOperator.GTE,
                        value="2026-06-17T00:00:00+00:00",
                    ),
                    MetadataFilter(
                        field_name="event_timestamp",
                        operator=VectorFilterOperator.LTE,
                        value="2026-06-18T00:00:00+00:00",
                    ),
                )
            ),
        )
    )

    assert [result.document_id for result in results] == ["chunk_inside_range"]


def test_local_numpy_vector_store_applies_security_classification_filter() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_vector_document(
                document_id="chunk_internal",
                vector=[1.0, 0.0, 0.0],
                metadata=build_metadata(security_classification="internal"),
            ),
            build_vector_document(
                document_id="chunk_restricted",
                vector=[0.9, 0.1, 0.0],
                metadata=build_metadata(security_classification="restricted"),
            ),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=VectorStoreFilter(
                conditions=(
                    MetadataFilter(
                        field_name="security_classification",
                        operator=VectorFilterOperator.EQ,
                        value="restricted",
                    ),
                )
            ),
        )
    )

    assert [result.document_id for result in results] == ["chunk_restricted"]


def test_local_numpy_vector_store_returns_empty_for_excluding_timestamp_range() -> None:
    store = LocalNumpyVectorStore(collection_name="project5_local")
    store.upsert(
        [
            build_vector_document(
                document_id="chunk_project1_streaming",
                vector=[1.0, 0.0, 0.0],
                metadata=build_metadata(
                    event_timestamp="2026-06-17T08:30:00+00:00",
                ),
            ),
        ]
    )

    results = store.search(
        VectorSearchRequest(
            query_vector=[1.0, 0.0, 0.0],
            top_k=5,
            filters=VectorStoreFilter(
                conditions=(
                    MetadataFilter(
                        field_name="event_timestamp",
                        operator=VectorFilterOperator.GTE,
                        value="2026-06-18T00:00:00+00:00",
                    ),
                )
            ),
        )
    )

    assert results == []
