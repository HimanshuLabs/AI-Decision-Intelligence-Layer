"""Tests for retrieval engine contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from math import nan

import pytest

from project5_ai.embeddings.deterministic import (
    DeterministicEmbeddingProvider,
    deterministic_text_embedding,
)
from project5_ai.retrieval.engine import RetrievalEngine
from project5_ai.retrieval.filters import RetrievalMetadataFilters
from project5_ai.retrieval.models import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievalStatus,
    RetrievalTrace,
    RetrievalValidationError,
    RetrievedChunk,
)
from project5_ai.vector_store.local_numpy import LocalNumpyVectorStore
from project5_ai.vector_store.models import VectorDocument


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
        "embedding_provider": "deterministic",
        "pipeline_run_id": "local_project1_adapter",
    }
    values.update(overrides)
    return values


def build_request(**overrides) -> RetrievalRequest:
    values = {
        "query": "show Real-time-personalization-pipeline streaming events",
        "top_k": 5,
        "filters": {"source_project": "project1"},
        "min_score": 0.2,
        "trace_id": "retrieval_trace_001",
        "requested_at": datetime(2026, 6, 18, 8, 0, tzinfo=UTC),
    }
    values.update(overrides)
    return RetrievalRequest(**values)


def build_chunk(**overrides) -> RetrievedChunk:
    values = {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "score": 0.492624702408,
        "rank": 1,
        "text": (
            "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
            "events_sample. "
            "User user_001 performed event product_view for product sku_001."
        ),
        "metadata": build_metadata(),
    }
    values.update(overrides)
    return RetrievedChunk(**values)


def build_trace(**overrides) -> RetrievalTrace:
    values = {
        "trace_id": "retrieval_trace_001",
        "query_embedding_provider": "deterministic",
        "query_embedding_model": "deterministic-hash-embedding",
        "query_embedding_model_version": "local-v001",
        "query_embedding_dimension": 64,
        "vector_backend": "local_numpy",
        "collection_name": "project5_local",
        "top_k_requested": 5,
        "filters": {"source_project": "project1"},
        "min_score": 0.2,
        "started_at": datetime(2026, 6, 18, 8, 0, tzinfo=UTC),
        "completed_at": datetime(2026, 6, 18, 8, 0, 0, 120000, tzinfo=UTC),
        "embedding_latency_ms": 4.5,
        "vector_search_latency_ms": 7.0,
        "total_latency_ms": 11.5,
    }
    values.update(overrides)
    return RetrievalTrace(**values)


def test_retrieval_status_values_are_explicit() -> None:
    assert RetrievalStatus.SUCCESS == "success"
    assert RetrievalStatus.EMPTY == "empty"
    assert RetrievalStatus.FAILED == "failed"


def test_retrieval_request_serializes_filters_and_trace_defaults() -> None:
    request = build_request()

    payload = request.to_dict()

    assert payload["query"] == "show Real-time-personalization-pipeline streaming events"
    assert payload["top_k"] == 5
    assert payload["filters"] == {"source_project": "project1"}
    assert payload["metadata_filters"] == {}
    assert payload["min_score"] == 0.2
    assert payload["include_vectors"] is False
    assert payload["trace_id"] == "retrieval_trace_001"
    assert payload["requested_at"] == "2026-06-18T08:00:00+00:00"


@pytest.mark.parametrize("top_k", (0, -1))
def test_retrieval_request_rejects_invalid_top_k(top_k: int) -> None:
    with pytest.raises(RetrievalValidationError, match="top_k must be greater than zero"):
        build_request(top_k=top_k)


def test_retrieval_request_rejects_empty_query() -> None:
    with pytest.raises(RetrievalValidationError, match="query must not be empty"):
        build_request(query="   ")


def test_retrieval_request_rejects_non_finite_min_score() -> None:
    with pytest.raises(RetrievalValidationError, match="min_score must be finite"):
        build_request(min_score=nan)


def test_retrieval_request_serializes_typed_metadata_filters() -> None:
    metadata_filters = RetrievalMetadataFilters(
        source_project="project4",
        source_system="project4_ml",
        source_entity="anomaly_predictions",
        domain_tags=("ml_anomalies",),
        event_timestamp_start=datetime(2026, 6, 1, tzinfo=UTC),
        event_timestamp_end=datetime(2026, 6, 18, tzinfo=UTC),
        schema_version="feature_schema_v001",
        security_classification="internal",
    )
    request = build_request(
        filters={},
        metadata_filters=metadata_filters,
    )

    payload = request.to_dict()

    assert payload["filters"] == {}
    assert payload["metadata_filters"] == {
        "source_project": "project4",
        "source_system": "project4_ml",
        "source_entity": "anomaly_predictions",
        "domain_tags": ["ml_anomalies"],
        "event_timestamp_start": "2026-06-01T00:00:00+00:00",
        "event_timestamp_end": "2026-06-18T00:00:00+00:00",
        "schema_version": "feature_schema_v001",
        "security_classification": "internal",
    }


def test_retrieval_request_rejects_invalid_metadata_filter_type() -> None:
    with pytest.raises(
        RetrievalValidationError,
        match="metadata_filters must be a RetrievalMetadataFilters instance",
    ):
        build_request(metadata_filters={"source_project": "project1"})


def test_retrieved_chunk_preserves_score_text_metadata_and_citation() -> None:
    chunk = build_chunk()

    payload = chunk.to_dict()
    citation = chunk.citation

    assert payload["document_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert payload["rank"] == 1
    assert payload["score"] == 0.492624702408
    assert payload["text"].startswith("Real-time-personalization-pipeline streaming event record")
    assert payload["metadata"]["source_record_id"] == "evt_sample_001"
    assert citation.source_project == "project1"
    assert citation.source_entity == "events_sample"
    assert citation.source_record_id == "evt_sample_001"
    assert citation.citation_key == "project1.events_sample:evt_sample_001#498f2e7bda2d"


def test_retrieved_chunk_rejects_missing_required_metadata() -> None:
    metadata = build_metadata()
    del metadata["source_project"]

    with pytest.raises(
        RetrievalValidationError,
        match="metadata missing required fields: source_project",
    ):
        build_chunk(metadata=metadata)


def test_retrieval_trace_tracks_latency_and_serializes() -> None:
    trace = build_trace()

    payload = trace.to_dict()

    assert payload["trace_id"] == "retrieval_trace_001"
    assert payload["query_embedding_provider"] == "deterministic"
    assert payload["query_embedding_model"] == "deterministic-hash-embedding"
    assert payload["query_embedding_model_version"] == "local-v001"
    assert payload["query_embedding_dimension"] == 64
    assert payload["vector_backend"] == "local_numpy"
    assert payload["collection_name"] == "project5_local"
    assert payload["top_k_requested"] == 5
    assert payload["filters"] == {"source_project": "project1"}
    assert payload["metadata_filters"] == {}
    assert payload["min_score"] == 0.2
    assert payload["embedding_latency_ms"] == 4.5
    assert payload["vector_search_latency_ms"] == 7.0
    assert payload["total_latency_ms"] == 11.5


def test_retrieval_trace_rejects_negative_latency() -> None:
    with pytest.raises(
        RetrievalValidationError,
        match="total_latency_ms must not be negative",
    ):
        build_trace(total_latency_ms=-1.0)


def test_retrieval_response_exposes_evidence_and_citations() -> None:
    response = RetrievalResponse(
        request=build_request(),
        status=RetrievalStatus.SUCCESS,
        chunks=[build_chunk()],
        trace=build_trace(),
    )

    payload = response.to_dict()

    assert response.result_count == 1
    assert response.has_evidence is True
    assert len(response.citations) == 1
    assert payload["status"] == "success"
    assert payload["result_count"] == 1
    assert payload["has_evidence"] is True
    assert payload["citations"][0]["source_project"] == "project1"


def test_empty_retrieval_response_has_no_evidence() -> None:
    response = RetrievalResponse(
        request=build_request(),
        status=RetrievalStatus.EMPTY,
        chunks=[],
        trace=build_trace(),
    )

    assert response.result_count == 0
    assert response.has_evidence is False
    assert response.citations == ()
    assert response.to_dict()["chunks"] == []


def test_retrieval_response_rejects_success_without_chunks() -> None:
    with pytest.raises(
        RetrievalValidationError,
        match="success retrieval response must include chunks",
    ):
        RetrievalResponse(
            request=build_request(),
            status=RetrievalStatus.SUCCESS,
            chunks=[],
            trace=build_trace(),
        )


def test_retrieval_response_is_immutable() -> None:
    response = RetrievalResponse(
        request=build_request(),
        status=RetrievalStatus.SUCCESS,
        chunks=[build_chunk()],
        trace=build_trace(),
    )

    with pytest.raises(FrozenInstanceError):
        response.status = RetrievalStatus.EMPTY  # type: ignore[misc]



def build_engine() -> RetrievalEngine:
    provider = DeterministicEmbeddingProvider()
    store = LocalNumpyVectorStore(collection_name="project5_local")

    query = "show Real-time-personalization-pipeline streaming events"
    exact_vector = deterministic_text_embedding(query, dimension=provider.dimension)
    related_vector = deterministic_text_embedding(
        "Real-time-personalization-pipeline user clicked product event",
        dimension=provider.dimension,
    )
    unrelated_vector = deterministic_text_embedding(
        "ML-Pipeline-Anomaly-Detection anomaly prediction drift report",
        dimension=provider.dimension,
    )

    store.upsert(
        [
            VectorDocument(
                document_id="chunk_project1_exact",
                vector=exact_vector,
                text="Real-time-personalization-pipeline streaming event exact evidence.",
                metadata=build_metadata(source_record_id="evt_exact"),
            ),
            VectorDocument(
                document_id="chunk_project1_related",
                vector=related_vector,
                text="Real-time-personalization-pipeline streaming event related evidence.",
                metadata=build_metadata(source_record_id="evt_related"),
            ),
            VectorDocument(
                document_id="chunk_project4_unrelated",
                vector=unrelated_vector,
                text="ML-Pipeline-Anomaly-Detection anomaly evidence.",
                metadata=build_metadata(
                    source_project="project4",
                    source_entity="anomaly_predictions",
                    source_record_id="prediction_001",
                    domain_tag="ml_anomalies",
                ),
            ),
        ]
    )

    return RetrievalEngine(
        embedding_provider=provider,
        vector_store=store,
    )


def test_retrieval_engine_embeds_query_and_returns_ranked_evidence() -> None:
    engine = build_engine()
    request = RetrievalRequest(
        query="show Real-time-personalization-pipeline streaming events",
        top_k=2,
        filters={"source_project": "project1"},
        trace_id="retrieval_engine_trace_001",
        requested_at=datetime(2026, 6, 18, 8, 30, tzinfo=UTC),
    )

    response = engine.retrieve(request)

    assert response.status is RetrievalStatus.SUCCESS
    assert response.result_count == 2
    assert response.has_evidence is True
    assert [chunk.rank for chunk in response.chunks] == [1, 2]
    assert response.chunks[0].document_id == "chunk_project1_exact"
    assert response.chunks[0].score == pytest.approx(1.0)
    assert response.chunks[0].metadata["source_project"] == "project1"
    assert response.citations[0].source_record_id == "evt_exact"

    trace = response.trace
    assert trace.trace_id == "retrieval_engine_trace_001"
    assert trace.query_embedding_provider == "deterministic"
    assert trace.query_embedding_model == "deterministic-hash-embedding"
    assert trace.query_embedding_model_version == "local-v001"
    assert trace.query_embedding_dimension == 64
    assert trace.vector_backend == "local_numpy"
    assert trace.collection_name == "project5_local"
    assert trace.top_k_requested == 2
    assert trace.filters == {"source_project": "project1"}
    assert trace.embedding_latency_ms is not None
    assert trace.embedding_latency_ms >= 0
    assert trace.vector_search_latency_ms is not None
    assert trace.vector_search_latency_ms >= 0
    assert trace.total_latency_ms is not None
    assert trace.total_latency_ms >= 0
    assert trace.completed_at is not None


def test_retrieval_engine_applies_min_score_after_vector_search() -> None:
    engine = build_engine()
    request = RetrievalRequest(
        query="show Real-time-personalization-pipeline streaming events",
        top_k=5,
        filters={"source_project": "project1"},
        min_score=0.999,
        trace_id="retrieval_engine_trace_002",
        requested_at=datetime(2026, 6, 18, 8, 31, tzinfo=UTC),
    )

    response = engine.retrieve(request)

    assert response.status is RetrievalStatus.SUCCESS
    assert response.result_count == 1
    assert response.chunks[0].document_id == "chunk_project1_exact"
    assert response.trace.min_score == 0.999


def test_retrieval_engine_returns_empty_response_when_filters_match_nothing() -> None:
    engine = build_engine()
    request = RetrievalRequest(
        query="show Real-time-personalization-pipeline streaming events",
        top_k=5,
        filters={"source_project": "project2"},
        trace_id="retrieval_engine_trace_003",
        requested_at=datetime(2026, 6, 18, 8, 32, tzinfo=UTC),
    )

    response = engine.retrieve(request)

    assert response.status is RetrievalStatus.EMPTY
    assert response.result_count == 0
    assert response.has_evidence is False
    assert response.chunks == ()
    assert response.citations == ()
    assert response.trace.vector_backend == "local_numpy"


def test_retrieval_engine_applies_typed_metadata_filters() -> None:
    engine = build_engine()
    request = RetrievalRequest(
        query="ML-Pipeline-Anomaly-Detection anomaly prediction drift report",
        top_k=5,
        filters={},
        metadata_filters=RetrievalMetadataFilters(
            source_project="project4",
            source_entity="anomaly_predictions",
        ),
        trace_id="retrieval_engine_trace_005",
        requested_at=datetime(2026, 6, 18, 8, 34, tzinfo=UTC),
    )

    response = engine.retrieve(request)

    assert response.status is RetrievalStatus.SUCCESS
    assert response.result_count == 1
    assert response.chunks[0].document_id == "chunk_project4_unrelated"
    assert response.chunks[0].metadata["source_project"] == "project4"
    assert response.chunks[0].metadata["source_entity"] == "anomaly_predictions"
    assert response.trace.filters == {
        "metadata_filters": {
            "source_project": "project4",
            "source_entity": "anomaly_predictions",
        }
    }


def test_retrieval_engine_skips_results_without_text() -> None:
    provider = DeterministicEmbeddingProvider()
    store = LocalNumpyVectorStore(collection_name="project5_local")
    query = "show Real-time-personalization-pipeline streaming events"

    store.upsert(
        [
            VectorDocument(
                document_id="chunk_missing_text",
                vector=deterministic_text_embedding(query, dimension=provider.dimension),
                text=None,
                metadata=build_metadata(source_record_id="evt_missing_text"),
            )
        ]
    )

    engine = RetrievalEngine(
        embedding_provider=provider,
        vector_store=store,
    )
    request = RetrievalRequest(
        query=query,
        top_k=5,
        trace_id="retrieval_engine_trace_004",
        requested_at=datetime(2026, 6, 18, 8, 33, tzinfo=UTC),
    )

    response = engine.retrieve(request)

    assert response.status is RetrievalStatus.EMPTY
    assert response.result_count == 0
