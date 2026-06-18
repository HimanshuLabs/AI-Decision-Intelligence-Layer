"""Local NumPy vector store backend.

This backend is intentionally small, inspectable, and local-first. It provides
exact cosine search over an in-memory collection and is designed as the first
concrete adapter behind the VectorStore interface.

It is not a distributed vector database. It is a deterministic development and
CI-friendly backend for validating Project 5 retrieval behavior before adding
heavier stores such as FAISS, Chroma, pgvector, Milvus, or Pinecone.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

import numpy as np

from project5_ai.vector_store.base import VectorStore
from project5_ai.vector_store.models import (
    MetadataFilter,
    VectorDeleteResult,
    VectorDistanceMetric,
    VectorDocument,
    VectorFilterOperator,
    VectorSearchRequest,
    VectorSearchResult,
    VectorStoreHealth,
    VectorStoreSnapshotStatus,
    VectorStoreStatus,
    VectorUpsertResult,
)


def _current_utc_timestamp() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


class LocalNumpyVectorStore(VectorStore):
    """In-memory NumPy-backed vector store using exact cosine search."""

    def __init__(self, collection_name: str) -> None:
        self._collection_name = _require_non_empty(collection_name, "collection_name")
        self._documents: dict[str, VectorDocument] = {}
        self._last_updated_at: datetime | None = None

    @property
    def backend_name(self) -> str:
        """Return the backend implementation name."""
        return "local_numpy"

    @property
    def collection_name(self) -> str:
        """Return the logical vector collection/index name."""
        return self._collection_name

    def upsert(self, documents: Sequence[VectorDocument]) -> VectorUpsertResult:
        """Insert or replace vector documents in the local collection."""
        incoming_documents = list(documents)
        current_dimension = self._current_dimension()
        expected_dimension = current_dimension

        for document in incoming_documents:
            if expected_dimension is None:
                expected_dimension = document.dimension

            if document.dimension != expected_dimension:
                raise ValueError(
                    "document vector dimension does not match collection dimension: "
                    f"expected {expected_dimension}, got {document.dimension}"
                )

        for document in incoming_documents:
            self._documents[document.document_id] = document

        if incoming_documents:
            self._last_updated_at = _current_utc_timestamp()

        return VectorUpsertResult(
            requested_count=len(incoming_documents),
            upserted_count=len(incoming_documents),
        )

    def search(self, request: VectorSearchRequest) -> list[VectorSearchResult]:
        """Return nearest vector matches ordered by descending cosine score."""
        if request.metric is not VectorDistanceMetric.COSINE:
            raise ValueError("only cosine search is supported by LocalNumpyVectorStore.")

        current_dimension = self._current_dimension()
        if current_dimension is None:
            return []

        query_dimension = len(request.query_vector)
        if query_dimension != current_dimension:
            raise ValueError(
                "query vector dimension does not match collection dimension: "
                f"expected {current_dimension}, got {query_dimension}"
            )

        candidates = [
            document
            for document in self._documents.values()
            if _document_matches_filters(document, request.filters.conditions)
        ]

        if not candidates:
            return []

        query_vector = np.asarray(request.query_vector, dtype=np.float64)
        query_norm = float(np.linalg.norm(query_vector))
        if query_norm == 0.0:
            raise ValueError("query vector norm must be greater than zero for cosine search.")

        candidate_vectors = np.asarray(
            [document.vector for document in candidates],
            dtype=np.float64,
        )
        candidate_norms = np.linalg.norm(candidate_vectors, axis=1)

        scores = np.zeros(len(candidates), dtype=np.float64)
        non_zero_mask = candidate_norms > 0.0
        scores[non_zero_mask] = (
            candidate_vectors[non_zero_mask] @ query_vector
        ) / (candidate_norms[non_zero_mask] * query_norm)

        ranked_indexes = sorted(
            range(len(candidates)),
            key=lambda index: (-float(scores[index]), candidates[index].document_id),
        )[: request.top_k]

        return [
            VectorSearchResult(
                document_id=candidates[index].document_id,
                score=float(scores[index]),
                metadata=candidates[index].metadata,
                text=candidates[index].text,
                vector=candidates[index].vector if request.include_vectors else None,
            )
            for index in ranked_indexes
        ]

    def delete(self, document_ids: Sequence[str]) -> VectorDeleteResult:
        """Delete vector documents by ID."""
        requested_ids = list(document_ids)
        deleted_count = 0
        missing_count = 0

        for document_id in requested_ids:
            if document_id in self._documents:
                del self._documents[document_id]
                deleted_count += 1
            else:
                missing_count += 1

        if deleted_count:
            self._last_updated_at = _current_utc_timestamp()

        return VectorDeleteResult(
            requested_count=len(requested_ids),
            deleted_count=deleted_count,
            missing_count=missing_count,
        )

    def snapshot_status(self) -> VectorStoreSnapshotStatus:
        """Return current local collection/index status."""
        return VectorStoreSnapshotStatus(
            collection_name=self.collection_name,
            vector_count=len(self._documents),
            dimension=self._current_dimension(),
            last_updated_at=self._last_updated_at,
            metadata={
                "backend_name": self.backend_name,
                "storage": "in_memory",
            },
        )

    def health_check(self) -> VectorStoreHealth:
        """Return backend health status."""
        return VectorStoreHealth(
            backend_name=self.backend_name,
            collection_name=self.collection_name,
            status=VectorStoreStatus.AVAILABLE,
            message="local NumPy vector store available",
            details={
                "vector_count": len(self._documents),
                "dimension": self._current_dimension(),
                "storage": "in_memory",
            },
        )

    def _current_dimension(self) -> int | None:
        if not self._documents:
            return None

        first_document = next(iter(self._documents.values()))
        return first_document.dimension


def _document_matches_filters(
    document: VectorDocument,
    conditions: Sequence[MetadataFilter],
) -> bool:
    return all(
        _metadata_condition_matches(document.metadata, condition)
        for condition in conditions
    )


def _metadata_condition_matches(
    metadata: Mapping[str, Any],
    condition: MetadataFilter,
) -> bool:
    actual_value = metadata.get(condition.field_name)
    expected_value = condition.value
    operator = condition.operator

    if operator is VectorFilterOperator.EQ:
        return actual_value == expected_value

    if operator is VectorFilterOperator.NE:
        return actual_value != expected_value

    if operator is VectorFilterOperator.IN:
        return actual_value in expected_value

    if operator is VectorFilterOperator.NOT_IN:
        return actual_value not in expected_value

    if actual_value is None:
        return False

    if operator is VectorFilterOperator.GT:
        return actual_value > expected_value

    if operator is VectorFilterOperator.GTE:
        return actual_value >= expected_value

    if operator is VectorFilterOperator.LT:
        return actual_value < expected_value

    if operator is VectorFilterOperator.LTE:
        return actual_value <= expected_value

    raise ValueError(f"unsupported metadata filter operator: {operator}")
