"""Retrieval engine implementation.

The engine embeds the user query, searches a vector store, applies retrieval
thresholds, and returns evidence chunks with trace metadata.

It does not call an LLM. Retrieval remains the source of truth.
"""

from __future__ import annotations

from datetime import UTC, datetime
from time import perf_counter
from typing import Any

from project5_ai.embeddings.base import EmbeddingProvider
from project5_ai.embeddings.models import EmbeddingRequest
from project5_ai.retrieval.models import (
    RetrievalRequest,
    RetrievalResponse,
    RetrievalStatus,
    RetrievalTrace,
    RetrievedChunk,
)
from project5_ai.vector_store.base import VectorStore
from project5_ai.vector_store.models import VectorSearchRequest, VectorStoreFilter


def current_utc_timestamp() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def elapsed_ms(started_at: float) -> float:
    """Return elapsed monotonic time in milliseconds."""
    return round((perf_counter() - started_at) * 1000.0, 6)


def build_vector_store_filter(request: RetrievalRequest) -> VectorStoreFilter:
    """Build the effective vector-store filter for a retrieval request."""
    generic_filter = VectorStoreFilter.from_mapping(request.filters)

    if request.metadata_filters is None:
        return generic_filter

    typed_filter = request.metadata_filters.to_vector_store_filter()
    return VectorStoreFilter(
        conditions=(*generic_filter.conditions, *typed_filter.conditions),
    )


def build_trace_filters(request: RetrievalRequest) -> dict[str, Any]:
    """Build JSON-serializable filter details for traces and logs."""
    trace_filters: dict[str, Any] = dict(request.filters)

    if request.metadata_filters is not None:
        typed_filters = request.metadata_filters.to_trace_mapping()
        if typed_filters:
            trace_filters["metadata_filters"] = typed_filters

    return trace_filters


class RetrievalEngine:
    """Reusable retrieval engine for query embedding and vector search."""

    def __init__(
        self,
        *,
        embedding_provider: EmbeddingProvider,
        vector_store: VectorStore,
    ) -> None:
        self._embedding_provider = embedding_provider
        self._vector_store = vector_store

    @property
    def embedding_provider(self) -> EmbeddingProvider:
        """Return the configured query embedding provider."""
        return self._embedding_provider

    @property
    def vector_store(self) -> VectorStore:
        """Return the configured vector store."""
        return self._vector_store

    def retrieve(self, request: RetrievalRequest) -> RetrievalResponse:
        """Embed a query, search the vector store, and return evidence chunks."""
        started_at = current_utc_timestamp()
        total_start = perf_counter()

        trace_filters = build_trace_filters(request)
        vector_filter = build_vector_store_filter(request)

        embedding_start = perf_counter()
        query_embedding = self._embedding_provider.embed(
            EmbeddingRequest(
                input_id=request.trace_id,
                text=request.query,
                metadata={
                    "retrieval_trace_id": request.trace_id,
                    "retrieval_query": request.query,
                    "retrieval_filters": trace_filters,
                },
            )
        )
        embedding_latency_ms = elapsed_ms(embedding_start)

        vector_search_start = perf_counter()
        vector_results = self._vector_store.search(
            VectorSearchRequest(
                query_vector=query_embedding.vector,
                top_k=request.top_k,
                filters=vector_filter,
                include_vectors=request.include_vectors,
            )
        )
        vector_search_latency_ms = elapsed_ms(vector_search_start)

        chunks: list[RetrievedChunk] = []
        for result in vector_results:
            if request.min_score is not None and result.score < request.min_score:
                continue

            if result.text is None or not result.text.strip():
                continue

            chunks.append(
                RetrievedChunk(
                    document_id=result.document_id,
                    score=result.score,
                    text=result.text,
                    metadata=result.metadata,
                    rank=len(chunks) + 1,
                )
            )

        completed_at = current_utc_timestamp()
        total_latency_ms = elapsed_ms(total_start)

        trace = RetrievalTrace(
            trace_id=request.trace_id,
            query_embedding_provider=query_embedding.provider_name,
            query_embedding_model=query_embedding.model_name,
            query_embedding_model_version=query_embedding.model_version,
            query_embedding_dimension=query_embedding.dimension,
            vector_backend=self._vector_store.backend_name,
            collection_name=self._vector_store.collection_name,
            top_k_requested=request.top_k,
            filters=trace_filters,
            min_score=request.min_score,
            started_at=started_at,
            completed_at=completed_at,
            embedding_latency_ms=embedding_latency_ms,
            vector_search_latency_ms=vector_search_latency_ms,
            total_latency_ms=total_latency_ms,
        )

        return RetrievalResponse(
            request=request,
            status=RetrievalStatus.SUCCESS if chunks else RetrievalStatus.EMPTY,
            chunks=chunks,
            trace=trace,
        )
