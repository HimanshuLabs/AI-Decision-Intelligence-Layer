"""Vector store contracts for indexing and semantic retrieval."""

from project5_ai.vector_store.base import VectorStore
from project5_ai.vector_store.models import (
    MetadataFilter,
    VectorDeleteResult,
    VectorDistanceMetric,
    VectorDocument,
    VectorFilterOperator,
    VectorSearchRequest,
    VectorSearchResult,
    VectorStoreFilter,
    VectorStoreHealth,
    VectorStoreSnapshotStatus,
    VectorStoreStatus,
    VectorUpsertResult,
)

__all__ = [
    "MetadataFilter",
    "VectorDeleteResult",
    "VectorDistanceMetric",
    "VectorDocument",
    "VectorFilterOperator",
    "VectorSearchRequest",
    "VectorSearchResult",
    "VectorStore",
    "VectorStoreFilter",
    "VectorStoreHealth",
    "VectorStoreSnapshotStatus",
    "VectorStoreStatus",
    "VectorUpsertResult",
]
