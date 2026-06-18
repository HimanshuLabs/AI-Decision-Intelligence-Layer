"""Vector store contracts for indexing and semantic retrieval."""

from project5_ai.vector_store.base import VectorStore
from project5_ai.vector_store.local_numpy import LocalNumpyVectorStore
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
    "LocalNumpyVectorStore",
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
