"""Vector store abstract interface.

Retrieval and indexing code should depend on this interface instead of a
specific backend such as FAISS, Chroma, pgvector, Pinecone, or Milvus.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from project5_ai.vector_store.models import (
    VectorDeleteResult,
    VectorDocument,
    VectorSearchRequest,
    VectorSearchResult,
    VectorStoreHealth,
    VectorStoreSnapshotStatus,
    VectorUpsertResult,
)


class VectorStore(ABC):
    """Abstract contract for vector indexing and semantic search backends."""

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Return the backend implementation name."""

    @property
    @abstractmethod
    def collection_name(self) -> str:
        """Return the logical vector collection/index name."""

    @abstractmethod
    def upsert(self, documents: Sequence[VectorDocument]) -> VectorUpsertResult:
        """Insert or replace vector documents in the backend."""

    @abstractmethod
    def search(self, request: VectorSearchRequest) -> Sequence[VectorSearchResult]:
        """Search the backend for nearest vector matches."""

    @abstractmethod
    def delete(self, document_ids: Sequence[str]) -> VectorDeleteResult:
        """Delete vector documents by ID."""

    @abstractmethod
    def snapshot_status(self) -> VectorStoreSnapshotStatus:
        """Return current collection/index status."""

    @abstractmethod
    def health_check(self) -> VectorStoreHealth:
        """Return backend health status."""
