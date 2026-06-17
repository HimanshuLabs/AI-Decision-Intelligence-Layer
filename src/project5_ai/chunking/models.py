"""Chunk models for validated RAG documents.

Chunks are the retrieval units that sit between validated documents and future
embedding/vector indexing. They preserve source lineage back to the original
record and parent generated document.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class ChunkingStrategy(StrEnum):
    """Supported chunking strategies."""

    WORD_OVERLAP = "word_overlap"


def current_utc_timestamp() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _require_timezone_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


def _require_non_negative(value: int, field_name: str) -> int:
    if value < 0:
        raise ValueError(f"{field_name} must be greater than or equal to 0.")
    return value


def _require_positive(value: int, field_name: str) -> int:
    if value <= 0:
        raise ValueError(f"{field_name} must be greater than 0.")
    return value


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, StrEnum):
        return value.value
    return str(value)


def count_words(text: str) -> int:
    """Return a simple deterministic whitespace word count."""
    return len(text.split())


@dataclass(frozen=True, slots=True)
class RagChunkMetadata:
    """Lineage, governance, and chunking metadata for one RAG chunk."""

    parent_document_id: str
    parent_document_hash: str
    source_id: str
    source_project: str
    source_system: str
    source_entity: str
    source_record_id: str
    domain_tag: str
    schema_version: str
    source_document_hash: str
    event_timestamp: datetime | None
    ingestion_timestamp: datetime
    chunk_index: int
    chunk_count: int
    pipeline_run_id: str | None = None
    chunking_strategy: ChunkingStrategy = ChunkingStrategy.WORD_OVERLAP
    chunk_size_words: int = 500
    chunk_overlap_words: int = 50
    security_classification: str = "internal"
    embedding_model: str = "not_embedded"
    embedding_model_version: str = "not_embedded"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "parent_document_id",
            _require_non_empty(self.parent_document_id, "parent_document_id"),
        )
        object.__setattr__(
            self,
            "parent_document_hash",
            _require_non_empty(self.parent_document_hash, "parent_document_hash"),
        )
        object.__setattr__(self, "source_id", _require_non_empty(self.source_id, "source_id"))
        object.__setattr__(
            self,
            "source_project",
            _require_non_empty(self.source_project, "source_project"),
        )
        object.__setattr__(
            self,
            "source_system",
            _require_non_empty(self.source_system, "source_system"),
        )
        object.__setattr__(
            self,
            "source_entity",
            _require_non_empty(self.source_entity, "source_entity"),
        )
        object.__setattr__(
            self,
            "source_record_id",
            _require_non_empty(self.source_record_id, "source_record_id"),
        )
        object.__setattr__(self, "domain_tag", _require_non_empty(self.domain_tag, "domain_tag"))
        object.__setattr__(
            self,
            "schema_version",
            _require_non_empty(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "source_document_hash",
            _require_non_empty(self.source_document_hash, "source_document_hash"),
        )
        object.__setattr__(
            self,
            "chunk_index",
            _require_non_negative(self.chunk_index, "chunk_index"),
        )
        object.__setattr__(
            self,
            "chunk_count",
            _require_positive(self.chunk_count, "chunk_count"),
        )
        object.__setattr__(
            self,
            "chunk_size_words",
            _require_positive(self.chunk_size_words, "chunk_size_words"),
        )
        object.__setattr__(
            self,
            "chunk_overlap_words",
            _require_non_negative(self.chunk_overlap_words, "chunk_overlap_words"),
        )
        object.__setattr__(
            self,
            "security_classification",
            _require_non_empty(
                self.security_classification,
                "security_classification",
            ),
        )
        object.__setattr__(
            self,
            "embedding_model",
            _require_non_empty(self.embedding_model, "embedding_model"),
        )
        object.__setattr__(
            self,
            "embedding_model_version",
            _require_non_empty(
                self.embedding_model_version,
                "embedding_model_version",
            ),
        )
        object.__setattr__(
            self,
            "chunking_strategy",
            ChunkingStrategy(self.chunking_strategy),
        )
        object.__setattr__(self, "extra", dict(self.extra))

        if self.chunk_index >= self.chunk_count:
            raise ValueError("chunk_index must be less than chunk_count.")

        if self.chunk_overlap_words >= self.chunk_size_words:
            raise ValueError("chunk_overlap_words must be less than chunk_size_words.")

        if self.event_timestamp is not None:
            object.__setattr__(
                self,
                "event_timestamp",
                _require_timezone_aware(self.event_timestamp, "event_timestamp"),
            )

        object.__setattr__(
            self,
            "ingestion_timestamp",
            _require_timezone_aware(self.ingestion_timestamp, "ingestion_timestamp"),
        )

        if self.pipeline_run_id is not None:
            object.__setattr__(
                self,
                "pipeline_run_id",
                _require_non_empty(self.pipeline_run_id, "pipeline_run_id"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return chunk metadata as a JSON-serializable dictionary."""
        return {
            "parent_document_id": self.parent_document_id,
            "parent_document_hash": self.parent_document_hash,
            "source_id": self.source_id,
            "source_project": self.source_project,
            "source_system": self.source_system,
            "source_entity": self.source_entity,
            "source_record_id": self.source_record_id,
            "domain_tag": self.domain_tag,
            "schema_version": self.schema_version,
            "source_document_hash": self.source_document_hash,
            "event_timestamp": (
                self.event_timestamp.isoformat()
                if self.event_timestamp is not None
                else None
            ),
            "ingestion_timestamp": self.ingestion_timestamp.isoformat(),
            "pipeline_run_id": self.pipeline_run_id,
            "chunk_index": self.chunk_index,
            "chunk_count": self.chunk_count,
            "chunking_strategy": self.chunking_strategy.value,
            "chunk_size_words": self.chunk_size_words,
            "chunk_overlap_words": self.chunk_overlap_words,
            "security_classification": self.security_classification,
            "embedding_model": self.embedding_model,
            "embedding_model_version": self.embedding_model_version,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True, slots=True)
class RagChunk:
    """Retrieval-ready text chunk derived from a validated RAG document."""

    chunk_id: str
    text: str
    metadata: RagChunkMetadata
    created_at: datetime = field(default_factory=current_utc_timestamp)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "chunk_id",
            _require_non_empty(self.chunk_id, "chunk_id"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(
            self,
            "created_at",
            _require_timezone_aware(self.created_at, "created_at"),
        )

        if self.word_count > self.metadata.chunk_size_words:
            raise ValueError("chunk text exceeds configured chunk_size_words.")

    @property
    def word_count(self) -> int:
        """Return deterministic word count for the chunk text."""
        return count_words(self.text)

    @property
    def chunk_hash(self) -> str:
        """Return deterministic SHA-256 hash for the chunk payload."""
        payload = {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "metadata": self.metadata.to_dict(),
            "word_count": self.word_count,
        }
        serialized = json.dumps(
            payload,
            default=_json_default,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return chunk as a JSON-serializable dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "chunk_hash": self.chunk_hash,
            "text": self.text,
            "word_count": self.word_count,
            "created_at": self.created_at.isoformat(),
            "metadata": self.metadata.to_dict(),
        }
