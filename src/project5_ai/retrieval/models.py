"""Retrieval request, result, citation, and trace models.

These contracts sit above embeddings and vector search. They do not call an
LLM. Retrieval remains the evidence-producing layer for later answer generation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from project5_ai.retrieval.filters import RetrievalMetadataFilters
from project5_ai.vector_store.models import REQUIRED_VECTOR_METADATA_FIELDS


class RetrievalValidationError(ValueError):
    """Raised when retrieval inputs or outputs fail validation."""


class RetrievalStatus(StrEnum):
    """Supported retrieval response states."""

    SUCCESS = "success"
    EMPTY = "empty"
    FAILED = "failed"


def current_utc_timestamp() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def new_trace_id() -> str:
    """Return a unique trace identifier for one retrieval execution."""
    return f"retrieval_{uuid4().hex}"


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise RetrievalValidationError(f"{field_name} must not be empty.")
    return normalized


def _require_positive_int(value: int, field_name: str) -> int:
    if value <= 0:
        raise RetrievalValidationError(f"{field_name} must be greater than zero.")
    return value


def _require_non_negative_int(value: int, field_name: str) -> int:
    if value < 0:
        raise RetrievalValidationError(f"{field_name} must not be negative.")
    return value


def _require_finite_score(value: float, field_name: str) -> float:
    score = float(value)
    if not math.isfinite(score):
        raise RetrievalValidationError(f"{field_name} must be finite.")
    return score


def _require_optional_latency(value: float | None, field_name: str) -> float | None:
    if value is None:
        return None

    latency = _require_finite_score(value, field_name)
    if latency < 0:
        raise RetrievalValidationError(f"{field_name} must not be negative.")
    return latency


def _require_timezone_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise RetrievalValidationError(f"{field_name} must be timezone-aware.")
    return value


def _normalize_mapping(value: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    try:
        return dict(value)
    except Exception as exc:
        raise RetrievalValidationError(f"{field_name} must be a mapping.") from exc


def _validate_required_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    normalized = _normalize_mapping(metadata, "metadata")
    missing_fields: list[str] = []

    for field_name in REQUIRED_VECTOR_METADATA_FIELDS:
        value = normalized.get(field_name)
        if value is None:
            missing_fields.append(field_name)
        elif isinstance(value, str) and not value.strip():
            missing_fields.append(field_name)

    if missing_fields:
        fields = ", ".join(sorted(missing_fields))
        raise RetrievalValidationError(f"metadata missing required fields: {fields}")

    return normalized


@dataclass(frozen=True, slots=True)
class RetrievalRequest:
    """Natural-language retrieval request before query embedding."""

    query: str
    top_k: int = 5
    filters: Mapping[str, Any] = field(default_factory=dict)
    metadata_filters: RetrievalMetadataFilters | None = None
    min_score: float | None = None
    include_vectors: bool = False
    trace_id: str = field(default_factory=new_trace_id)
    requested_at: datetime = field(default_factory=current_utc_timestamp)

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _require_non_empty(self.query, "query"))
        object.__setattr__(self, "top_k", _require_positive_int(self.top_k, "top_k"))
        object.__setattr__(self, "filters", _normalize_mapping(self.filters, "filters"))
        if self.metadata_filters is not None and not isinstance(
            self.metadata_filters,
            RetrievalMetadataFilters,
        ):
            raise RetrievalValidationError(
                "metadata_filters must be a RetrievalMetadataFilters instance."
            )
        object.__setattr__(
            self,
            "trace_id",
            _require_non_empty(self.trace_id, "trace_id"),
        )
        object.__setattr__(
            self,
            "requested_at",
            _require_timezone_aware(self.requested_at, "requested_at"),
        )

        if self.min_score is not None:
            object.__setattr__(
                self,
                "min_score",
                _require_finite_score(self.min_score, "min_score"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return request as a JSON-serializable dictionary."""
        return {
            "query": self.query,
            "top_k": self.top_k,
            "filters": dict(self.filters),
            "metadata_filters": (
                self.metadata_filters.to_trace_mapping()
                if self.metadata_filters is not None
                else {}
            ),
            "min_score": self.min_score,
            "include_vectors": self.include_vectors,
            "trace_id": self.trace_id,
            "requested_at": self.requested_at.isoformat(),
        }


@dataclass(frozen=True, slots=True)
class RetrievalSourceCitation:
    """Source citation extracted from one retrieved chunk."""

    document_id: str
    rank: int
    score: float
    source_project: str
    source_system: str
    source_entity: str
    source_record_id: str
    event_timestamp: str
    schema_version: str
    chunk_hash: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "rank", _require_positive_int(self.rank, "rank"))
        object.__setattr__(self, "score", _require_finite_score(self.score, "score"))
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
        object.__setattr__(
            self,
            "event_timestamp",
            _require_non_empty(str(self.event_timestamp), "event_timestamp"),
        )
        object.__setattr__(
            self,
            "schema_version",
            _require_non_empty(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "chunk_hash",
            _require_non_empty(self.chunk_hash, "chunk_hash"),
        )

    @property
    def citation_key(self) -> str:
        """Return a compact human-readable citation key."""
        return (
            f"{self.source_project}.{self.source_entity}:"
            f"{self.source_record_id}#{self.chunk_hash[:12]}"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return citation as a JSON-serializable dictionary."""
        return {
            "document_id": self.document_id,
            "rank": self.rank,
            "score": self.score,
            "source_project": self.source_project,
            "source_system": self.source_system,
            "source_entity": self.source_entity,
            "source_record_id": self.source_record_id,
            "event_timestamp": self.event_timestamp,
            "schema_version": self.schema_version,
            "chunk_hash": self.chunk_hash,
            "citation_key": self.citation_key,
        }


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """One scored chunk returned by retrieval."""

    document_id: str
    score: float
    text: str
    metadata: Mapping[str, Any]
    rank: int

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "score", _require_finite_score(self.score, "score"))
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "rank", _require_positive_int(self.rank, "rank"))
        object.__setattr__(
            self,
            "metadata",
            _validate_required_metadata(self.metadata),
        )

    @property
    def citation(self) -> RetrievalSourceCitation:
        """Return the source citation for this retrieved chunk."""
        return RetrievalSourceCitation(
            document_id=self.document_id,
            rank=self.rank,
            score=self.score,
            source_project=str(self.metadata["source_project"]),
            source_system=str(self.metadata["source_system"]),
            source_entity=str(self.metadata["source_entity"]),
            source_record_id=str(self.metadata["source_record_id"]),
            event_timestamp=str(self.metadata["event_timestamp"]),
            schema_version=str(self.metadata["schema_version"]),
            chunk_hash=str(self.metadata["chunk_hash"]),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return chunk as a JSON-serializable dictionary."""
        return {
            "document_id": self.document_id,
            "rank": self.rank,
            "score": self.score,
            "text": self.text,
            "metadata": dict(self.metadata),
            "citation": self.citation.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class RetrievalTrace:
    """Operational trace for one retrieval execution."""

    trace_id: str
    query_embedding_provider: str
    query_embedding_model: str
    query_embedding_model_version: str
    query_embedding_dimension: int
    vector_backend: str
    collection_name: str
    top_k_requested: int
    filters: Mapping[str, Any] = field(default_factory=dict)
    metadata_filters: RetrievalMetadataFilters | None = None
    min_score: float | None = None
    started_at: datetime = field(default_factory=current_utc_timestamp)
    completed_at: datetime | None = None
    embedding_latency_ms: float | None = None
    vector_search_latency_ms: float | None = None
    total_latency_ms: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "trace_id", _require_non_empty(self.trace_id, "trace_id"))
        object.__setattr__(
            self,
            "query_embedding_provider",
            _require_non_empty(
                self.query_embedding_provider,
                "query_embedding_provider",
            ),
        )
        object.__setattr__(
            self,
            "query_embedding_model",
            _require_non_empty(self.query_embedding_model, "query_embedding_model"),
        )
        object.__setattr__(
            self,
            "query_embedding_model_version",
            _require_non_empty(
                self.query_embedding_model_version,
                "query_embedding_model_version",
            ),
        )
        object.__setattr__(
            self,
            "query_embedding_dimension",
            _require_positive_int(
                self.query_embedding_dimension,
                "query_embedding_dimension",
            ),
        )
        object.__setattr__(
            self,
            "vector_backend",
            _require_non_empty(self.vector_backend, "vector_backend"),
        )
        object.__setattr__(
            self,
            "collection_name",
            _require_non_empty(self.collection_name, "collection_name"),
        )
        object.__setattr__(
            self,
            "top_k_requested",
            _require_positive_int(self.top_k_requested, "top_k_requested"),
        )
        object.__setattr__(self, "filters", _normalize_mapping(self.filters, "filters"))
        object.__setattr__(
            self,
            "started_at",
            _require_timezone_aware(self.started_at, "started_at"),
        )

        if self.completed_at is not None:
            object.__setattr__(
                self,
                "completed_at",
                _require_timezone_aware(self.completed_at, "completed_at"),
            )

        if self.min_score is not None:
            object.__setattr__(
                self,
                "min_score",
                _require_finite_score(self.min_score, "min_score"),
            )

        object.__setattr__(
            self,
            "embedding_latency_ms",
            _require_optional_latency(
                self.embedding_latency_ms,
                "embedding_latency_ms",
            ),
        )
        object.__setattr__(
            self,
            "vector_search_latency_ms",
            _require_optional_latency(
                self.vector_search_latency_ms,
                "vector_search_latency_ms",
            ),
        )
        object.__setattr__(
            self,
            "total_latency_ms",
            _require_optional_latency(self.total_latency_ms, "total_latency_ms"),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return trace as a JSON-serializable dictionary."""
        return {
            "trace_id": self.trace_id,
            "query_embedding_provider": self.query_embedding_provider,
            "query_embedding_model": self.query_embedding_model,
            "query_embedding_model_version": self.query_embedding_model_version,
            "query_embedding_dimension": self.query_embedding_dimension,
            "vector_backend": self.vector_backend,
            "collection_name": self.collection_name,
            "top_k_requested": self.top_k_requested,
            "filters": dict(self.filters),
            "metadata_filters": (
                self.metadata_filters.to_trace_mapping()
                if self.metadata_filters is not None
                else {}
            ),
            "min_score": self.min_score,
            "started_at": self.started_at.isoformat(),
            "completed_at": (
                self.completed_at.isoformat()
                if self.completed_at is not None
                else None
            ),
            "embedding_latency_ms": self.embedding_latency_ms,
            "vector_search_latency_ms": self.vector_search_latency_ms,
            "total_latency_ms": self.total_latency_ms,
        }


@dataclass(frozen=True, slots=True)
class RetrievalResponse:
    """Complete retrieval response returned by the retrieval engine."""

    request: RetrievalRequest
    status: RetrievalStatus
    chunks: Sequence[RetrievedChunk]
    trace: RetrievalTrace

    def __post_init__(self) -> None:
        chunks = tuple(self.chunks)
        object.__setattr__(self, "chunks", chunks)

        if self.status is RetrievalStatus.SUCCESS and not chunks:
            raise RetrievalValidationError("success retrieval response must include chunks.")

        if self.status is RetrievalStatus.EMPTY and chunks:
            raise RetrievalValidationError("empty retrieval response must not include chunks.")

    @property
    def result_count(self) -> int:
        """Return number of retrieved chunks."""
        return len(self.chunks)

    @property
    def has_evidence(self) -> bool:
        """Return whether retrieval produced usable evidence."""
        return bool(self.chunks)

    @property
    def citations(self) -> tuple[RetrievalSourceCitation, ...]:
        """Return citations for all retrieved chunks."""
        return tuple(chunk.citation for chunk in self.chunks)

    def to_dict(self) -> dict[str, Any]:
        """Return response as a JSON-serializable dictionary."""
        return {
            "request": self.request.to_dict(),
            "status": self.status.value,
            "result_count": self.result_count,
            "has_evidence": self.has_evidence,
            "chunks": [chunk.to_dict() for chunk in self.chunks],
            "citations": [citation.to_dict() for citation in self.citations],
            "trace": self.trace.to_dict(),
        }
