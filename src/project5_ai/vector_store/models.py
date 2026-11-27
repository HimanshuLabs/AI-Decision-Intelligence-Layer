"""Vector store data models.

These contracts describe what retrieval/indexing code can exchange with a
vector backend without depending on FAISS, Chroma, pgvector, Pinecone, or any
other concrete storage implementation.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

REQUIRED_VECTOR_METADATA_FIELDS: tuple[str, ...] = (
    "source_project",
    "source_system",
    "source_entity",
    "source_record_id",
    "event_timestamp",
    "ingestion_timestamp",
    "schema_version",
    "source_document_hash",
    "chunk_hash",
    "embedding_model",
    "embedding_model_version",
    "domain_tag",
)


class VectorDistanceMetric(StrEnum):
    """Supported similarity/distance metrics for vector search."""

    COSINE = "cosine"
    DOT_PRODUCT = "dot_product"
    EUCLIDEAN = "euclidean"


class VectorFilterOperator(StrEnum):
    """Supported metadata filter operators."""

    EQ = "eq"
    NE = "ne"
    IN = "in"
    NOT_IN = "not_in"
    GT = "gt"
    GTE = "gte"
    LT = "lt"
    LTE = "lte"


RANGE_OPERATORS: frozenset[VectorFilterOperator] = frozenset(
    {
        VectorFilterOperator.GT,
        VectorFilterOperator.GTE,
        VectorFilterOperator.LT,
        VectorFilterOperator.LTE,
    }
)


def _aware_instant(value: Any) -> datetime | None:
    """Return a string as a timezone-aware datetime, or None when it is not one."""
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        return None
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None
    return parsed


def _range_compare(actual: Any, operator: VectorFilterOperator, expected: Any) -> bool:
    if operator is VectorFilterOperator.GT:
        return actual > expected
    if operator is VectorFilterOperator.GTE:
        return actual >= expected
    if operator is VectorFilterOperator.LT:
        return actual < expected
    return actual <= expected


def range_condition_holds(actual: Any, operator: VectorFilterOperator, expected: Any) -> bool:
    """Return whether a stored value satisfies a gt, gte, lt or lte condition.

    The rule:

    - A bound that is a string which datetime.fromisoformat parses is a time
      bound. It must carry a timezone offset; one without is refused with
      ValueError. It is compared with the stored value as instants, so
      "2026-11-26T17:00:00+05:30" and "2026-11-26T11:30:00+00:00" are the same
      bound, and a stored "Z" or a stored value without seconds compares by time.
    - Against a time bound, a stored value that is missing, not a string, not
      ISO-8601 or without an offset does not match. It is skipped, never an error.
    - Any other bound (a number, a string that is not ISO-8601) is compared as
      it is, and a missing stored value does not match.
    """
    if operator not in RANGE_OPERATORS:
        raise ValueError(f"not a range operator: {operator}")

    if isinstance(expected, str):
        try:
            bound = datetime.fromisoformat(expected)
        except ValueError:
            bound = None
        if bound is not None:
            if bound.tzinfo is None or bound.utcoffset() is None:
                raise ValueError("a time bound must include a timezone offset.")
            stored = _aware_instant(actual)
            if stored is None:
                return False
            return _range_compare(stored, operator, bound)

    if actual is None:
        return False
    return _range_compare(actual, operator, expected)


class VectorStoreStatus(StrEnum):
    """Health status for a vector store backend."""

    AVAILABLE = "available"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"


def current_utc_timestamp() -> datetime:
    """Return the current timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _normalize_vector(vector: Sequence[float], field_name: str) -> tuple[float, ...]:
    if not vector:
        raise ValueError(f"{field_name} must not be empty.")

    normalized: list[float] = []
    for index, value in enumerate(vector):
        if isinstance(value, bool):
            raise ValueError(f"{field_name}[{index}] must be numeric, not boolean.")

        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError(f"{field_name}[{index}] must be finite.")

        normalized.append(numeric_value)

    return tuple(normalized)


def _validate_required_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(metadata)
    missing_fields: list[str] = []

    for field_name in REQUIRED_VECTOR_METADATA_FIELDS:
        value = normalized.get(field_name)
        if value is None:
            missing_fields.append(field_name)
        elif isinstance(value, str) and not value.strip():
            missing_fields.append(field_name)

    if missing_fields:
        fields = ", ".join(sorted(missing_fields))
        raise ValueError(f"metadata missing required fields: {fields}")

    return normalized


@dataclass(frozen=True, slots=True)
class MetadataFilter:
    """Single metadata filter condition for vector search."""

    field_name: str
    operator: VectorFilterOperator
    value: Any

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "field_name",
            _require_non_empty(self.field_name, "field_name"),
        )

        if self.value is None:
            raise ValueError("filter value must not be None.")

        if self.operator in {VectorFilterOperator.IN, VectorFilterOperator.NOT_IN}:
            if isinstance(self.value, str) or not isinstance(self.value, Sequence):
                raise ValueError(
                    "filter value must be a non-empty sequence for in/not_in filters."
                )
            if not self.value:
                raise ValueError(
                    "filter value must be a non-empty sequence for in/not_in filters."
                )


@dataclass(frozen=True, slots=True)
class VectorStoreFilter:
    """Collection of metadata filters applied to vector search."""

    conditions: tuple[MetadataFilter, ...] = field(default_factory=tuple)

    @classmethod
    def from_mapping(cls, filters: Mapping[str, Any] | None) -> VectorStoreFilter:
        """Build equality filters from a simple field/value mapping."""
        if not filters:
            return cls()

        return cls(
            conditions=tuple(
                MetadataFilter(
                    field_name=field_name,
                    operator=VectorFilterOperator.EQ,
                    value=value,
                )
                for field_name, value in filters.items()
            )
        )


@dataclass(frozen=True, slots=True)
class VectorDocument:
    """Vector index entry with embedding, text, and lineage metadata."""

    document_id: str
    vector: Sequence[float]
    metadata: Mapping[str, Any]
    text: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "vector", _normalize_vector(self.vector, "vector"))
        object.__setattr__(
            self,
            "metadata",
            _validate_required_metadata(self.metadata),
        )

        if self.text is not None:
            object.__setattr__(self, "text", _require_non_empty(self.text, "text"))

    @property
    def dimension(self) -> int:
        """Return embedding vector dimension."""
        return len(self.vector)


@dataclass(frozen=True, slots=True)
class VectorSearchRequest:
    """Vector similarity search request."""

    query_vector: Sequence[float]
    top_k: int = 10
    filters: VectorStoreFilter = field(default_factory=VectorStoreFilter)
    metric: VectorDistanceMetric = VectorDistanceMetric.COSINE
    include_vectors: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "query_vector",
            _normalize_vector(self.query_vector, "query_vector"),
        )

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")


@dataclass(frozen=True, slots=True)
class VectorSearchResult:
    """Single vector search hit returned by a vector store."""

    document_id: str
    score: float
    metadata: Mapping[str, Any]
    text: str | None = None
    vector: Sequence[float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )

        if not math.isfinite(self.score):
            raise ValueError("score must be finite.")

        object.__setattr__(
            self,
            "metadata",
            _validate_required_metadata(self.metadata),
        )

        if self.text is not None:
            object.__setattr__(self, "text", _require_non_empty(self.text, "text"))

        if self.vector is not None:
            object.__setattr__(self, "vector", _normalize_vector(self.vector, "vector"))


@dataclass(frozen=True, slots=True)
class VectorUpsertResult:
    """Result summary for vector upsert operations."""

    requested_count: int
    upserted_count: int
    skipped_count: int = 0
    failed_count: int = 0

    def __post_init__(self) -> None:
        _validate_counts(
            requested_count=self.requested_count,
            operation_count=self.upserted_count,
            skipped_count=self.skipped_count,
            failed_count=self.failed_count,
            operation_name="upserted_count",
        )


@dataclass(frozen=True, slots=True)
class VectorDeleteResult:
    """Result summary for vector delete operations."""

    requested_count: int
    deleted_count: int
    missing_count: int = 0
    failed_count: int = 0

    def __post_init__(self) -> None:
        _validate_counts(
            requested_count=self.requested_count,
            operation_count=self.deleted_count,
            skipped_count=self.missing_count,
            failed_count=self.failed_count,
            operation_name="deleted_count",
        )


@dataclass(frozen=True, slots=True)
class VectorStoreSnapshotStatus:
    """Snapshot/index status exposed by a vector store backend."""

    collection_name: str
    vector_count: int
    dimension: int | None
    last_updated_at: datetime | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "collection_name",
            _require_non_empty(self.collection_name, "collection_name"),
        )

        if self.vector_count < 0:
            raise ValueError("vector_count must not be negative.")

        if self.dimension is not None and self.dimension <= 0:
            raise ValueError("dimension must be greater than zero when provided.")

        if self.last_updated_at is not None:
            if (
                self.last_updated_at.tzinfo is None
                or self.last_updated_at.utcoffset() is None
            ):
                raise ValueError("last_updated_at must be timezone-aware.")

        object.__setattr__(self, "metadata", dict(self.metadata))


@dataclass(frozen=True, slots=True)
class VectorStoreHealth:
    """Health check result for a vector store backend."""

    backend_name: str
    collection_name: str
    status: VectorStoreStatus
    checked_at: datetime = field(default_factory=current_utc_timestamp)
    message: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "backend_name",
            _require_non_empty(self.backend_name, "backend_name"),
        )
        object.__setattr__(
            self,
            "collection_name",
            _require_non_empty(self.collection_name, "collection_name"),
        )

        if self.checked_at.tzinfo is None or self.checked_at.utcoffset() is None:
            raise ValueError("checked_at must be timezone-aware.")

        object.__setattr__(self, "message", self.message.strip())
        object.__setattr__(self, "details", dict(self.details))

    @property
    def is_healthy(self) -> bool:
        """Return whether the vector store is fully available."""
        return self.status is VectorStoreStatus.AVAILABLE


def _validate_counts(
    *,
    requested_count: int,
    operation_count: int,
    skipped_count: int,
    failed_count: int,
    operation_name: str,
) -> None:
    counts = {
        "requested_count": requested_count,
        operation_name: operation_count,
        "skipped_count": skipped_count,
        "failed_count": failed_count,
    }

    for field_name, value in counts.items():
        if value < 0:
            raise ValueError(f"{field_name} must not be negative.")

    actual_count = operation_count + skipped_count + failed_count
    if actual_count != requested_count:
        raise ValueError(
            f"{operation_name}, skipped/missing count, and failed_count must "
            "sum to requested_count."
        )
