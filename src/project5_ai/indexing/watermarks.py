"""Watermark state models for incremental vector indexing.

This module stores local, inspectable indexing state. It does not call an
embedding provider, mutate a vector index, or reach external systems.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from project5_ai.atomic_files import atomic_write_bytes

WATERMARK_STATE_FILENAME = "watermarks.json"
WATERMARK_SCHEMA_VERSION = "index_watermark_state_v001"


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


def _parse_datetime(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO datetime string.")

    parsed = datetime.fromisoformat(value)
    return _require_timezone_aware(parsed, field_name)


def _parse_optional_datetime(value: Any, field_name: str) -> datetime | None:
    if value is None:
        return None
    return _parse_datetime(value, field_name)


def _normalize_string_mapping(
    values: Mapping[str, str],
    field_name: str,
) -> dict[str, str]:
    normalized: dict[str, str] = {}

    for key, value in values.items():
        normalized_key = _require_non_empty(str(key), f"{field_name}.key")
        normalized_value = _require_non_empty(str(value), f"{field_name}.{key}")
        normalized[normalized_key] = normalized_value

    return normalized


@dataclass(frozen=True, slots=True)
class IndexedDocumentState:
    """Persisted state for one indexed vector document."""

    document_id: str
    content_hash: str
    chunk_hash: str
    source_document_hash: str
    source_project: str
    source_system: str
    source_entity: str
    source_record_id: str
    embedding_model: str
    embedding_model_version: str
    index_version: str
    ingestion_timestamp: datetime
    indexed_at: datetime = field(default_factory=current_utc_timestamp)
    event_timestamp: datetime | None = None

    def __post_init__(self) -> None:
        for field_name in (
            "document_id",
            "content_hash",
            "chunk_hash",
            "source_document_hash",
            "source_project",
            "source_system",
            "source_entity",
            "source_record_id",
            "embedding_model",
            "embedding_model_version",
            "index_version",
        ):
            object.__setattr__(
                self,
                field_name,
                _require_non_empty(getattr(self, field_name), field_name),
            )

        object.__setattr__(
            self,
            "ingestion_timestamp",
            _require_timezone_aware(self.ingestion_timestamp, "ingestion_timestamp"),
        )
        object.__setattr__(
            self,
            "indexed_at",
            _require_timezone_aware(self.indexed_at, "indexed_at"),
        )

        if self.event_timestamp is not None:
            object.__setattr__(
                self,
                "event_timestamp",
                _require_timezone_aware(self.event_timestamp, "event_timestamp"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable document indexing state."""
        return {
            "document_id": self.document_id,
            "content_hash": self.content_hash,
            "chunk_hash": self.chunk_hash,
            "source_document_hash": self.source_document_hash,
            "source_project": self.source_project,
            "source_system": self.source_system,
            "source_entity": self.source_entity,
            "source_record_id": self.source_record_id,
            "embedding_model": self.embedding_model,
            "embedding_model_version": self.embedding_model_version,
            "index_version": self.index_version,
            "event_timestamp": (
                self.event_timestamp.isoformat()
                if self.event_timestamp is not None
                else None
            ),
            "ingestion_timestamp": self.ingestion_timestamp.isoformat(),
            "indexed_at": self.indexed_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> IndexedDocumentState:
        """Build document indexing state from a JSON payload."""
        return cls(
            document_id=str(payload.get("document_id", "")),
            content_hash=str(payload.get("content_hash", "")),
            chunk_hash=str(payload.get("chunk_hash", "")),
            source_document_hash=str(payload.get("source_document_hash", "")),
            source_project=str(payload.get("source_project", "")),
            source_system=str(payload.get("source_system", "")),
            source_entity=str(payload.get("source_entity", "")),
            source_record_id=str(payload.get("source_record_id", "")),
            embedding_model=str(payload.get("embedding_model", "")),
            embedding_model_version=str(payload.get("embedding_model_version", "")),
            index_version=str(payload.get("index_version", "")),
            event_timestamp=_parse_optional_datetime(
                payload.get("event_timestamp"),
                "event_timestamp",
            ),
            ingestion_timestamp=_parse_datetime(
                payload.get("ingestion_timestamp"),
                "ingestion_timestamp",
            ),
            indexed_at=_parse_datetime(payload.get("indexed_at"), "indexed_at"),
        )


@dataclass(frozen=True, slots=True)
class WatermarkState:
    """Persisted watermark state for one vector index collection."""

    collection_name: str
    index_version: str
    schema_version: str = WATERMARK_SCHEMA_VERSION
    updated_at: datetime = field(default_factory=current_utc_timestamp)
    high_watermarks: Mapping[str, str] = field(default_factory=dict)
    documents: Mapping[str, IndexedDocumentState] = field(default_factory=dict)
    embedding_dimension: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "collection_name",
            _require_non_empty(self.collection_name, "collection_name"),
        )
        object.__setattr__(
            self,
            "index_version",
            _require_non_empty(self.index_version, "index_version"),
        )
        object.__setattr__(
            self,
            "schema_version",
            _require_non_empty(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "updated_at",
            _require_timezone_aware(self.updated_at, "updated_at"),
        )
        object.__setattr__(
            self,
            "high_watermarks",
            _normalize_string_mapping(self.high_watermarks, "high_watermarks"),
        )
        object.__setattr__(self, "documents", dict(self.documents))

        if self.embedding_dimension is not None and (
            isinstance(self.embedding_dimension, bool)
            or not isinstance(self.embedding_dimension, int)
            or self.embedding_dimension <= 0
        ):
            raise ValueError("embedding_dimension must be a positive integer when set.")

    def document_count(self) -> int:
        """Return number of tracked indexed documents."""
        return len(self.documents)

    def get_document(self, document_id: str) -> IndexedDocumentState | None:
        """Return persisted document state by document ID."""
        return self.documents.get(_require_non_empty(document_id, "document_id"))

    def with_document(self, document: IndexedDocumentState) -> WatermarkState:
        """Return a new state with one document inserted or replaced."""
        documents = dict(self.documents)
        documents[document.document_id] = document

        return replace(
            self,
            documents=documents,
            updated_at=current_utc_timestamp(),
        )

    def without_documents(self, document_ids: Iterable[str]) -> WatermarkState:
        """Return a new state without the given documents. High watermarks are kept."""
        removed = set(document_ids)
        documents = {
            document_id: document
            for document_id, document in self.documents.items()
            if document_id not in removed
        }

        return replace(
            self,
            documents=documents,
            updated_at=current_utc_timestamp(),
        )

    def with_embedding_dimension(self, embedding_dimension: int) -> WatermarkState:
        """Return a new state that records the embedding dimension of the index."""
        return replace(self, embedding_dimension=embedding_dimension)

    def with_high_watermark(self, key: str, value: str) -> WatermarkState:
        """Return a new state with one high-watermark inserted or replaced."""
        high_watermarks = dict(self.high_watermarks)
        high_watermarks[_require_non_empty(key, "high_watermark_key")] = (
            _require_non_empty(value, "high_watermark_value")
        )

        return replace(
            self,
            high_watermarks=high_watermarks,
            updated_at=current_utc_timestamp(),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable watermark state."""
        return {
            "schema_version": self.schema_version,
            "collection_name": self.collection_name,
            "index_version": self.index_version,
            "updated_at": self.updated_at.isoformat(),
            "high_watermarks": dict(self.high_watermarks),
            "embedding_dimension": self.embedding_dimension,
            "documents": {
                document_id: document.to_dict()
                for document_id, document in sorted(self.documents.items())
            },
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> WatermarkState:
        """Build watermark state from a JSON payload."""
        raw_documents = payload.get("documents", {})
        if not isinstance(raw_documents, dict):
            raise ValueError("documents must be an object.")

        raw_high_watermarks = payload.get("high_watermarks", {})
        if not isinstance(raw_high_watermarks, dict):
            raise ValueError("high_watermarks must be an object.")

        return cls(
            schema_version=str(
                payload.get("schema_version", WATERMARK_SCHEMA_VERSION),
            ),
            collection_name=str(payload.get("collection_name", "")),
            index_version=str(payload.get("index_version", "")),
            updated_at=_parse_datetime(payload.get("updated_at"), "updated_at"),
            embedding_dimension=payload.get("embedding_dimension"),
            high_watermarks={
                str(key): str(value) for key, value in raw_high_watermarks.items()
            },
            documents={
                str(document_id): IndexedDocumentState.from_dict(document_payload)
                for document_id, document_payload in raw_documents.items()
            },
        )


@dataclass(frozen=True, slots=True)
class FileWatermarkStore:
    """Local JSON file store for incremental indexing watermarks."""

    state_dir: Path
    filename: str = WATERMARK_STATE_FILENAME

    @property
    def path(self) -> Path:
        """Return the concrete watermark state file path."""
        return self.state_dir / self.filename

    def load(
        self,
        *,
        default_collection_name: str,
        default_index_version: str,
    ) -> WatermarkState:
        """Load watermark state or return an empty default state."""
        if not self.path.exists():
            return WatermarkState(
                collection_name=default_collection_name,
                index_version=default_index_version,
            )

        payload = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"watermark state must be a JSON object: {self.path}")

        return WatermarkState.from_dict(payload)

    def save(self, state: WatermarkState) -> Path:
        """Persist watermark state to disk and return the written path."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_bytes(
            self.path,
            (json.dumps(state.to_dict(), indent=2, sort_keys=True) + "\n").encode("utf-8"),
            label=f"state:{self.filename}",
        )
        return self.path
