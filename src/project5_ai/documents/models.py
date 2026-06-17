"""RAG document models.

These models represent document-level records after source extraction and before
chunking, embedding, vector indexing, retrieval, or LLM generation.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class DocumentStatus(StrEnum):
    """Supported RAG document lifecycle states."""

    GENERATED = "generated"
    SKIPPED = "skipped"
    INVALID = "invalid"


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


def _json_default(value: Any) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


@dataclass(frozen=True, slots=True)
class RagDocumentMetadata:
    """Lineage and governance metadata attached to a generated RAG document."""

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
    pipeline_run_id: str | None = None
    embedding_model: str = "not_embedded"
    embedding_model_version: str = "not_embedded"
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_id",
            _require_non_empty(self.source_id, "source_id"),
        )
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
            "domain_tag",
            _require_non_empty(self.domain_tag, "domain_tag"),
        )
        object.__setattr__(
            self,
            "schema_version",
            _require_non_empty(self.schema_version, "schema_version"),
        )
        object.__setattr__(
            self,
            "source_document_hash",
            _require_non_empty(
                self.source_document_hash,
                "source_document_hash",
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
        object.__setattr__(self, "extra", dict(self.extra))

        if self.event_timestamp is not None:
            object.__setattr__(
                self,
                "event_timestamp",
                _require_timezone_aware(
                    self.event_timestamp,
                    "event_timestamp",
                ),
            )

        object.__setattr__(
            self,
            "ingestion_timestamp",
            _require_timezone_aware(
                self.ingestion_timestamp,
                "ingestion_timestamp",
            ),
        )

        if self.pipeline_run_id is not None:
            object.__setattr__(
                self,
                "pipeline_run_id",
                _require_non_empty(self.pipeline_run_id, "pipeline_run_id"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return metadata as a JSON-serializable dictionary."""
        return {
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
            "embedding_model": self.embedding_model,
            "embedding_model_version": self.embedding_model_version,
            "extra": dict(self.extra),
        }


@dataclass(frozen=True, slots=True)
class RagDocument:
    """Document-level RAG unit generated from one extracted source record."""

    document_id: str
    text: str
    metadata: RagDocumentMetadata
    status: DocumentStatus = DocumentStatus.GENERATED
    generated_at: datetime = field(default_factory=current_utc_timestamp)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(
            self,
            "generated_at",
            _require_timezone_aware(self.generated_at, "generated_at"),
        )

    @property
    def content_hash(self) -> str:
        """Return a deterministic hash for the generated RAG document."""
        payload = {
            "document_id": self.document_id,
            "text": self.text,
            "metadata": self.metadata.to_dict(),
            "status": self.status.value,
        }
        serialized = json.dumps(
            payload,
            default=_json_default,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        """Return document as a JSON-serializable dictionary."""
        return {
            "document_id": self.document_id,
            "text": self.text,
            "status": self.status.value,
            "content_hash": self.content_hash,
            "generated_at": self.generated_at.isoformat(),
            "metadata": self.metadata.to_dict(),
        }
