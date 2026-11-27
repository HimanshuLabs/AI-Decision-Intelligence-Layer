"""Base contracts for local source extraction adapters.

This module defines extraction records and result contracts only. It does not
read files, connect to PostgreSQL, call APIs, or inspect Kafka.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Protocol

from project5_ai.serialization import json_default


class ExtractionStatus(StrEnum):
    """Supported source extraction states."""

    SUCCESS = "success"
    SKIPPED = "skipped"
    FAILED = "failed"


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


@dataclass(frozen=True, slots=True)
class ExtractedSourceRecord:
    """One source record extracted from an upstream repository for later RAG textification."""

    source_id: str
    source_project: str
    source_system: str
    source_entity: str
    source_record_id: str
    domain_tag: str
    schema_version: str
    payload: Mapping[str, Any]
    text: str
    event_timestamp: datetime | None = None
    ingestion_timestamp: datetime = field(default_factory=current_utc_timestamp)
    pipeline_run_id: str | None = None
    extraction_metadata: Mapping[str, Any] = field(default_factory=dict)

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
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "payload", dict(self.payload))
        object.__setattr__(self, "extraction_metadata", dict(self.extraction_metadata))

        if self.event_timestamp is not None:
            object.__setattr__(
                self,
                "event_timestamp",
                _require_timezone_aware(self.event_timestamp, "event_timestamp"),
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

    @property
    def document_hash(self) -> str:
        """Return a deterministic hash for the extracted record content."""
        hash_payload = {
            "source_id": self.source_id,
            "source_record_id": self.source_record_id,
            "schema_version": self.schema_version,
            "payload": self.payload,
            "text": self.text,
        }
        serialized = json.dumps(
            hash_payload,
            default=json_default,
            separators=(",", ":"),
            sort_keys=True,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def to_source_metadata(self) -> dict[str, str]:
        """Return lineage metadata for downstream document/chunk generation."""
        metadata = {
            "source_id": self.source_id,
            "source_project": self.source_project,
            "source_system": self.source_system,
            "source_entity": self.source_entity,
            "source_record_id": self.source_record_id,
            "domain_tag": self.domain_tag,
            "schema_version": self.schema_version,
            "document_hash": self.document_hash,
            "ingestion_timestamp": self.ingestion_timestamp.isoformat(),
        }

        if self.event_timestamp is not None:
            metadata["event_timestamp"] = self.event_timestamp.isoformat()

        if self.pipeline_run_id is not None:
            metadata["pipeline_run_id"] = self.pipeline_run_id

        return metadata


@dataclass(frozen=True, slots=True)
class BatchRunRead:
    """The batch run a source read was taken from.

    batch_run_id is None when the source held no batch run; such a read has
    no records. selection_row_count is how many records the selection of that
    run matched before the slice limit.
    """

    batch_run_id: str | None
    selection_row_count: int

    def __post_init__(self) -> None:
        run_id = self.batch_run_id
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("batch_run_id must be a non-empty string or None.")
        count = self.selection_row_count
        if isinstance(count, bool) or not isinstance(count, int) or count < 0:
            raise ValueError("selection_row_count must be a non-negative integer.")
        if run_id is None and count != 0:
            raise ValueError("a read with no batch run selects no records.")


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Result from running one source extraction adapter.

    slice_limit is the most records a bounded read of the source takes, or
    None when the source is read in full. truncated is True when the source
    held more records than were read. batch_run is set only for a source read
    from one batch run: it names the run and how many records its selection
    matched.
    """

    source_id: str
    status: ExtractionStatus
    message: str
    records: tuple[ExtractedSourceRecord, ...] = ()
    error_type: str | None = None
    truncated: bool = False
    slice_limit: int | None = None
    batch_run: BatchRunRead | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_id",
            _require_non_empty(self.source_id, "source_id"),
        )
        object.__setattr__(self, "message", _require_non_empty(self.message, "message"))
        object.__setattr__(self, "records", tuple(self.records))

        if not isinstance(self.truncated, bool):
            raise ValueError("truncated must be true or false.")
        limit = self.slice_limit
        if limit is not None and (
            isinstance(limit, bool) or not isinstance(limit, int) or limit < 1
        ):
            raise ValueError("slice_limit must be a positive integer or None.")
        if self.truncated and limit is None:
            raise ValueError("a truncated read must record its slice_limit.")
        if limit is not None and len(self.records) > limit:
            raise ValueError("a read must not hold more records than its slice_limit.")
        run = self.batch_run
        if run is not None:
            if not isinstance(run, BatchRunRead):
                raise ValueError("batch_run must be a BatchRunRead or None.")
            if run.selection_row_count < len(self.records):
                raise ValueError("a read must not hold more records than its selection.")
            if self.truncated != (run.selection_row_count > len(self.records)):
                raise ValueError("truncated must say whether the selection held more records.")

        if self.error_type is not None:
            object.__setattr__(
                self,
                "error_type",
                _require_non_empty(self.error_type, "error_type"),
            )

    @property
    def is_successful(self) -> bool:
        """Return whether extraction completed successfully."""
        return self.status is ExtractionStatus.SUCCESS

    @property
    def is_usable_for_indexing(self) -> bool:
        """Return whether extracted records may move to document generation."""
        return self.is_successful

    @property
    def record_count(self) -> int:
        """Return the number of extracted records."""
        return len(self.records)


class SourceAdapter(Protocol):
    """Protocol future local source extraction adapters must satisfy."""

    source_id: str

    def extract(self) -> ExtractionResult:
        """Extract source records without raising when the source is unavailable."""


def successful_extraction(
    source_id: str,
    records: list[ExtractedSourceRecord] | tuple[ExtractedSourceRecord, ...],
    message: str = "Extraction completed.",
    *,
    truncated: bool = False,
    slice_limit: int | None = None,
    batch_run: BatchRunRead | None = None,
) -> ExtractionResult:
    """Build a successful extraction result."""
    return ExtractionResult(
        source_id=source_id,
        status=ExtractionStatus.SUCCESS,
        message=message,
        records=tuple(records),
        truncated=truncated,
        slice_limit=slice_limit,
        batch_run=batch_run,
    )


def skipped_extraction(source_id: str, message: str) -> ExtractionResult:
    """Build an extraction result for an unavailable or intentionally skipped source."""
    return ExtractionResult(
        source_id=source_id,
        status=ExtractionStatus.SKIPPED,
        message=message,
    )


def failed_extraction(
    source_id: str,
    message: str,
    *,
    error: BaseException | None = None,
) -> ExtractionResult:
    """Build a failed extraction result without raising to the caller."""
    return ExtractionResult(
        source_id=source_id,
        status=ExtractionStatus.FAILED,
        message=message,
        error_type=type(error).__name__ if error is not None else None,
    )
