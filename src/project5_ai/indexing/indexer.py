"""Incremental indexing change detection.

This module decides whether embedding records should be skipped or upserted,
and which indexed entries a run is allowed to delete. It does not mutate a
vector store or write index files.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Any

from project5_ai.indexing.watermarks import IndexedDocumentState, WatermarkState


class IndexAction(StrEnum):
    """Supported incremental indexing actions."""

    UPSERT = "upsert"
    SKIP = "skip"


class IndexDecisionReason(StrEnum):
    """Reason an embedding record was selected or skipped."""

    NEW_DOCUMENT = "new_document"
    UNCHANGED = "unchanged"
    CONTENT_CHANGED = "content_changed"
    SOURCE_HASH_CHANGED = "source_hash_changed"
    EMBEDDING_VERSION_CHANGED = "embedding_version_changed"
    INDEX_VERSION_CHANGED = "index_version_changed"


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _require_mapping(value: Any, field_name: str) -> Mapping[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{field_name} must be an object.")
    return value


def _require_record_string(record: Mapping[str, Any], field_name: str) -> str:
    value = record.get(field_name)
    if not isinstance(value, str):
        raise ValueError(f"embedding record missing required string field: {field_name}.")
    return _require_non_empty(value, field_name)


def _require_metadata_string(metadata: Mapping[str, Any], field_name: str) -> str:
    value = metadata.get(field_name)
    if not isinstance(value, str):
        raise ValueError(f"embedding metadata missing required string field: {field_name}.")
    return _require_non_empty(value, f"metadata.{field_name}")


def _parse_datetime(value: str, field_name: str) -> datetime:
    parsed = datetime.fromisoformat(_require_non_empty(value, field_name))
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return parsed


def _parse_optional_datetime(value: Any, field_name: str) -> datetime | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be an ISO datetime string when provided.")
    return _parse_datetime(value, field_name)


@dataclass(frozen=True, slots=True)
class EmbeddingIndexRecord:
    """Normalized embedding artifact record for incremental index planning."""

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
    ingestion_timestamp: datetime
    event_timestamp: datetime | None = None
    text: str | None = None
    metadata: Mapping[str, Any] | None = None

    @classmethod
    def from_embedding_record(
        cls,
        record: Mapping[str, Any],
    ) -> EmbeddingIndexRecord:
        """Build an incremental index record from one embedding JSON object."""
        metadata = _require_mapping(record.get("metadata"), "metadata")

        text = record.get("text")
        if text is not None and not isinstance(text, str):
            raise ValueError("embedding record text must be a string when provided.")

        return cls(
            document_id=_require_record_string(record, "input_id"),
            content_hash=_require_record_string(record, "text_hash"),
            chunk_hash=_require_metadata_string(metadata, "chunk_hash"),
            source_document_hash=_require_metadata_string(
                metadata,
                "source_document_hash",
            ),
            source_project=_require_metadata_string(metadata, "source_project"),
            source_system=_require_metadata_string(metadata, "source_system"),
            source_entity=_require_metadata_string(metadata, "source_entity"),
            source_record_id=_require_metadata_string(metadata, "source_record_id"),
            embedding_model=_require_metadata_string(metadata, "embedding_model"),
            embedding_model_version=_require_metadata_string(
                metadata,
                "embedding_model_version",
            ),
            event_timestamp=_parse_optional_datetime(
                metadata.get("event_timestamp"),
                "event_timestamp",
            ),
            ingestion_timestamp=_parse_datetime(
                _require_metadata_string(metadata, "ingestion_timestamp"),
                "ingestion_timestamp",
            ),
            text=text,
            metadata=dict(metadata),
        )

    @property
    def source_watermark_key(self) -> str:
        """Return stable source key used for high-watermark tracking."""
        return ".".join(
            (
                self.source_project,
                self.source_system,
                self.source_entity,
            )
        )

    def to_indexed_state(self, *, index_version: str) -> IndexedDocumentState:
        """Convert the embedding record into persisted indexed-document state."""
        return IndexedDocumentState(
            document_id=self.document_id,
            content_hash=self.content_hash,
            chunk_hash=self.chunk_hash,
            source_document_hash=self.source_document_hash,
            source_project=self.source_project,
            source_system=self.source_system,
            source_entity=self.source_entity,
            source_record_id=self.source_record_id,
            embedding_model=self.embedding_model,
            embedding_model_version=self.embedding_model_version,
            index_version=index_version,
            event_timestamp=self.event_timestamp,
            ingestion_timestamp=self.ingestion_timestamp,
        )


@dataclass(frozen=True, slots=True)
class IncrementalIndexDecision:
    """Decision for one embedding record during incremental indexing."""

    record: EmbeddingIndexRecord
    action: IndexAction
    reason: IndexDecisionReason
    previous_state: IndexedDocumentState | None = None
    is_late_or_reprocessed: bool = False

    @property
    def should_upsert(self) -> bool:
        """Return whether the record should be upserted into the vector index."""
        return self.action is IndexAction.UPSERT


@dataclass(frozen=True, slots=True)
class IncrementalIndexPlan:
    """Batch-level incremental indexing plan."""

    decisions: tuple[IncrementalIndexDecision, ...]

    @property
    def requested_count(self) -> int:
        """Return total input records evaluated."""
        return len(self.decisions)

    @property
    def upsert_count(self) -> int:
        """Return records that require vector index upsert."""
        return sum(1 for decision in self.decisions if decision.should_upsert)

    @property
    def skipped_count(self) -> int:
        """Return records skipped because they are unchanged."""
        return self.requested_count - self.upsert_count

    @property
    def late_or_reprocessed_count(self) -> int:
        """Return records at or behind persisted source watermark."""
        return sum(1 for decision in self.decisions if decision.is_late_or_reprocessed)

    def records_to_upsert(self) -> tuple[EmbeddingIndexRecord, ...]:
        """Return normalized records selected for upsert."""
        return tuple(
            decision.record
            for decision in self.decisions
            if decision.should_upsert
        )


def build_source_key(source_project: Any, source_system: Any, source_entity: Any) -> str | None:
    """Return the project.system.entity source key, or None when a part is missing."""
    parts = (source_project, source_system, source_entity)
    if not all(isinstance(part, str) and part.strip() for part in parts):
        return None
    return ".".join(part.strip() for part in parts)


@dataclass(frozen=True, slots=True)
class IndexDeletionPlan:
    """Index entries that one run is allowed to delete.

    A run covers a source only when its input holds at least one record from
    that source. An entry may be deleted only when it belongs to a covered
    source and its document ID is absent from the input. Entries from sources
    the input does not mention, and entries whose source is unknown, are never
    selected.
    """

    covered_source_keys: tuple[str, ...]
    in_scope_document_ids: tuple[str, ...]
    document_ids_to_delete: tuple[str, ...]

    @property
    def delete_count(self) -> int:
        """Return how many entries are selected for deletion."""
        return len(self.document_ids_to_delete)

    @property
    def delete_fraction(self) -> float:
        """Return the selected share of the entries that belong to covered sources."""
        if not self.in_scope_document_ids:
            return 0.0
        return self.delete_count / len(self.in_scope_document_ids)


def plan_index_deletions(
    plan: IncrementalIndexPlan,
    indexed_source_keys: Mapping[str, str | None],
) -> IndexDeletionPlan:
    """Select the indexed entries that the input no longer contains.

    indexed_source_keys maps every document ID now in the index or the
    watermark state to its source key, or to None when the source is unknown.
    """
    input_document_ids = {decision.record.document_id for decision in plan.decisions}
    covered_source_keys = {decision.record.source_watermark_key for decision in plan.decisions}
    in_scope_document_ids = tuple(
        sorted(
            document_id
            for document_id, source_key in indexed_source_keys.items()
            if source_key is not None and source_key in covered_source_keys
        )
    )

    return IndexDeletionPlan(
        covered_source_keys=tuple(sorted(covered_source_keys)),
        in_scope_document_ids=in_scope_document_ids,
        document_ids_to_delete=tuple(
            document_id
            for document_id in in_scope_document_ids
            if document_id not in input_document_ids
        ),
    )


def plan_stale_chunk_deletions(
    input_parent_ids: Mapping[str, Any],
    indexed_parent_ids: Mapping[str, Any],
) -> tuple[str, ...]:
    """Return indexed chunks left over from documents that are in the input.

    Both arguments map a chunk ID to the ID of its parent document. A chunk is
    stale only when its parent document has at least one chunk in the input and
    the chunk itself is not in the input. Chunks of documents that the input
    does not contain, and chunks with no known parent, are never selected.
    """
    input_documents = {
        parent for parent in input_parent_ids.values() if isinstance(parent, str) and parent
    }

    return tuple(
        sorted(
            chunk_id
            for chunk_id, parent in indexed_parent_ids.items()
            if isinstance(parent, str)
            and parent in input_documents
            and chunk_id not in input_parent_ids
        )
    )


def reconcile_state_with_index(
    state: WatermarkState,
    indexed_chunk_hashes: Mapping[str, Any],
) -> tuple[WatermarkState, tuple[str, ...]]:
    """Drop state entries that the index does not back.

    The index is written before the state. After an interrupted run, or when
    index files were removed, the state can name documents that the index lacks
    or holds in another version. Those entries are dropped, so the next plan
    upserts the records again. High watermarks are kept.

    indexed_chunk_hashes maps every document ID in the index to its chunk hash.
    """
    stale_document_ids = tuple(
        sorted(
            document_id
            for document_id, tracked in state.documents.items()
            if document_id not in indexed_chunk_hashes
            or (
                isinstance(indexed_chunk_hashes[document_id], str)
                and indexed_chunk_hashes[document_id] != tracked.chunk_hash
            )
        )
    )

    if not stale_document_ids:
        return state, ()

    return state.without_documents(stale_document_ids), stale_document_ids


def is_late_or_reprocessed(
    record: EmbeddingIndexRecord,
    state: WatermarkState,
) -> bool:
    """Return whether a record is at or behind its persisted source watermark."""
    watermark_value = state.high_watermarks.get(record.source_watermark_key)
    if watermark_value is None:
        return False

    watermark_timestamp = _parse_datetime(
        watermark_value,
        f"high_watermarks.{record.source_watermark_key}",
    )
    return record.ingestion_timestamp <= watermark_timestamp


def decide_record_action(
    record: EmbeddingIndexRecord,
    state: WatermarkState,
    *,
    index_version: str,
) -> IncrementalIndexDecision:
    """Decide whether one embedding record should be skipped or upserted."""
    previous = state.get_document(record.document_id)
    late_or_reprocessed = is_late_or_reprocessed(record, state)

    if previous is None:
        return IncrementalIndexDecision(
            record=record,
            action=IndexAction.UPSERT,
            reason=IndexDecisionReason.NEW_DOCUMENT,
            previous_state=None,
            is_late_or_reprocessed=late_or_reprocessed,
        )

    if previous.content_hash != record.content_hash:
        reason = IndexDecisionReason.CONTENT_CHANGED
    elif (
        previous.chunk_hash != record.chunk_hash
        or previous.source_document_hash != record.source_document_hash
    ):
        reason = IndexDecisionReason.SOURCE_HASH_CHANGED
    elif (
        previous.embedding_model != record.embedding_model
        or previous.embedding_model_version != record.embedding_model_version
    ):
        reason = IndexDecisionReason.EMBEDDING_VERSION_CHANGED
    elif previous.index_version != index_version:
        reason = IndexDecisionReason.INDEX_VERSION_CHANGED
    else:
        return IncrementalIndexDecision(
            record=record,
            action=IndexAction.SKIP,
            reason=IndexDecisionReason.UNCHANGED,
            previous_state=previous,
            is_late_or_reprocessed=late_or_reprocessed,
        )

    return IncrementalIndexDecision(
        record=record,
        action=IndexAction.UPSERT,
        reason=reason,
        previous_state=previous,
        is_late_or_reprocessed=late_or_reprocessed,
    )


def plan_incremental_index(
    records: Sequence[Mapping[str, Any]],
    state: WatermarkState,
    *,
    index_version: str,
) -> IncrementalIndexPlan:
    """Build an incremental indexing plan from embedding JSON records."""
    decisions = tuple(
        decide_record_action(
            EmbeddingIndexRecord.from_embedding_record(record),
            state,
            index_version=index_version,
        )
        for record in records
    )
    return IncrementalIndexPlan(decisions=decisions)


@dataclass(frozen=True, slots=True)
class IncrementalIndexApplyResult:
    """Result of applying an incremental plan to watermark state."""

    state: WatermarkState
    requested_count: int
    upserted_count: int
    skipped_count: int
    late_or_reprocessed_count: int
    deleted_count: int = 0

    @property
    def document_count(self) -> int:
        """Return number of documents tracked after applying the plan."""
        return self.state.document_count()


def _max_iso_timestamp(existing_value: str | None, candidate: datetime) -> str:
    """Return the greater timestamp as ISO-8601 without moving backward."""
    if existing_value is None:
        return candidate.isoformat()

    existing = _parse_datetime(existing_value, "existing_watermark")
    if candidate > existing:
        return candidate.isoformat()

    return existing.isoformat()


def apply_incremental_plan(
    state: WatermarkState,
    plan: IncrementalIndexPlan,
    *,
    index_version: str,
    deleted_document_ids: Sequence[str] = (),
) -> IncrementalIndexApplyResult:
    """Apply an incremental indexing plan to persisted watermark state.

    This updates only local state. It does not upsert vectors, write index files,
    or call embedding providers. Documents named in deleted_document_ids are
    removed from the state. A delete never changes a high watermark.
    """
    input_document_ids = {decision.record.document_id for decision in plan.decisions}
    conflicting = sorted(input_document_ids.intersection(deleted_document_ids))
    if conflicting:
        raise ValueError(
            "cannot delete documents that are present in the input: " + ", ".join(conflicting)
        )

    updated_state = state

    for decision in plan.decisions:
        record = decision.record

        existing_watermark = updated_state.high_watermarks.get(
            record.source_watermark_key,
        )
        next_watermark = _max_iso_timestamp(
            existing_watermark,
            record.ingestion_timestamp,
        )
        updated_state = updated_state.with_high_watermark(
            record.source_watermark_key,
            next_watermark,
        )

        if decision.should_upsert:
            updated_state = updated_state.with_document(
                record.to_indexed_state(index_version=index_version),
            )

    tracked_deletes = [
        document_id
        for document_id in dict.fromkeys(deleted_document_ids)
        if document_id in updated_state.documents
    ]
    if tracked_deletes:
        updated_state = updated_state.without_documents(tracked_deletes)

    return IncrementalIndexApplyResult(
        state=updated_state,
        requested_count=plan.requested_count,
        upserted_count=plan.upsert_count,
        skipped_count=plan.skipped_count,
        late_or_reprocessed_count=plan.late_or_reprocessed_count,
        deleted_count=len(tracked_deletes),
    )
