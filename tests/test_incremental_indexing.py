"""Tests for incremental indexing watermark state."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest

from project5_ai.indexing.watermarks import (
    FileWatermarkStore,
    IndexedDocumentState,
    WatermarkState,
)


def build_document_state(**overrides) -> IndexedDocumentState:
    values = {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "content_hash": "text-hash-001",
        "chunk_hash": "chunk-hash-001",
        "source_document_hash": "source-doc-hash-001",
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "index_version": "index_v001",
        "event_timestamp": datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        "ingestion_timestamp": datetime(2026, 6, 17, 12, 30, tzinfo=UTC),
        "indexed_at": datetime(2026, 6, 18, 9, 15, tzinfo=UTC),
    }
    values.update(overrides)
    return IndexedDocumentState(**values)


def test_indexed_document_state_serializes_lineage_and_version_fields() -> None:
    state = build_document_state()

    payload = state.to_dict()

    assert payload["document_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert payload["content_hash"] == "text-hash-001"
    assert payload["chunk_hash"] == "chunk-hash-001"
    assert payload["source_document_hash"] == "source-doc-hash-001"
    assert payload["source_project"] == "project1"
    assert payload["source_system"] == "local_file"
    assert payload["source_entity"] == "events_sample"
    assert payload["source_record_id"] == "evt_sample_001"
    assert payload["embedding_model"] == "deterministic-hash-embedding"
    assert payload["embedding_model_version"] == "local-v001"
    assert payload["index_version"] == "index_v001"
    assert payload["event_timestamp"] == "2026-06-17T08:30:00+00:00"
    assert payload["ingestion_timestamp"] == "2026-06-17T12:30:00+00:00"
    assert payload["indexed_at"] == "2026-06-18T09:15:00+00:00"


def test_indexed_document_state_round_trips_from_dict() -> None:
    original = build_document_state()

    restored = IndexedDocumentState.from_dict(original.to_dict())

    assert restored == original


@pytest.mark.parametrize(
    "field_name",
    (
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
    ),
)
def test_indexed_document_state_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_document_state(**{field_name: "   "})


def test_indexed_document_state_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError, match="ingestion_timestamp must be timezone-aware"):
        build_document_state(
            ingestion_timestamp=datetime(2026, 6, 17, 12, 30),
        )

    with pytest.raises(ValueError, match="indexed_at must be timezone-aware"):
        build_document_state(
            indexed_at=datetime(2026, 6, 18, 9, 15),
        )

    with pytest.raises(ValueError, match="event_timestamp must be timezone-aware"):
        build_document_state(
            event_timestamp=datetime(2026, 6, 17, 8, 30),
        )


def test_watermark_state_tracks_documents_and_high_watermarks() -> None:
    document = build_document_state()
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        updated_at=datetime(2026, 6, 18, 9, 0, tzinfo=UTC),
    )

    updated = state.with_document(document).with_high_watermark(
        "project1.local_file.events_sample",
        "2026-06-17T12:30:00+00:00",
    )

    assert state.document_count() == 0
    assert updated.document_count() == 1
    assert updated.get_document(document.document_id) == document
    assert (
        updated.high_watermarks["project1.local_file.events_sample"]
        == "2026-06-17T12:30:00+00:00"
    )


def test_watermark_state_round_trips_from_dict() -> None:
    document = build_document_state()
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        updated_at=datetime(2026, 6, 18, 9, 0, tzinfo=UTC),
        high_watermarks={
            "project1.local_file.events_sample": "2026-06-17T12:30:00+00:00",
        },
        documents={document.document_id: document},
    )

    restored = WatermarkState.from_dict(state.to_dict())

    assert restored == state


def test_file_watermark_store_loads_default_when_file_is_missing(
    tmp_path: Path,
) -> None:
    store = FileWatermarkStore(state_dir=tmp_path)

    state = store.load(
        default_collection_name="project5_local",
        default_index_version="index_v001",
    )

    assert state.collection_name == "project5_local"
    assert state.index_version == "index_v001"
    assert state.document_count() == 0
    assert state.high_watermarks == {}


def test_file_watermark_store_saves_and_loads_state(tmp_path: Path) -> None:
    document = build_document_state()
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        updated_at=datetime(2026, 6, 18, 9, 0, tzinfo=UTC),
        high_watermarks={
            "project1.local_file.events_sample": "2026-06-17T12:30:00+00:00",
        },
        documents={document.document_id: document},
    )
    store = FileWatermarkStore(state_dir=tmp_path)

    path = store.save(state)
    loaded = store.load(
        default_collection_name="unused",
        default_index_version="unused",
    )

    assert path == tmp_path / "watermarks.json"
    assert path.exists()
    assert loaded == state


from project5_ai.indexing.indexer import (  # noqa: E402
    EmbeddingIndexRecord,
    IndexAction,
    IndexDecisionReason,
    decide_record_action,
    is_late_or_reprocessed,
    plan_incremental_index,
)


def build_embedding_record(**overrides):
    metadata = {
        "chunk_hash": "chunk-hash-001",
        "source_document_hash": "source-doc-hash-001",
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "embedding_model": "deterministic-hash-embedding",
        "embedding_model_version": "local-v001",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
        "domain_tag": "streaming_events",
    }
    metadata.update(overrides.pop("metadata", {}))

    values = {
        "input_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text_hash": "text-hash-001",
        "text": "User user_001 viewed product sku_001.",
        "metadata": metadata,
    }
    values.update(overrides)
    return values


def test_embedding_index_record_normalizes_embedding_artifact() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())

    assert record.document_id == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert record.content_hash == "text-hash-001"
    assert record.chunk_hash == "chunk-hash-001"
    assert record.source_watermark_key == "project1.local_file.events_sample"
    assert record.ingestion_timestamp.isoformat() == "2026-06-17T12:30:00+00:00"
    assert record.event_timestamp is not None
    assert record.event_timestamp.isoformat() == "2026-06-17T08:30:00+00:00"


def test_embedding_index_record_converts_to_indexed_document_state() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())

    state = record.to_indexed_state(index_version="index_v001")

    assert state.document_id == record.document_id
    assert state.content_hash == "text-hash-001"
    assert state.chunk_hash == "chunk-hash-001"
    assert state.source_document_hash == "source-doc-hash-001"
    assert state.index_version == "index_v001"


def test_new_embedding_record_is_selected_for_upsert() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    state = WatermarkState(collection_name="project5_local", index_version="index_v001")

    decision = decide_record_action(record, state, index_version="index_v001")

    assert decision.action is IndexAction.UPSERT
    assert decision.reason is IndexDecisionReason.NEW_DOCUMENT
    assert decision.previous_state is None
    assert decision.should_upsert is True


def test_unchanged_embedding_record_is_skipped() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    previous = record.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        documents={previous.document_id: previous},
    )

    decision = decide_record_action(record, state, index_version="index_v001")

    assert decision.action is IndexAction.SKIP
    assert decision.reason is IndexDecisionReason.UNCHANGED
    assert decision.previous_state == previous
    assert decision.should_upsert is False


def test_content_hash_change_is_selected_for_upsert() -> None:
    original = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    changed = EmbeddingIndexRecord.from_embedding_record(
        build_embedding_record(text_hash="text-hash-002"),
    )
    previous = original.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        documents={previous.document_id: previous},
    )

    decision = decide_record_action(changed, state, index_version="index_v001")

    assert decision.action is IndexAction.UPSERT
    assert decision.reason is IndexDecisionReason.CONTENT_CHANGED


def test_source_hash_change_is_selected_for_upsert() -> None:
    original = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    changed = EmbeddingIndexRecord.from_embedding_record(
        build_embedding_record(metadata={"chunk_hash": "chunk-hash-002"}),
    )
    previous = original.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        documents={previous.document_id: previous},
    )

    decision = decide_record_action(changed, state, index_version="index_v001")

    assert decision.action is IndexAction.UPSERT
    assert decision.reason is IndexDecisionReason.SOURCE_HASH_CHANGED


def test_embedding_version_change_is_selected_for_upsert() -> None:
    original = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    changed = EmbeddingIndexRecord.from_embedding_record(
        build_embedding_record(
            metadata={"embedding_model_version": "local-v002"},
        ),
    )
    previous = original.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        documents={previous.document_id: previous},
    )

    decision = decide_record_action(changed, state, index_version="index_v001")

    assert decision.action is IndexAction.UPSERT
    assert decision.reason is IndexDecisionReason.EMBEDDING_VERSION_CHANGED


def test_index_version_change_is_selected_for_upsert() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    previous = record.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        documents={previous.document_id: previous},
    )

    decision = decide_record_action(record, state, index_version="index_v002")

    assert decision.action is IndexAction.UPSERT
    assert decision.reason is IndexDecisionReason.INDEX_VERSION_CHANGED


def test_record_at_or_behind_watermark_is_marked_late_or_reprocessed() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(
        build_embedding_record(text_hash="text-hash-002"),
    )
    original = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    previous = original.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        high_watermarks={
            "project1.local_file.events_sample": "2026-06-17T12:30:00+00:00",
        },
        documents={previous.document_id: previous},
    )

    assert is_late_or_reprocessed(record, state) is True

    decision = decide_record_action(record, state, index_version="index_v001")

    assert decision.action is IndexAction.UPSERT
    assert decision.reason is IndexDecisionReason.CONTENT_CHANGED
    assert decision.is_late_or_reprocessed is True


def test_incremental_index_plan_counts_upserts_skips_and_late_records() -> None:
    original = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    previous = original.to_indexed_state(index_version="index_v001")
    unchanged = build_embedding_record()
    changed = build_embedding_record(
        input_id="chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
        text_hash="text-hash-002",
        metadata={
            "chunk_hash": "chunk-hash-002",
            "source_record_id": "evt_sample_002",
            "ingestion_timestamp": "2026-06-17T12:35:00+00:00",
        },
    )
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        high_watermarks={
            "project1.local_file.events_sample": "2026-06-17T12:30:00+00:00",
        },
        documents={previous.document_id: previous},
    )

    plan = plan_incremental_index(
        [unchanged, changed],
        state,
        index_version="index_v001",
    )

    assert plan.requested_count == 2
    assert plan.upsert_count == 1
    assert plan.skipped_count == 1
    assert plan.late_or_reprocessed_count == 1
    assert [record.document_id for record in plan.records_to_upsert()] == [
        "chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
    ]


from project5_ai.indexing.indexer import apply_incremental_plan  # noqa: E402


def test_apply_incremental_plan_persists_upserted_documents_and_watermarks() -> None:
    first = build_embedding_record()
    second = build_embedding_record(
        input_id="chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
        text_hash="text-hash-002",
        metadata={
            "chunk_hash": "chunk-hash-002",
            "source_record_id": "evt_sample_002",
            "ingestion_timestamp": "2026-06-17T12:35:00+00:00",
        },
    )
    state = WatermarkState(collection_name="project5_local", index_version="index_v001")
    plan = plan_incremental_index([first, second], state, index_version="index_v001")

    result = apply_incremental_plan(state, plan, index_version="index_v001")

    assert result.requested_count == 2
    assert result.upserted_count == 2
    assert result.skipped_count == 0
    assert result.late_or_reprocessed_count == 0
    assert result.document_count == 2
    assert (
        result.state.high_watermarks["project1.local_file.events_sample"]
        == "2026-06-17T12:35:00+00:00"
    )
    assert result.state.get_document(
        "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
    ) is not None
    assert result.state.get_document(
        "chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
    ) is not None


def test_apply_incremental_plan_keeps_unchanged_document_state() -> None:
    record = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    previous = record.to_indexed_state(index_version="index_v001")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        documents={previous.document_id: previous},
    )
    plan = plan_incremental_index(
        [build_embedding_record()],
        state,
        index_version="index_v001",
    )

    result = apply_incremental_plan(state, plan, index_version="index_v001")

    assert result.requested_count == 1
    assert result.upserted_count == 0
    assert result.skipped_count == 1
    assert result.document_count == 1
    assert result.state.get_document(previous.document_id) == previous
    assert (
        result.state.high_watermarks["project1.local_file.events_sample"]
        == "2026-06-17T12:30:00+00:00"
    )


def test_apply_incremental_plan_does_not_move_watermark_backward_for_late_change() -> None:
    original = EmbeddingIndexRecord.from_embedding_record(build_embedding_record())
    previous = original.to_indexed_state(index_version="index_v001")
    late_changed_record = build_embedding_record(text_hash="text-hash-late-change")
    state = WatermarkState(
        collection_name="project5_local",
        index_version="index_v001",
        high_watermarks={
            "project1.local_file.events_sample": "2026-06-17T12:45:00+00:00",
        },
        documents={previous.document_id: previous},
    )
    plan = plan_incremental_index(
        [late_changed_record],
        state,
        index_version="index_v001",
    )

    result = apply_incremental_plan(state, plan, index_version="index_v001")

    assert result.upserted_count == 1
    assert result.late_or_reprocessed_count == 1
    assert (
        result.state.high_watermarks["project1.local_file.events_sample"]
        == "2026-06-17T12:45:00+00:00"
    )
    assert (
        result.state.get_document(previous.document_id).content_hash
        == "text-hash-late-change"
    )


def write_chunk_records(path: Path, records: list[dict]) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, sort_keys=True))
            file.write("\n")


def build_chunk_record(
    *,
    chunk_id: str = "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
    chunk_hash: str = "chunk-hash-001",
    source_record_id: str = "evt_sample_001",
    text: str = "User user_001 viewed product sku_001.",
    ingestion_timestamp: str = "2026-06-17T12:30:00+00:00",
) -> dict:
    return {
        "chunk_id": chunk_id,
        "chunk_hash": chunk_hash,
        "text": text,
        "word_count": len(text.split()),
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": source_record_id,
            "source_document_hash": "source-doc-hash-001",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": ingestion_timestamp,
            "schema_version": "source_schema_v001",
            "domain_tag": "streaming_events",
        },
    }


def run_incremental_index_cli(
    *,
    chunks_path: Path,
    index_dir: Path,
    state_dir: Path,
) -> str:
    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "scripts/incremental_index.py",
            "--chunks",
            str(chunks_path),
            "--index-dir",
            str(index_dir),
            "--state-dir",
            str(state_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise AssertionError(result.stderr)

    return result.stdout


def test_incremental_index_cli_upserts_then_skips_unchanged_chunks(
    tmp_path: Path,
) -> None:
    chunks_path = tmp_path / "chunks.jsonl"
    index_dir = tmp_path / "vector_index"
    state_dir = tmp_path / "state"
    records = [
        build_chunk_record(),
        build_chunk_record(
            chunk_id="chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
            chunk_hash="chunk-hash-002",
            source_record_id="evt_sample_002",
            text="User user_002 clicked campaign campaign_001.",
            ingestion_timestamp="2026-06-17T12:35:00+00:00",
        ),
    ]
    write_chunk_records(chunks_path, records)

    first_output = run_incremental_index_cli(
        chunks_path=chunks_path,
        index_dir=index_dir,
        state_dir=state_dir,
    )
    second_output = run_incremental_index_cli(
        chunks_path=chunks_path,
        index_dir=index_dir,
        state_dir=state_dir,
    )

    assert "requested=2" in first_output
    assert "upserted=2" in first_output
    assert "skipped=0" in first_output
    assert "vector_count=2" in first_output
    assert "requested=2" in second_output
    assert "upserted=0" in second_output
    assert "skipped=2" in second_output
    assert (index_dir / "vectors.npy").exists()
    assert (index_dir / "documents.jsonl").exists()
    assert (index_dir / "manifest.json").exists()
    assert (state_dir / "watermarks.json").exists()


def test_incremental_index_cli_upserts_changed_chunk_only(tmp_path: Path) -> None:
    import json

    chunks_path = tmp_path / "chunks.jsonl"
    index_dir = tmp_path / "vector_index"
    state_dir = tmp_path / "state"
    original_records = [
        build_chunk_record(),
        build_chunk_record(
            chunk_id="chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
            chunk_hash="chunk-hash-002",
            source_record_id="evt_sample_002",
            text="User user_002 clicked campaign campaign_001.",
            ingestion_timestamp="2026-06-17T12:35:00+00:00",
        ),
    ]
    write_chunk_records(chunks_path, original_records)

    run_incremental_index_cli(
        chunks_path=chunks_path,
        index_dir=index_dir,
        state_dir=state_dir,
    )

    changed_records = [
        original_records[0],
        build_chunk_record(
            chunk_id="chunk_ragdoc_project1_events_sample_evt_sample_002_0000",
            chunk_hash="chunk-hash-002b",
            source_record_id="evt_sample_002",
            text="User user_002 clicked campaign campaign_002.",
            ingestion_timestamp="2026-06-17T12:35:00+00:00",
        ),
    ]
    write_chunk_records(chunks_path, changed_records)

    changed_output = run_incremental_index_cli(
        chunks_path=chunks_path,
        index_dir=index_dir,
        state_dir=state_dir,
    )

    manifest = json.loads((index_dir / "manifest.json").read_text(encoding="utf-8"))
    state_payload = json.loads((state_dir / "watermarks.json").read_text(encoding="utf-8"))

    assert "requested=2" in changed_output
    assert "upserted=1" in changed_output
    assert "skipped=1" in changed_output
    assert manifest["index_version"] == "local-index-v001"
    assert manifest["vector_count"] == 2
    assert state_payload["high_watermarks"]["project1.local_file.events_sample"] == (
        "2026-06-17T12:35:00+00:00"
    )
    assert (
        state_payload["documents"]
        ["chunk_ragdoc_project1_events_sample_evt_sample_002_0000"]
        ["chunk_hash"]
        == "chunk-hash-002b"
    )
