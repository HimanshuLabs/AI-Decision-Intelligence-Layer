"""Tests for RAG chunk models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from project5_ai.chunking.chunker import (
    DocumentChunker,
    WordChunkingConfig,
    chunk_document,
)
from project5_ai.chunking.models import (
    ChunkingStrategy,
    RagChunk,
    RagChunkMetadata,
    count_words,
)


def build_metadata(**overrides) -> RagChunkMetadata:
    values = {
        "parent_document_id": "ragdoc_project1_events_sample_evt_sample_001",
        "parent_document_hash": "1a04c5dcdd60e900da199645e43157d9f2fb764053e96e25ad52e5afbf0fc509",
        "source_id": "project1.files.events_sample",
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "domain_tag": "streaming_events",
        "schema_version": "source_schema_v001",
        "source_document_hash": "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546",
        "event_timestamp": datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        "ingestion_timestamp": datetime(2026, 6, 17, 12, 29, 11, tzinfo=UTC),
        "chunk_index": 0,
        "chunk_count": 1,
        "pipeline_run_id": "local_project1_adapter",
        "chunk_size_words": 32,
        "chunk_overlap_words": 8,
        "extra": {"document_status": "generated"},
    }
    values.update(overrides)
    return RagChunkMetadata(**values)


def build_chunk(**overrides) -> RagChunk:
    values = {
        "chunk_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
            "events_sample.",
        "metadata": build_metadata(),
        "created_at": datetime(2026, 6, 17, 13, 30, tzinfo=UTC),
    }
    values.update(overrides)
    return RagChunk(**values)


def test_chunking_strategy_values_are_explicit() -> None:
    assert ChunkingStrategy.WORD_OVERLAP == "word_overlap"


def test_count_words_uses_simple_deterministic_whitespace_count() -> None:
    assert count_words("Real-time-personalization-pipeline streaming event") == 3
    assert count_words("  Feature   pipeline\nstreaming\t event  ") == 4


def test_chunk_metadata_preserves_lineage_and_governance_fields() -> None:
    metadata = build_metadata()

    payload = metadata.to_dict()

    assert payload["parent_document_id"] == "ragdoc_project1_events_sample_evt_sample_001"
    assert (
        payload["parent_document_hash"]
        == "1a04c5dcdd60e900da199645e43157d9f2fb764053e96e25ad52e5afbf0fc509"
    )
    assert payload["source_project"] == "project1"
    assert payload["source_system"] == "local_file"
    assert payload["source_entity"] == "events_sample"
    assert payload["source_record_id"] == "evt_sample_001"
    assert payload["event_timestamp"] == "2026-06-17T08:30:00+00:00"
    assert payload["schema_version"] == "source_schema_v001"
    assert (
        payload["source_document_hash"]
        == "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546"
    )
    assert payload["pipeline_run_id"] == "local_project1_adapter"
    assert payload["domain_tag"] == "streaming_events"
    assert payload["security_classification"] == "internal"
    assert payload["embedding_model"] == "not_embedded"
    assert payload["embedding_model_version"] == "not_embedded"


def test_chunk_serializes_with_stable_hash_and_word_count() -> None:
    chunk = build_chunk()

    payload = chunk.to_dict()

    assert payload["chunk_id"] == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert payload["chunk_hash"] == chunk.chunk_hash
    assert len(chunk.chunk_hash) == 64
    assert payload["word_count"] == 7
    assert payload["metadata"]["chunk_index"] == 0
    assert payload["metadata"]["chunk_count"] == 1


def test_chunk_hash_changes_when_text_changes() -> None:
    first = build_chunk()
    second = build_chunk()
    changed = build_chunk(text="Changed chunk text.")

    assert first.chunk_hash == second.chunk_hash
    assert first.chunk_hash != changed.chunk_hash


def test_chunk_is_immutable() -> None:
    chunk = build_chunk()

    with pytest.raises(FrozenInstanceError):
        chunk.text = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "field_name",
    (
        "parent_document_id",
        "parent_document_hash",
        "source_id",
        "source_project",
        "source_system",
        "source_entity",
        "source_record_id",
        "domain_tag",
        "schema_version",
        "source_document_hash",
        "security_classification",
        "embedding_model",
        "embedding_model_version",
    ),
)
def test_chunk_metadata_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_metadata(**{field_name: "   "})


def test_chunk_metadata_rejects_invalid_chunk_index_bounds() -> None:
    with pytest.raises(ValueError, match="chunk_index must be less than chunk_count"):
        build_metadata(chunk_index=1, chunk_count=1)


def test_chunk_metadata_rejects_overlap_greater_than_or_equal_to_size() -> None:
    with pytest.raises(ValueError, match="chunk_overlap_words must be less"):
        build_metadata(chunk_size_words=10, chunk_overlap_words=10)


def test_chunk_metadata_rejects_naive_timestamps() -> None:
    with pytest.raises(ValueError, match="event_timestamp must be timezone-aware"):
        build_metadata(event_timestamp=datetime(2026, 6, 17, 8, 30))

    with pytest.raises(ValueError, match="ingestion_timestamp must be timezone-aware"):
        build_metadata(ingestion_timestamp=datetime(2026, 6, 17, 12, 30))


def test_chunk_rejects_empty_text_and_chunk_id() -> None:
    with pytest.raises(ValueError, match="chunk_id must not be empty"):
        build_chunk(chunk_id=" ")

    with pytest.raises(ValueError, match="text must not be empty"):
        build_chunk(text=" ")


def test_chunk_rejects_text_over_configured_word_bound() -> None:
    metadata = build_metadata(chunk_size_words=3, chunk_overlap_words=1)

    with pytest.raises(ValueError, match="chunk text exceeds configured chunk_size_words"):
        build_chunk(text="one two three four", metadata=metadata)


def test_chunk_rejects_naive_created_at() -> None:
    with pytest.raises(ValueError, match="created_at must be timezone-aware"):
        build_chunk(created_at=datetime(2026, 6, 17, 13, 30))


def build_document_payload(text: str | None = None) -> dict[str, object]:
    document_text = text or (
        "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
        "events_sample. "
        "Domain tag: streaming_events. "
        "Event timestamp: 2026-06-17T08:30:00+00:00. "
        "User user_001 performed event product_view for product sku_001."
    )
    return {
        "document_id": "ragdoc_project1_events_sample_evt_sample_001",
        "content_hash": (
            "1a04c5dcdd60e900da199645e43157d9f2fb764053e96e25ad52e5afbf0fc509"
        ),
        "generated_at": "2026-06-17T13:05:46.221833+00:00",
        "metadata": build_metadata().to_dict(),
        "status": "generated",
        "text": document_text,
    }


def test_word_chunking_config_rejects_invalid_bounds() -> None:
    with pytest.raises(ValueError, match="chunk_size_words must be greater than 0"):
        WordChunkingConfig(chunk_size_words=0)

    with pytest.raises(ValueError, match="chunk_overlap_words must be less"):
        WordChunkingConfig(chunk_size_words=10, chunk_overlap_words=10)

    with pytest.raises(ValueError, match="security_classification must not be empty"):
        WordChunkingConfig(security_classification=" ")


def test_document_chunker_returns_single_chunk_for_short_document() -> None:
    chunker = DocumentChunker(
        WordChunkingConfig(chunk_size_words=50, chunk_overlap_words=10),
    )

    chunks = chunker.chunk_document(build_document_payload())

    assert len(chunks) == 1
    assert chunks[0].chunk_id == "chunk_ragdoc_project1_events_sample_evt_sample_001_0000"
    assert chunks[0].metadata.parent_document_id == (
        "ragdoc_project1_events_sample_evt_sample_001"
    )
    assert chunks[0].metadata.source_record_id == "evt_sample_001"
    assert chunks[0].metadata.source_document_hash == (
        "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546"
    )
    assert chunks[0].metadata.security_classification == "internal"
    assert chunks[0].metadata.embedding_model == "not_embedded"


def test_document_chunker_uses_word_overlap_for_long_document() -> None:
    text = " ".join(f"word_{index:02d}" for index in range(12))
    chunker = DocumentChunker(
        WordChunkingConfig(chunk_size_words=5, chunk_overlap_words=2),
    )

    chunks = chunker.chunk_document(build_document_payload(text=text))

    assert [chunk.text for chunk in chunks] == [
        "word_00 word_01 word_02 word_03 word_04",
        "word_03 word_04 word_05 word_06 word_07",
        "word_06 word_07 word_08 word_09 word_10",
        "word_09 word_10 word_11",
    ]
    assert [chunk.metadata.chunk_index for chunk in chunks] == [0, 1, 2, 3]
    assert all(chunk.metadata.chunk_count == 4 for chunk in chunks)
    assert all(chunk.word_count <= 5 for chunk in chunks)


def test_document_chunker_generates_stable_chunk_ids_and_hashes() -> None:
    config = WordChunkingConfig(chunk_size_words=5, chunk_overlap_words=2)

    first = DocumentChunker(config).chunk_document(
        build_document_payload(text="one two three four five six"),
    )
    second = DocumentChunker(config).chunk_document(
        build_document_payload(text="one two three four five six"),
    )

    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert [chunk.chunk_hash for chunk in first] == [
        chunk.chunk_hash for chunk in second
    ]


def test_chunk_document_convenience_function_matches_document_chunker() -> None:
    config = WordChunkingConfig(chunk_size_words=6, chunk_overlap_words=2)
    document = build_document_payload(text="one two three four five six seven")

    direct = chunk_document(document, config)
    via_class = DocumentChunker(config).chunk_document(document)

    assert [chunk.chunk_id for chunk in direct] == [
        chunk.chunk_id for chunk in via_class
    ]
    assert [chunk.chunk_hash for chunk in direct] == [
        chunk.chunk_hash for chunk in via_class
    ]


def test_document_chunker_rejects_missing_required_document_fields() -> None:
    document = build_document_payload()
    document.pop("content_hash")

    with pytest.raises(ValueError, match="content_hash must be a non-empty string"):
        DocumentChunker().chunk_document(document)


def test_document_chunker_rejects_missing_required_metadata_fields() -> None:
    document = build_document_payload()
    metadata = document["metadata"]
    assert isinstance(metadata, dict)
    metadata.pop("source_record_id")

    with pytest.raises(
        ValueError,
        match="metadata.source_record_id must be a non-empty string",
    ):
        DocumentChunker().chunk_document(document)
