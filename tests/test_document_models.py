"""Tests for RAG document models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from project5_ai.documents.models import (
    DocumentStatus,
    RagDocument,
    RagDocumentMetadata,
)


def build_metadata(**overrides) -> RagDocumentMetadata:
    values = {
        "source_id": "project1.files.events_sample",
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "domain_tag": "streaming_events",
        "schema_version": "source_schema_v001",
        "source_document_hash": "a" * 64,
        "event_timestamp": datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        "ingestion_timestamp": datetime(2026, 6, 17, 12, 30, tzinfo=UTC),
        "pipeline_run_id": "local_project1_adapter",
        "extra": {"event_type": "product_view"},
    }
    values.update(overrides)
    return RagDocumentMetadata(**values)


def build_document(**overrides) -> RagDocument:
    values = {
        "document_id": "ragdoc_project1_events_evt_sample_001",
        "text": "User user_001 viewed product sku_001 in the Real-time-personalization-pipeline "
            "streaming event sample.",
        "metadata": build_metadata(),
        "generated_at": datetime(2026, 6, 17, 12, 35, tzinfo=UTC),
    }
    values.update(overrides)
    return RagDocument(**values)


def test_document_status_values_are_explicit() -> None:
    assert DocumentStatus.GENERATED == "generated"
    assert DocumentStatus.SKIPPED == "skipped"
    assert DocumentStatus.INVALID == "invalid"


def test_rag_document_metadata_preserves_required_lineage_fields() -> None:
    metadata = build_metadata()

    payload = metadata.to_dict()

    assert payload["source_id"] == "project1.files.events_sample"
    assert payload["source_project"] == "project1"
    assert payload["source_system"] == "local_file"
    assert payload["source_entity"] == "events_sample"
    assert payload["source_record_id"] == "evt_sample_001"
    assert payload["domain_tag"] == "streaming_events"
    assert payload["schema_version"] == "source_schema_v001"
    assert payload["source_document_hash"] == "a" * 64
    assert payload["event_timestamp"] == "2026-06-17T08:30:00+00:00"
    assert payload["ingestion_timestamp"] == "2026-06-17T12:30:00+00:00"
    assert payload["pipeline_run_id"] == "local_project1_adapter"
    assert payload["embedding_model"] == "not_embedded"
    assert payload["embedding_model_version"] == "not_embedded"
    assert payload["extra"] == {"event_type": "product_view"}


def test_rag_document_serializes_with_content_hash() -> None:
    document = build_document()

    payload = document.to_dict()

    assert payload["document_id"] == "ragdoc_project1_events_evt_sample_001"
    assert payload["status"] == "generated"
    assert payload["text"].startswith("User user_001 viewed product sku_001")
    assert payload["generated_at"] == "2026-06-17T12:35:00+00:00"
    assert payload["content_hash"] == document.content_hash
    assert len(document.content_hash) == 64
    assert payload["metadata"]["source_record_id"] == "evt_sample_001"


def test_rag_document_content_hash_is_stable_for_same_content() -> None:
    first = build_document()
    second = build_document()
    changed = build_document(text="Changed document text.")

    assert first.content_hash == second.content_hash
    assert first.content_hash != changed.content_hash


def test_rag_document_is_immutable() -> None:
    document = build_document()

    with pytest.raises(FrozenInstanceError):
        document.text = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    "field_name",
    (
        "source_id",
        "source_project",
        "source_system",
        "source_entity",
        "source_record_id",
        "domain_tag",
        "schema_version",
        "source_document_hash",
        "embedding_model",
        "embedding_model_version",
    ),
)
def test_rag_document_metadata_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_metadata(**{field_name: "   "})


def test_rag_document_metadata_rejects_naive_event_timestamp() -> None:
    with pytest.raises(ValueError, match="event_timestamp must be timezone-aware"):
        build_metadata(event_timestamp=datetime(2026, 6, 17, 8, 30))


def test_rag_document_metadata_rejects_naive_ingestion_timestamp() -> None:
    with pytest.raises(ValueError, match="ingestion_timestamp must be timezone-aware"):
        build_metadata(ingestion_timestamp=datetime(2026, 6, 17, 12, 30))


@pytest.mark.parametrize("field_name", ("document_id", "text"))
def test_rag_document_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_document(**{field_name: "   "})


def test_rag_document_rejects_naive_generated_at() -> None:
    with pytest.raises(ValueError, match="generated_at must be timezone-aware"):
        build_document(generated_at=datetime(2026, 6, 17, 12, 35))
