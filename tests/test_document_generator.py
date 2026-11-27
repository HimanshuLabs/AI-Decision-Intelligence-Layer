"""Tests for RAG document generation from extracted source records."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from project5_ai.documents.generator import (
    build_document_id,
    generate_rag_document,
    generate_rag_documents,
    parse_datetime_value,
)


def build_source_record(**overrides):
    values = {
        "source_id": "project1.files.events_sample",
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "domain_tag": "streaming_events",
        "schema_version": "source_schema_v001",
        "document_hash": "a" * 64,
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
        "pipeline_run_id": "local_project1_adapter",
        "text": "raw extracted text",
        "payload": {
            "user_id": "user_001",
            "product_id": "sku_001",
            "event_type": "product_view",
        },
    }
    values.update(overrides)
    return values


def test_build_document_id_is_stable_and_safe() -> None:
    record = build_source_record(
        source_project="Project-1",
        source_entity="events.sample",
        source_record_id="evt/sample/001",
    )

    assert build_document_id(record) == "ragdoc_project_1_events_sample_evt_sample_001"


def test_generate_rag_document_preserves_source_lineage_metadata() -> None:
    document = generate_rag_document(build_source_record())

    assert document.document_id == "ragdoc_project1_events_sample_evt_sample_001"
    assert document.metadata.source_id == "project1.files.events_sample"
    assert document.metadata.source_project == "project1"
    assert document.metadata.source_system == "local_file"
    assert document.metadata.source_entity == "events_sample"
    assert document.metadata.source_record_id == "evt_sample_001"
    assert document.metadata.domain_tag == "streaming_events"
    assert document.metadata.schema_version == "source_schema_v001"
    assert document.metadata.source_document_hash == "a" * 64
    assert document.metadata.pipeline_run_id == "local_project1_adapter"
    assert document.metadata.embedding_model == "not_embedded"
    assert document.metadata.embedding_model_version == "not_embedded"
    assert document.metadata.extra == {"source_text": "raw extracted text"}


def test_generate_rag_document_uses_project1_template_text() -> None:
    document = generate_rag_document(build_source_record())

    assert document.text == (
        "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
        "events_sample. "
        "Domain tag: streaming_events. "
        "Event timestamp: 2026-06-17T08:30:00+00:00. "
        "User user_001 performed event product_view for product sku_001."
    )
    assert len(document.content_hash) == 64


def test_generate_rag_document_parses_timezone_aware_timestamps() -> None:
    document = generate_rag_document(build_source_record())

    assert document.metadata.event_timestamp == datetime(
        2026,
        6,
        17,
        8,
        30,
        tzinfo=UTC,
    )
    assert document.metadata.ingestion_timestamp == datetime(
        2026,
        6,
        17,
        12,
        30,
        tzinfo=UTC,
    )


def test_parse_datetime_value_accepts_z_suffix() -> None:
    parsed = parse_datetime_value("2026-06-17T08:30:00Z", "event_timestamp")

    assert parsed == datetime(2026, 6, 17, 8, 30, tzinfo=UTC)


def test_generate_rag_documents_generates_batch_in_order() -> None:
    records = [
        build_source_record(source_record_id="evt_sample_001"),
        build_source_record(source_record_id="evt_sample_002"),
    ]

    documents = generate_rag_documents(records)

    assert [document.document_id for document in documents] == [
        "ragdoc_project1_events_sample_evt_sample_001",
        "ragdoc_project1_events_sample_evt_sample_002",
    ]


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
        "document_hash",
        "ingestion_timestamp",
    ),
)
def test_generate_rag_document_rejects_missing_required_fields(field_name: str) -> None:
    record = build_source_record()
    record.pop(field_name)

    with pytest.raises(ValueError, match=f"{field_name} must"):
        generate_rag_document(record)


def test_generate_rag_document_allows_missing_event_timestamp() -> None:
    document = generate_rag_document(build_source_record(event_timestamp=None))

    assert document.metadata.event_timestamp is None


def test_generate_rag_document_rejects_naive_event_timestamp() -> None:
    record = build_source_record(event_timestamp="2026-06-17T08:30:00")

    with pytest.raises(ValueError, match="event_timestamp must be timezone-aware"):
        generate_rag_document(record)


def test_generate_rag_document_rejects_naive_ingestion_timestamp() -> None:
    record = build_source_record(ingestion_timestamp="2026-06-17T12:30:00")

    with pytest.raises(ValueError, match="ingestion_timestamp must be timezone-aware"):
        generate_rag_document(record)
