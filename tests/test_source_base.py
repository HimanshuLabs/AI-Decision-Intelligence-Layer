"""Tests for source extraction base contracts."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from project5_ai.sources.base import (
    ExtractedSourceRecord,
    ExtractionStatus,
    failed_extraction,
    skipped_extraction,
    successful_extraction,
)


def build_record(**overrides) -> ExtractedSourceRecord:
    values = {
        "source_id": "project1.postgres.user_features",
        "source_project": "project1",
        "source_system": "postgres",
        "source_entity": "user_features",
        "source_record_id": "user_001",
        "domain_tag": "personalization",
        "schema_version": "source_schema_v001",
        "payload": {"user_id": "user_001", "feature_count": 12},
        "text": "User user_001 has 12 personalization features.",
        "event_timestamp": datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        "ingestion_timestamp": datetime(2026, 6, 17, 9, 0, tzinfo=UTC),
        "pipeline_run_id": "local_probe_001",
        "extraction_metadata": {"adapter": "postgres"},
    }
    values.update(overrides)
    return ExtractedSourceRecord(**values)


def test_extracted_source_record_preserves_lineage_metadata() -> None:
    record = build_record()

    metadata = record.to_source_metadata()

    assert metadata["source_id"] == "project1.postgres.user_features"
    assert metadata["source_project"] == "project1"
    assert metadata["source_system"] == "postgres"
    assert metadata["source_entity"] == "user_features"
    assert metadata["source_record_id"] == "user_001"
    assert metadata["domain_tag"] == "personalization"
    assert metadata["schema_version"] == "source_schema_v001"
    assert metadata["event_timestamp"] == "2026-06-17T08:30:00+00:00"
    assert metadata["ingestion_timestamp"] == "2026-06-17T09:00:00+00:00"
    assert metadata["pipeline_run_id"] == "local_probe_001"
    assert metadata["document_hash"] == record.document_hash
    assert len(record.document_hash) == 64


def test_document_hash_is_stable_for_same_content() -> None:
    first = build_record()
    second = build_record()
    changed = build_record(text="User user_001 has changed personalization features.")

    assert first.document_hash == second.document_hash
    assert first.document_hash != changed.document_hash


def test_extracted_source_record_is_immutable() -> None:
    record = build_record()

    with pytest.raises(FrozenInstanceError):
        record.text = "changed"  # type: ignore[misc]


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
        "text",
    ),
)
def test_extracted_source_record_rejects_empty_required_fields(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_record(**{field_name: "   "})


def test_extracted_source_record_rejects_naive_event_timestamp() -> None:
    with pytest.raises(ValueError, match="event_timestamp must be timezone-aware"):
        build_record(event_timestamp=datetime(2026, 6, 17, 8, 30))


def test_extracted_source_record_rejects_naive_ingestion_timestamp() -> None:
    with pytest.raises(ValueError, match="ingestion_timestamp must be timezone-aware"):
        build_record(ingestion_timestamp=datetime(2026, 6, 17, 9, 0))


def test_successful_extraction_result_is_usable_for_indexing() -> None:
    record = build_record()
    result = successful_extraction(
        source_id="project1.postgres.user_features",
        records=[record],
    )

    assert result.status is ExtractionStatus.SUCCESS
    assert result.is_successful is True
    assert result.is_usable_for_indexing is True
    assert result.record_count == 1
    assert result.records == (record,)
    assert result.message == "Extraction completed."


def test_skipped_extraction_result_is_not_usable_for_indexing() -> None:
    result = skipped_extraction(
        source_id="project2_project3.postgres.marketing_analytics",
        message="Source port is unavailable.",
    )

    assert result.status is ExtractionStatus.SKIPPED
    assert result.is_successful is False
    assert result.is_usable_for_indexing is False
    assert result.record_count == 0


def test_failed_extraction_result_captures_error_type() -> None:
    error = TimeoutError("connection timed out")

    result = failed_extraction(
        source_id="project4.postgres.project4_ml",
        message="Extraction failed.",
        error=error,
    )

    assert result.status is ExtractionStatus.FAILED
    assert result.is_successful is False
    assert result.is_usable_for_indexing is False
    assert result.record_count == 0
    assert result.error_type == "TimeoutError"
