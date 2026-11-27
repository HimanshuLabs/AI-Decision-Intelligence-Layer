"""Tests for generated RAG document payload validation."""

from __future__ import annotations

from typing import Any

from project5_ai.documents.hashing import compute_document_content_hash
from project5_ai.documents.validation import validate_generated_document


def build_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "document_id": "ragdoc_project1_events_sample_evt_sample_001",
        "generated_at": "2026-06-17T13:05:46.221833+00:00",
        "metadata": {
            "domain_tag": "streaming_events",
            "embedding_model": "not_embedded",
            "embedding_model_version": "not_embedded",
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "extra": {
                "source_text": (
                    "User user_001 viewed product sku_001 in the "
                    "Real-time-personalization-pipeline "
                    "streaming event sample."
                )
            },
            "ingestion_timestamp": "2026-06-17T12:29:11.540841+00:00",
            "pipeline_run_id": "local_project1_adapter",
            "schema_version": "source_schema_v001",
            "source_document_hash": (
                "24cf5dfc6f45ebdbf678d5f6aa5de390b5e162f36e374eb1534eeb3aff492546"
            ),
            "source_entity": "events_sample",
            "source_id": "project1.files.events_sample",
            "source_project": "project1",
            "source_record_id": "evt_sample_001",
            "source_system": "local_file",
        },
        "status": "generated",
        "text": (
            "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
            "events_sample. "
            "Domain tag: streaming_events. Event timestamp: "
            "2026-06-17T08:30:00+00:00. User user_001 performed event "
            "product_view for product sku_001."
        ),
    }

    content_hash_override = overrides.pop("content_hash", None)
    payload.update(overrides)

    if content_hash_override is None:
        payload["content_hash"] = compute_document_content_hash(payload)
    else:
        payload["content_hash"] = content_hash_override

    return payload


def issue_codes(document: dict[str, Any]) -> set[str]:
    result = validate_generated_document(document)
    return {issue.code for issue in result.issues}


def test_validate_generated_document_accepts_valid_payload() -> None:
    document = build_payload()

    result = validate_generated_document(document)

    assert result.is_valid is True
    assert result.document_id == "ragdoc_project1_events_sample_evt_sample_001"
    assert result.errors == ()


def test_validate_generated_document_rejects_missing_top_level_field() -> None:
    document = build_payload()
    del document["status"]

    result = validate_generated_document(document)

    assert result.is_valid is False
    assert "missing_required_field" in {issue.code for issue in result.errors}


def test_validate_generated_document_rejects_empty_document_id() -> None:
    document = build_payload(document_id="   ")

    result = validate_generated_document(document)

    assert result.is_valid is False
    assert result.document_id is None
    assert "empty_required_field" in issue_codes(document)


def test_validate_generated_document_rejects_empty_text() -> None:
    document = build_payload(text="   ")

    assert "empty_text" in issue_codes(document)


def test_validate_generated_document_rejects_invalid_status() -> None:
    document = build_payload(status="draft")

    assert "invalid_status" in issue_codes(document)


def test_validate_generated_document_rejects_invalid_content_hash_format() -> None:
    document = build_payload(content_hash="not-a-sha256")

    assert "invalid_sha256" in issue_codes(document)


def test_validate_generated_document_detects_content_hash_mismatch() -> None:
    document = build_payload()
    document["text"] = "Changed after hashing."

    assert "content_hash_mismatch" in issue_codes(document)


def test_validate_generated_document_rejects_non_mapping_metadata() -> None:
    document = build_payload(metadata="not-metadata")

    assert "invalid_metadata" in issue_codes(document)


def test_validate_generated_document_rejects_missing_required_metadata() -> None:
    document = build_payload()
    del document["metadata"]["source_record_id"]

    assert "missing_required_field" in issue_codes(document)


def test_validate_generated_document_rejects_invalid_source_hash() -> None:
    document = build_payload()
    document["metadata"]["source_document_hash"] = "bad-hash"

    assert "invalid_sha256" in issue_codes(document)


def test_validate_generated_document_rejects_naive_generated_at() -> None:
    document = build_payload(generated_at="2026-06-17T13:05:46")

    assert "naive_timestamp" in issue_codes(document)


def test_validate_generated_document_allows_null_event_timestamp() -> None:
    metadata = dict(build_payload()["metadata"])
    metadata["event_timestamp"] = None
    document = build_payload(metadata=metadata)

    result = validate_generated_document(document)

    assert result.is_valid is True


def test_validate_generated_document_rejects_empty_pipeline_run_id() -> None:
    metadata = dict(build_payload()["metadata"])
    metadata["pipeline_run_id"] = "   "
    document = build_payload(metadata=metadata)

    assert "empty_pipeline_run_id" in issue_codes(document)


def test_validate_generated_document_rejects_non_mapping_extra_metadata() -> None:
    metadata = dict(build_payload()["metadata"])
    metadata["extra"] = "not-an-object"
    document = build_payload(metadata=metadata)

    assert "invalid_metadata_extra" in issue_codes(document)
