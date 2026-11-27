"""Tests for document validation and hashing utilities."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from project5_ai.documents.hashing import (
    canonical_document_hash_payload,
    canonical_json,
    compute_document_content_hash,
    is_sha256_hex,
    sha256_payload,
    sha256_text,
)


def build_generated_document_payload(**overrides) -> dict:
    payload = {
        "content_hash": "a6ad309e4a170afe0a456b8aa4be5e55c8b12a9760f187f8fc61aa5a9841062b",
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
    payload.update(overrides)
    return payload


def test_sha256_text_hashes_utf8_text_deterministically() -> None:
    assert sha256_text("rag-document") == hashlib.sha256(
        b"rag-document"
    ).hexdigest()


def test_canonical_json_is_stable_for_ordered_and_unordered_payloads() -> None:
    first = {
        "b": 2,
        "a": {
            "timestamp": datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
            "amount": Decimal("42.50"),
        },
    }
    second = {
        "a": {
            "amount": Decimal("42.50"),
            "timestamp": datetime(2026, 6, 17, 8, 30, tzinfo=UTC),
        },
        "b": 2,
    }

    assert canonical_json(first) == canonical_json(second)


def test_sha256_payload_is_stable_for_semantically_same_payload() -> None:
    first = {"source_record_id": "evt_sample_001", "domain_tag": "streaming_events"}
    second = {"domain_tag": "streaming_events", "source_record_id": "evt_sample_001"}

    assert sha256_payload(first) == sha256_payload(second)


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        ("a" * 64, True),
        ("A" * 64, False),
        ("g" * 64, False),
        ("a" * 63, False),
        ("a" * 65, False),
        ("", False),
        (None, False),
    ),
)
def test_is_sha256_hex_accepts_only_lowercase_64_character_hex(
    value: object,
    expected: bool,
) -> None:
    assert is_sha256_hex(value) is expected


def test_canonical_document_hash_payload_uses_only_stable_content_fields() -> None:
    document = build_generated_document_payload()

    payload = canonical_document_hash_payload(document)

    assert set(payload) == {"document_id", "text", "metadata", "status"}
    assert "content_hash" not in payload
    assert "generated_at" not in payload
    assert payload["document_id"] == "ragdoc_project1_events_sample_evt_sample_001"
    assert payload["metadata"]["source_record_id"] == "evt_sample_001"


def test_compute_document_content_hash_matches_generated_document_hash() -> None:
    document = build_generated_document_payload()

    assert compute_document_content_hash(document) == document["content_hash"]


def test_compute_document_content_hash_changes_when_document_text_changes() -> None:
    original = build_generated_document_payload()
    changed = build_generated_document_payload(text="Changed text.")

    assert compute_document_content_hash(original) != compute_document_content_hash(changed)


def test_canonical_document_hash_payload_rejects_missing_required_hash_field() -> None:
    document = build_generated_document_payload()
    del document["metadata"]

    with pytest.raises(
        ValueError,
        match="document payload missing required hash fields: metadata",
    ):
        canonical_document_hash_payload(document)
