"""Tests for deterministic RAG document text templates."""

from __future__ import annotations

from datetime import UTC, datetime

from project5_ai.documents.templates import (
    UNKNOWN_VALUE,
    get_first_present,
    render_source_record_text,
    stringify_value,
)


def test_stringify_value_handles_missing_and_empty_values() -> None:
    assert stringify_value(None) == UNKNOWN_VALUE
    assert stringify_value("") == UNKNOWN_VALUE
    assert stringify_value("   ") == UNKNOWN_VALUE
    assert stringify_value("  valid text  ") == "valid text"


def test_stringify_value_renders_scalars_and_datetimes_stably() -> None:
    timestamp = datetime(2026, 6, 17, 8, 30, tzinfo=UTC)

    assert stringify_value(timestamp) == "2026-06-17T08:30:00+00:00"
    assert stringify_value(True) == "true"
    assert stringify_value(False) == "false"
    assert stringify_value(42) == "42"
    assert stringify_value(12.5) == "12.5"


def test_stringify_value_renders_mapping_with_sorted_keys() -> None:
    value = {"b": 2, "a": 1}

    assert stringify_value(value) == '{"a":1,"b":2}'


def test_stringify_value_preserves_list_order_but_sorts_sets() -> None:
    assert stringify_value(["beta", "alpha", "gamma"]) == "beta, alpha, gamma"
    assert stringify_value(("beta", "alpha", "gamma")) == "beta, alpha, gamma"
    assert stringify_value({"beta", "alpha", "gamma"}) == "alpha, beta, gamma"


def test_get_first_present_returns_first_non_empty_payload_value() -> None:
    payload = {
        "user_id": "   ",
        "customer_id": "customer_123",
        "entity_id": "entity_456",
    }

    value = get_first_present(
        payload=payload,
        keys=("user_id", "customer_id", "entity_id"),
    )

    assert value == "customer_123"


def test_get_first_present_returns_unknown_when_no_value_exists() -> None:
    payload = {"user_id": "   ", "customer_id": None}

    value = get_first_present(
        payload=payload,
        keys=("user_id", "customer_id", "entity_id"),
    )

    assert value == UNKNOWN_VALUE


def test_render_source_record_text_uses_project1_streaming_event_template() -> None:
    record = {
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "domain_tag": "streaming_events",
        "event_timestamp": "2026-06-17T08:30:00+00:00",
        "text": "raw extracted text",
        "payload": {
            "user_id": "user_001",
            "product_id": "sku_001",
            "event_type": "product_view",
        },
    }

    text = render_source_record_text(record)

    assert text == (
        "Project 1 streaming event record evt_sample_001 from events_sample. "
        "Domain tag: streaming_events. "
        "Event timestamp: 2026-06-17T08:30:00+00:00. "
        "User user_001 performed event product_view for product sku_001."
    )


def test_render_source_record_text_uses_project4_ml_template() -> None:
    record = {
        "source_project": "project4",
        "source_system": "local_api",
        "source_entity": "predictions",
        "source_record_id": "prediction_001",
        "domain_tag": "ml_predictions",
        "event_timestamp": "2026-06-17T09:15:00+00:00",
        "payload": {
            "entity_id": "customer_001",
            "model_version": "v002",
            "anomaly_score": 0.1715,
            "is_anomaly": False,
        },
    }

    text = render_source_record_text(record)

    assert text == (
        "Project 4 ML record prediction_001 from predictions. "
        "Domain tag: ml_predictions. "
        "Event timestamp: 2026-06-17T09:15:00+00:00. "
        "Entity customer_001 was evaluated by model version v002. "
        "Anomaly score: 0.1715. "
        "Anomaly flag: false."
    )


def test_render_source_record_text_uses_generic_fallback_template() -> None:
    record = {
        "source_project": "project2",
        "source_system": "lakehouse",
        "source_entity": "campaign_daily_metrics",
        "source_record_id": "campaign_day_001",
        "domain_tag": "marketing",
        "event_timestamp": "2026-06-17T00:00:00+00:00",
        "text": "Campaign campaign_001 generated 120 clicks.",
        "payload": {
            "clicks": 120,
            "campaign_id": "campaign_001",
        },
    }

    text = render_source_record_text(record)

    assert text == (
        "Source record campaign_day_001 from project2.lakehouse.campaign_daily_metrics. "
        "Domain tag: marketing. "
        "Event timestamp: 2026-06-17T00:00:00+00:00. "
        "Extracted source text: Campaign campaign_001 generated 120 clicks.. "
        'Payload: {"campaign_id":"campaign_001","clicks":120}.'
    )


def test_render_source_record_text_handles_non_mapping_payload_safely() -> None:
    record = {
        "source_project": "project1",
        "source_system": "local_file",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_002",
        "domain_tag": "streaming_events",
        "event_timestamp": "2026-06-17T08:31:00+00:00",
        "payload": "not-a-dict",
    }

    text = render_source_record_text(record)

    assert text == (
        "Project 1 streaming event record evt_sample_002 from events_sample. "
        "Domain tag: streaming_events. "
        "Event timestamp: 2026-06-17T08:31:00+00:00. "
        "User unknown performed event unknown for product unknown."
    )
