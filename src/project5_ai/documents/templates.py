"""Deterministic templates for converting source records into RAG document text."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime
from typing import Any

UNKNOWN_VALUE = "unknown"


def stringify_value(value: Any) -> str:
    """Convert a source value into stable text."""
    if value is None:
        return UNKNOWN_VALUE

    if isinstance(value, datetime):
        return value.isoformat()

    if isinstance(value, bool):
        return str(value).lower()

    if isinstance(value, str):
        normalized = value.strip()
        return normalized if normalized else UNKNOWN_VALUE

    if isinstance(value, Mapping):
        return json.dumps(
            dict(value),
            default=str,
            separators=(",", ":"),
            sort_keys=True,
        )

    if isinstance(value, list | tuple):
        values = [stringify_value(item) for item in value]
        return ", ".join(values) if values else UNKNOWN_VALUE

    if isinstance(value, set):
        values = sorted(stringify_value(item) for item in value)
        return ", ".join(values) if values else UNKNOWN_VALUE

    return str(value)


def get_payload(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return a mapping payload from a source record."""
    payload = record.get("payload", {})
    if isinstance(payload, Mapping):
        return payload
    return {}


def get_first_present(
    payload: Mapping[str, Any],
    keys: tuple[str, ...],
    default: str = UNKNOWN_VALUE,
) -> str:
    """Return the first non-empty payload value for the provided keys."""
    for key in keys:
        if key in payload:
            value = stringify_value(payload[key])
            if value != UNKNOWN_VALUE:
                return value
    return default


def render_project1_event(record: Mapping[str, Any]) -> str:
    """Render a Project 1 streaming event source record."""
    payload = get_payload(record)

    source_record_id = stringify_value(record.get("source_record_id"))
    source_entity = stringify_value(record.get("source_entity"))
    domain_tag = stringify_value(record.get("domain_tag"))
    event_timestamp = stringify_value(record.get("event_timestamp"))

    user_id = get_first_present(payload, ("user_id", "customer_id", "entity_id"))
    product_id = get_first_present(payload, ("product_id", "sku", "item_id"))
    event_type = get_first_present(payload, ("event_type", "event_name", "action"))

    return (
        f"Project 1 streaming event record {source_record_id} from {source_entity}. "
        f"Domain tag: {domain_tag}. "
        f"Event timestamp: {event_timestamp}. "
        f"User {user_id} performed event {event_type} for product {product_id}."
    )


def render_project4_ml_record(record: Mapping[str, Any]) -> str:
    """Render a Project 4 ML/anomaly source record."""
    payload = get_payload(record)

    source_record_id = stringify_value(record.get("source_record_id"))
    source_entity = stringify_value(record.get("source_entity"))
    domain_tag = stringify_value(record.get("domain_tag"))
    event_timestamp = stringify_value(record.get("event_timestamp"))

    entity_id = get_first_present(payload, ("entity_id", "user_id", "customer_id"))
    model_version = get_first_present(payload, ("model_version", "active_model_version"))
    anomaly_score = get_first_present(payload, ("anomaly_score", "score"))
    is_anomaly = get_first_present(payload, ("is_anomaly", "anomaly_flag"))

    return (
        f"Project 4 ML record {source_record_id} from {source_entity}. "
        f"Domain tag: {domain_tag}. "
        f"Event timestamp: {event_timestamp}. "
        f"Entity {entity_id} was evaluated by model version {model_version}. "
        f"Anomaly score: {anomaly_score}. "
        f"Anomaly flag: {is_anomaly}."
    )


def render_generic_record(record: Mapping[str, Any]) -> str:
    """Render a generic source record when no specialized template exists."""
    payload = get_payload(record)

    source_project = stringify_value(record.get("source_project"))
    source_system = stringify_value(record.get("source_system"))
    source_entity = stringify_value(record.get("source_entity"))
    source_record_id = stringify_value(record.get("source_record_id"))
    domain_tag = stringify_value(record.get("domain_tag"))
    event_timestamp = stringify_value(record.get("event_timestamp"))
    source_text = stringify_value(record.get("text"))

    payload_text = json.dumps(
        dict(payload),
        default=str,
        separators=(",", ":"),
        sort_keys=True,
    )

    return (
        f"Source record {source_record_id} from {source_project}.{source_system}.{source_entity}. "
        f"Domain tag: {domain_tag}. "
        f"Event timestamp: {event_timestamp}. "
        f"Extracted source text: {source_text}. "
        f"Payload: {payload_text}."
    )


def render_source_record_text(record: Mapping[str, Any]) -> str:
    """Render deterministic RAG text for an extracted source record."""
    source_project = stringify_value(record.get("source_project"))
    domain_tag = stringify_value(record.get("domain_tag"))

    if source_project == "project1" and domain_tag in {
        "streaming_events",
        "personalization",
        "user_events",
    }:
        return render_project1_event(record)

    if source_project == "project4" and domain_tag in {
        "ml_predictions",
        "anomaly_detection",
        "model_monitoring",
    }:
        return render_project4_ml_record(record)

    return render_generic_record(record)
