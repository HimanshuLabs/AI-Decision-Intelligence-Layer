"""Deterministic templates for converting source records into RAG document text."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from typing import Any, Final

from project5_ai.documents.lakehouse_templates import LAKEHOUSE_RENDERERS
from project5_ai.serialization import scalar_to_text
from project5_ai.sources.project2_marts import LAKEHOUSE_SOURCE_PROJECT
from project5_ai.sources.project4_views import (
    DRIFT_VALIDATION_ROLLBACK_VIEW,
    MODEL_METADATA_VIEW,
    PREDICTION_OUTPUTS_VIEW,
)

UNKNOWN_VALUE = "unknown"
PROJECT1_USER_FEATURES_DOMAIN_TAG: Final[str] = "feature_store"
PROJECT1_USER_FEATURES_SOURCE_SYSTEM: Final[str] = "fastapi"
PROJECT1_USER_FEATURES_SOURCE_ENTITY: Final[str] = "user_features"
PROJECT1_USER_FEATURE_LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("User id", "user_id"),
    ("Last event timestamp", "last_event_timestamp"),
    ("Total events", "total_events"),
    ("Page view count", "page_view_count"),
    ("Product view count", "product_view_count"),
    ("Add to cart count", "add_to_cart_count"),
    ("Purchase count", "purchase_count"),
    ("Search count", "search_count"),
    ("Average event price", "avg_event_price"),
    ("Maximum event price", "max_event_price"),
    ("Unique products interacted", "unique_products_interacted"),
    ("Average engagement score", "avg_engagement_score"),
    ("Average purchase probability", "avg_purchase_probability"),
    ("Total spend", "total_spend"),
    ("Session count", "session_count"),
)


def stringify_value(value: Any) -> str:
    """Convert a source value into stable text."""
    if value is None:
        return UNKNOWN_VALUE

    scalar_text = scalar_to_text(value)
    if scalar_text is not None:
        return scalar_text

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
    """Render a Real-time-personalization-pipeline streaming event source record."""
    payload = get_payload(record)

    source_record_id = stringify_value(record.get("source_record_id"))
    source_entity = stringify_value(record.get("source_entity"))
    domain_tag = stringify_value(record.get("domain_tag"))
    event_timestamp = stringify_value(record.get("event_timestamp"))

    user_id = get_first_present(payload, ("user_id", "customer_id", "entity_id"))
    product_id = get_first_present(payload, ("product_id", "sku", "item_id"))
    event_type = get_first_present(payload, ("event_type", "event_name", "action"))

    return (
        f"Real-time-personalization-pipeline streaming event record {source_record_id} from "
        f"{source_entity}. "
        f"Domain tag: {domain_tag}. "
        f"Event timestamp: {event_timestamp}. "
        f"User {user_id} performed event {event_type} for product {product_id}."
    )


def present_value(payload: Mapping[str, Any], key: str) -> str | None:
    """Return stable text for a payload value, or None when it is null or blank."""
    if payload.get(key) is None:
        return None

    text = stringify_value(payload[key])
    return None if text == UNKNOWN_VALUE else text


def labelled_value(label: str, payload: Mapping[str, Any], key: str) -> str | None:
    """Return a "Label: value." sentence, or None when the value is null."""
    value = present_value(payload, key)
    return None if value is None else f"{label}: {value}."


def free_text_value(label: str, payload: Mapping[str, Any], key: str) -> str | None:
    """Return free text as a sentence without doubling its closing punctuation."""
    value = present_value(payload, key)
    if value is None:
        return None

    ending = "" if value.endswith((".", "!", "?")) else "."
    return f"{label}: {value}{ending}"


def join_sentences(sentences: Iterable[str | None]) -> str:
    """Join the sentences that are present, in order."""
    return " ".join(sentence for sentence in sentences if sentence)


def render_project1_user_features(record: Mapping[str, Any]) -> str:
    """Render the features of one Real-time-personalization-pipeline user, as read from its
    feature API.

    The text holds only fields that change when the user's data changes. The
    publish timestamp and the recency in hours, which move on every
    Real-time-personalization-pipeline publish for every user, are not in the record
    payload and not in the text.
    """
    payload = get_payload(record)
    source_record_id = stringify_value(record.get("source_record_id"))
    source_entity = stringify_value(record.get("source_entity"))
    domain_tag = stringify_value(record.get("domain_tag"))

    return join_sentences(
        [
            f"Real-time-personalization-pipeline user feature record {source_record_id} from "
            f"{source_entity}.",
            f"Domain tag: {domain_tag}.",
            *(labelled_value(label, payload, key) for label, key in PROJECT1_USER_FEATURE_LABELS),
        ]
    )


def project4_lineage_sentences(kind: str, record: Mapping[str, Any]) -> list[str | None]:
    """Return the opening sentences shared by every ML-Pipeline-Anomaly-Detection view template."""
    source_record_id = stringify_value(record.get("source_record_id"))
    source_entity = stringify_value(record.get("source_entity"))
    domain_tag = stringify_value(record.get("domain_tag"))

    return [
        f"ML-Pipeline-Anomaly-Detection {kind} {source_record_id} from {source_entity}.",
        f"Domain tag: {domain_tag}.",
        labelled_value("Event timestamp", record, "event_timestamp"),
    ]


def project4_model_sentence(payload: Mapping[str, Any]) -> str | None:
    """Return the model name and version sentence for the parts that are present."""
    model_name = present_value(payload, "model_name")
    model_version = present_value(payload, "model_version")

    if model_name and model_version:
        return f"Model {model_name} version {model_version}."
    if model_version:
        return f"Model version: {model_version}."
    if model_name:
        return f"Model name: {model_name}."
    return None


def render_project4_model_metadata(record: Mapping[str, Any]) -> str:
    """Render one integration.model_metadata row."""
    payload = get_payload(record)

    return join_sentences(
        [
            *project4_lineage_sentences("model registry record", record),
            project4_model_sentence(payload),
            labelled_value("Algorithm", payload, "algorithm"),
            labelled_value("Status", payload, "status"),
            labelled_value("Active", payload, "is_active"),
            labelled_value("Approved for production", payload, "approved_for_prod"),
            labelled_value("Active pointer version", payload, "active_pointer_version"),
            labelled_value("Feature schema version", payload, "feature_schema_version"),
            labelled_value("Dataset snapshot id", payload, "dataset_snapshot_id"),
            labelled_value("Training dataset id", payload, "training_dataset_id"),
            labelled_value("Training started at", payload, "training_started_at"),
            labelled_value("Training finished at", payload, "training_finished_at"),
            labelled_value("Baseline anomaly rate", payload, "baseline_anomaly_rate"),
            labelled_value("Threshold used", payload, "threshold_used"),
            labelled_value("Promoted at", payload, "promoted_at"),
            labelled_value("Archived at", payload, "archived_at"),
            free_text_value("Notes", payload, "notes"),
        ]
    )


def render_project4_prediction_output(record: Mapping[str, Any]) -> str:
    """Render one integration.prediction_outputs row."""
    payload = get_payload(record)
    is_anomaly = payload.get("is_anomaly")
    label = None
    if isinstance(is_anomaly, bool):
        label = f"Prediction label: {'anomaly' if is_anomaly else 'normal'}."

    return join_sentences(
        [
            *project4_lineage_sentences("prediction record", record),
            labelled_value("Prediction source", payload, "prediction_source"),
            labelled_value("Batch run id", payload, "batch_run_id"),
            project4_model_sentence(payload),
            labelled_value("Feature schema version", payload, "feature_schema_version"),
            labelled_value("Dataset snapshot id", payload, "dataset_snapshot_id"),
            labelled_value("Entity type", payload, "entity_type"),
            labelled_value("Entity id", payload, "entity_id"),
            labelled_value("Anomaly score", payload, "anomaly_score"),
            labelled_value("Anomaly flag", payload, "is_anomaly"),
            label,
            labelled_value("Threshold used", payload, "threshold_used"),
            labelled_value("Drift status", payload, "drift_status"),
            labelled_value("Prediction status", payload, "prediction_status"),
            labelled_value("Latency ms", payload, "latency_ms"),
        ]
    )


def render_project4_observability_event(record: Mapping[str, Any]) -> str:
    """Render one integration.drift_validation_rollback row.

    On a rollback row, model_version is the version rolled back to. It is
    labelled as the target so that it is not read as the version that failed.
    """
    payload = get_payload(record)
    from_version = present_value(payload, "from_model_version")
    to_version = present_value(payload, "to_model_version")

    if present_value(payload, "event_type") == "rollback":
        model_sentences = [
            labelled_value("Model name", payload, "model_name"),
            labelled_value("Target model version", payload, "model_version"),
        ]
    else:
        model_sentences = [project4_model_sentence(payload)]

    if from_version and to_version:
        version_sentences: list[str | None] = [
            f"Rollback from model version {from_version} to model version {to_version}."
        ]
    else:
        version_sentences = [
            labelled_value("From model version", payload, "from_model_version"),
            labelled_value("To model version", payload, "to_model_version"),
        ]

    return join_sentences(
        [
            *project4_lineage_sentences("observability event", record),
            labelled_value("Event type", payload, "event_type"),
            labelled_value("Status", payload, "status"),
            labelled_value("Severity", payload, "severity"),
            *version_sentences,
            *model_sentences,
            labelled_value("Subject", payload, "subject"),
            labelled_value("Entity type", payload, "entity_type"),
            labelled_value("Metric name", payload, "metric_name"),
            labelled_value("Metric value", payload, "metric_value"),
            labelled_value("Threshold value", payload, "threshold_value"),
            labelled_value("Triggered by", payload, "triggered_by"),
            free_text_value("Message", payload, "message"),
        ]
    )


PROJECT4_VIEW_RENDERERS: Final[dict[str, Callable[[Mapping[str, Any]], str]]] = {
    MODEL_METADATA_VIEW.domain_tag: render_project4_model_metadata,
    PREDICTION_OUTPUTS_VIEW.domain_tag: render_project4_prediction_output,
    DRIFT_VALIDATION_ROLLBACK_VIEW.domain_tag: render_project4_observability_event,
}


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

    if (
        source_project == "project1"
        and domain_tag == PROJECT1_USER_FEATURES_DOMAIN_TAG
        and stringify_value(record.get("source_system")) == PROJECT1_USER_FEATURES_SOURCE_SYSTEM
        and stringify_value(record.get("source_entity")) == PROJECT1_USER_FEATURES_SOURCE_ENTITY
    ):
        return render_project1_user_features(record)

    if source_project == "project4" and domain_tag in PROJECT4_VIEW_RENDERERS:
        return PROJECT4_VIEW_RENDERERS[domain_tag](record)

    if source_project == LAKEHOUSE_SOURCE_PROJECT and domain_tag in LAKEHOUSE_RENDERERS:
        return LAKEHOUSE_RENDERERS[domain_tag](record)

    return render_generic_record(record)
