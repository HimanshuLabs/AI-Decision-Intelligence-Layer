"""Tests for deterministic RAG document text templates."""

from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID

import pytest

from project5_ai.documents.templates import (
    PROJECT4_VIEW_RENDERERS,
    UNKNOWN_VALUE,
    get_first_present,
    render_source_record_text,
    stringify_value,
)
from project5_ai.sources.project4_views import PROJECT4_VIEWS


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
        "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
        "events_sample. "
        "Domain tag: streaming_events. "
        "Event timestamp: 2026-06-17T08:30:00+00:00. "
        "User user_001 performed event product_view for product sku_001."
    )


PROJECT4_LINEAGE_KEYS = (
    "source_project",
    "source_system",
    "source_entity",
    "source_record_id",
    "domain_tag",
    "event_timestamp",
    "schema_version",
)

# Rows shaped like the live ML-Pipeline-Anomaly-Detection integration views. Structural values
# (versions, statuses, flags, ids, timestamps, nulls) repeat rows read through
# the views. Free text (notes, message, triggered_by) is reworded, and the
# prediction row is illustrative.
MODEL_PRODUCTION_ROW = {
    "source_project": "project4",
    "source_system": "postgresql",
    "source_entity": "model_metadata",
    "source_record_id": "isolation_forest:v004",
    "event_timestamp": "2026-11-16T04:18:54.069261+00:00",
    "schema_version": "project4.integration.v1",
    "domain_tag": "ml_model_registry",
    "recorded_at": "2026-11-15T02:06:46.696955+00:00",
    "model_id": "819e1307-b032-5b99-9af9-18fca2b3fd87",
    "model_name": "isolation_forest",
    "model_version": "v004",
    "algorithm": "IsolationForest",
    "status": "production",
    "approved_for_prod": True,
    "is_active": True,
    "active_pointer_version": 4,
    "feature_schema_version": "feature_schema_v003",
    "dataset_snapshot_id": "real_source_20261115T010701Z",
    "training_dataset_id": None,
    "training_started_at": "2026-11-15T02:06:41.82203+00:00",
    "training_finished_at": "2026-11-15T02:06:45.795166+00:00",
    "baseline_anomaly_rate": 0.05071884984025559,
    "threshold_used": None,
    "promoted_at": "2026-11-16T04:18:54.069261+00:00",
    "archived_at": None,
    "notes": "Promoted the segmented model with one IsolationForest per entity type",
}
MODEL_ROLLED_BACK_ROW = {
    **MODEL_PRODUCTION_ROW,
    "source_record_id": "isolation_forest:v005",
    "event_timestamp": "2026-11-16T04:08:35.354372+00:00",
    "recorded_at": "2026-11-16T03:54:58.80754+00:00",
    "model_id": "5f6b82bc-cec4-5052-a2c2-5d810ad1df3e",
    "model_version": "v005",
    "status": "rolled_back",
    "is_active": False,
    "active_pointer_version": None,
    "dataset_snapshot_id": "real_source_20261116T035043Z",
    "training_dataset_id": "64e7a3c0-bd07-5f74-95f5-71cc9e494e1b",
    "training_started_at": "2026-11-16T03:54:52.321257+00:00",
    "training_finished_at": "2026-11-16T03:54:56.202775+00:00",
    "promoted_at": "2026-11-16T04:08:35.354372+00:00",
    "notes": "Promoted ahead of the first rollback exercise",
}
MODEL_RETIRED_ROW = {
    **MODEL_PRODUCTION_ROW,
    "source_record_id": "isolation_forest:v003",
    "event_timestamp": "2026-11-15T01:08:24.260419+00:00",
    "recorded_at": "2026-11-15T01:08:24.260419+00:00",
    "model_id": "ef6fdf22-58dd-533f-a717-eebf47065c06",
    "model_version": "v003",
    "status": "retired",
    "approved_for_prod": False,
    "is_active": False,
    "active_pointer_version": None,
    "feature_schema_version": "feature_schema_v002",
    "training_started_at": "2026-11-15T01:08:23.306002+00:00",
    "training_finished_at": "2026-11-15T01:08:23.990412+00:00",
    "baseline_anomaly_rate": 0.050319488817891375,
    "promoted_at": None,
    "notes": "Superseded because a single model learned the entity type",
}
MODEL_ARCHIVED_ROW = {
    **MODEL_PRODUCTION_ROW,
    "source_record_id": "isolation_forest:v002",
    "event_timestamp": "2026-06-10T07:01:28.971798+00:00",
    "recorded_at": "2026-06-10T07:01:28.971274+00:00",
    "model_id": "a4ffc1d7-b834-5e7f-841e-92bfb982dd09",
    "model_version": "v002",
    "status": "archived",
    "is_active": False,
    "active_pointer_version": None,
    "feature_schema_version": "feature_schema_v001",
    "dataset_snapshot_id": "real_source_20260610T060738Z",
    "training_started_at": "2026-06-10T06:42:28.719249+00:00",
    "training_finished_at": "2026-06-10T06:42:29.755088+00:00",
    "baseline_anomaly_rate": 0.05002985074626866,
    "promoted_at": "2026-06-10T07:01:28.971798+00:00",
    "archived_at": "2026-11-15T02:47:07.956862+00:00",
    "notes": "Promoted as production after training on real upstream sources.",
}
DRIFT_ROW = {
    "source_project": "project4",
    "source_system": "postgresql",
    "source_entity": "drift_validation_rollback",
    "source_record_id": "d86d968d-1060-4a13-acd9-215dbcec262b",
    "event_timestamp": "2026-11-15T03:56:35.857156+00:00",
    "schema_version": "project4.integration.v1",
    "domain_tag": "ml_observability",
    "recorded_at": "2026-11-15T03:56:35.968352+00:00",
    "event_type": "drift",
    "model_name": "isolation_forest",
    "model_version": "v004",
    "status": "normal",
    "severity": None,
    "subject": "ad_platform_conversions",
    "message": "Compared the current feature statistics against the training baseline.",
    "metric_name": "mean_delta_percent",
    "metric_value": 0.0,
    "threshold_value": 0.3,
    "from_model_version": None,
    "to_model_version": None,
    "triggered_by": None,
    "entity_type": "campaign",
}
ROLLBACK_ROW = {
    **DRIFT_ROW,
    "source_record_id": "rollback_4131556232024bc0899cd38bd2decad3",
    "event_timestamp": "2026-11-16T04:18:54.068954+00:00",
    "recorded_at": "2026-11-16T04:18:54.446485+00:00",
    "event_type": "rollback",
    "status": "applied",
    "subject": "v005 -> v004",
    "message": "Rolled the active model back to the previous version",
    "metric_name": None,
    "metric_value": None,
    "threshold_value": None,
    "from_model_version": "v005",
    "to_model_version": "v004",
    "triggered_by": "operator",
    "entity_type": None,
}
PREDICTION_ROW = {
    "source_project": "project4",
    "source_system": "postgresql",
    "source_entity": "prediction_outputs",
    "source_record_id": "0b7c2f6e-5a41-4c1e-9f0d-3f2a9d6c8e11",
    "event_timestamp": "2026-11-16T04:20:11.512004+00:00",
    "schema_version": "project4.integration.v1",
    "domain_tag": "anomaly_predictions",
    "recorded_at": "2026-11-16T04:20:11.530118+00:00",
    "prediction_source": "online",
    "batch_run_id": None,
    "model_name": "isolation_forest",
    "model_version": "v004",
    "feature_schema_version": "feature_schema_v003",
    "dataset_snapshot_id": "real_source_20261115T010701Z",
    "entity_type": "campaign",
    "entity_id": "campaign_0007",
    "anomaly_score": 0.6412,
    "is_anomaly": True,
    "threshold_used": 0.6,
    "drift_status": "normal",
    "prediction_status": "success",
    "latency_ms": 12.4,
    "feature_payload_hash": "a3" * 32,
}

PROJECT4_RENDER_CASES = (
    pytest.param(
        MODEL_PRODUCTION_ROW,
        (
            "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v004 from "
            "model_metadata.",
            "Domain tag: ml_model_registry.",
            "Event timestamp: 2026-11-16T04:18:54.069261+00:00.",
            "Model isolation_forest version v004.",
            "Algorithm: IsolationForest.",
            "Status: production.",
            "Active: true.",
            "Approved for production: true.",
            "Active pointer version: 4.",
            "Feature schema version: feature_schema_v003.",
            "Dataset snapshot id: real_source_20261115T010701Z.",
            "Training started at: 2026-11-15T02:06:41.82203+00:00.",
            "Training finished at: 2026-11-15T02:06:45.795166+00:00.",
            "Baseline anomaly rate: 0.05071884984025559.",
            "Promoted at: 2026-11-16T04:18:54.069261+00:00.",
            "Notes: Promoted the segmented model with one IsolationForest per entity type.",
        ),
        id="model-production",
    ),
    pytest.param(
        MODEL_ROLLED_BACK_ROW,
        (
            "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v005 from "
            "model_metadata.",
            "Domain tag: ml_model_registry.",
            "Event timestamp: 2026-11-16T04:08:35.354372+00:00.",
            "Model isolation_forest version v005.",
            "Algorithm: IsolationForest.",
            "Status: rolled_back.",
            "Active: false.",
            "Approved for production: true.",
            "Feature schema version: feature_schema_v003.",
            "Dataset snapshot id: real_source_20261116T035043Z.",
            "Training dataset id: 64e7a3c0-bd07-5f74-95f5-71cc9e494e1b.",
            "Training started at: 2026-11-16T03:54:52.321257+00:00.",
            "Training finished at: 2026-11-16T03:54:56.202775+00:00.",
            "Baseline anomaly rate: 0.05071884984025559.",
            "Promoted at: 2026-11-16T04:08:35.354372+00:00.",
            "Notes: Promoted ahead of the first rollback exercise.",
        ),
        id="model-rolled-back",
    ),
    pytest.param(
        MODEL_RETIRED_ROW,
        (
            "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v003 from "
            "model_metadata.",
            "Domain tag: ml_model_registry.",
            "Event timestamp: 2026-11-15T01:08:24.260419+00:00.",
            "Model isolation_forest version v003.",
            "Algorithm: IsolationForest.",
            "Status: retired.",
            "Active: false.",
            "Approved for production: false.",
            "Feature schema version: feature_schema_v002.",
            "Dataset snapshot id: real_source_20261115T010701Z.",
            "Training started at: 2026-11-15T01:08:23.306002+00:00.",
            "Training finished at: 2026-11-15T01:08:23.990412+00:00.",
            "Baseline anomaly rate: 0.050319488817891375.",
            "Notes: Superseded because a single model learned the entity type.",
        ),
        id="model-retired",
    ),
    pytest.param(
        MODEL_ARCHIVED_ROW,
        (
            "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v002 from "
            "model_metadata.",
            "Domain tag: ml_model_registry.",
            "Event timestamp: 2026-06-10T07:01:28.971798+00:00.",
            "Model isolation_forest version v002.",
            "Algorithm: IsolationForest.",
            "Status: archived.",
            "Active: false.",
            "Approved for production: true.",
            "Feature schema version: feature_schema_v001.",
            "Dataset snapshot id: real_source_20260610T060738Z.",
            "Training started at: 2026-06-10T06:42:28.719249+00:00.",
            "Training finished at: 2026-06-10T06:42:29.755088+00:00.",
            "Baseline anomaly rate: 0.05002985074626866.",
            "Promoted at: 2026-06-10T07:01:28.971798+00:00.",
            "Archived at: 2026-11-15T02:47:07.956862+00:00.",
            "Notes: Promoted as production after training on real upstream sources.",
        ),
        id="model-archived",
    ),
    pytest.param(
        DRIFT_ROW,
        (
            "ML-Pipeline-Anomaly-Detection observability event "
            "d86d968d-1060-4a13-acd9-215dbcec262b "
            "from drift_validation_rollback.",
            "Domain tag: ml_observability.",
            "Event timestamp: 2026-11-15T03:56:35.857156+00:00.",
            "Event type: drift.",
            "Status: normal.",
            "Model isolation_forest version v004.",
            "Subject: ad_platform_conversions.",
            "Entity type: campaign.",
            "Metric name: mean_delta_percent.",
            "Metric value: 0.0.",
            "Threshold value: 0.3.",
            "Message: Compared the current feature statistics against the training baseline.",
        ),
        id="drift-event",
    ),
    pytest.param(
        ROLLBACK_ROW,
        (
            "ML-Pipeline-Anomaly-Detection observability event "
            "rollback_4131556232024bc0899cd38bd2decad3 "
            "from drift_validation_rollback.",
            "Domain tag: ml_observability.",
            "Event timestamp: 2026-11-16T04:18:54.068954+00:00.",
            "Event type: rollback.",
            "Status: applied.",
            "Rollback from model version v005 to model version v004.",
            "Model name: isolation_forest.",
            "Target model version: v004.",
            "Subject: v005 -> v004.",
            "Triggered by: operator.",
            "Message: Rolled the active model back to the previous version.",
        ),
        id="rollback-event",
    ),
    pytest.param(
        PREDICTION_ROW,
        (
            "ML-Pipeline-Anomaly-Detection prediction record 0b7c2f6e-5a41-4c1e-9f0d-3f2a9d6c8e11 "
            "from prediction_outputs.",
            "Domain tag: anomaly_predictions.",
            "Event timestamp: 2026-11-16T04:20:11.512004+00:00.",
            "Prediction source: online.",
            "Model isolation_forest version v004.",
            "Feature schema version: feature_schema_v003.",
            "Dataset snapshot id: real_source_20261115T010701Z.",
            "Entity type: campaign.",
            "Entity id: campaign_0007.",
            "Anomaly score: 0.6412.",
            "Anomaly flag: true.",
            "Prediction label: anomaly.",
            "Threshold used: 0.6.",
            "Drift status: normal.",
            "Prediction status: success.",
            "Latency ms: 12.4.",
        ),
        id="prediction",
    ),
)
PROJECT4_SAMPLE_ROWS = tuple(case.values[0] for case in PROJECT4_RENDER_CASES)


def build_project4_record(row: dict[str, object]) -> dict[str, object]:
    """Build a source record the way a view row is carried: lineage plus payload."""
    return {**{key: row[key] for key in PROJECT4_LINEAGE_KEYS}, "payload": dict(row)}


def to_native_types(row: dict[str, object]) -> dict[str, object]:
    """Convert a sample row to the Python types a PostgreSQL driver returns."""
    view = next(view for view in PROJECT4_VIEWS if view.domain_tag == row["domain_tag"])
    converters = {
        "timestamp with time zone": lambda value: datetime.fromisoformat(value),
        "numeric": lambda value: Decimal(str(value)),
        "uuid": lambda value: UUID(value),
    }
    native: dict[str, object] = {}
    for column in view.columns:
        value = row[column.name]
        convert = converters.get(column.data_type)
        native[column.name] = value if value is None or convert is None else convert(value)
    return native


@pytest.mark.parametrize(("row", "expected_sentences"), PROJECT4_RENDER_CASES)
def test_project4_view_templates_render_rows_shaped_like_the_real_views(
    row: dict[str, object],
    expected_sentences: tuple[str, ...],
) -> None:
    text = render_source_record_text(build_project4_record(row))

    assert text == " ".join(expected_sentences)


def test_project4_view_templates_render_native_python_types_as_plain_text() -> None:
    model = to_native_types(MODEL_ROLLED_BACK_ROW)
    prediction = to_native_types(PREDICTION_ROW)
    rollback = to_native_types(ROLLBACK_ROW)

    assert isinstance(model["event_timestamp"], datetime)
    assert model["event_timestamp"].tzinfo is not None
    assert isinstance(model["training_dataset_id"], UUID)
    assert isinstance(model["baseline_anomaly_rate"], Decimal)
    assert isinstance(prediction["anomaly_score"], Decimal)
    assert prediction["is_anomaly"] is True
    assert rollback["metric_value"] is None

    texts = [
        render_source_record_text(build_project4_record(row))
        for row in (model, prediction, rollback)
    ]

    for text in texts:
        assert "None" not in text
        assert "Decimal(" not in text
        assert "UUID(" not in text
        assert "datetime" not in text

    model_text, prediction_text, rollback_text = texts
    assert "Event timestamp: 2026-11-16T04:08:35.354372+00:00." in model_text
    assert "Training dataset id: 64e7a3c0-bd07-5f74-95f5-71cc9e494e1b." in model_text
    assert "Baseline anomaly rate: 0.05071884984025559." in model_text
    assert "Active: false." in model_text
    assert "Event timestamp: 2026-11-16T04:20:11.512004+00:00." in prediction_text
    assert "Anomaly score: 0.6412." in prediction_text
    assert "Latency ms: 12.4." in prediction_text
    assert "Anomaly flag: true." in prediction_text
    assert "Event timestamp: 2026-11-16T04:18:54.068954+00:00." in rollback_text
    assert "Rollback from model version v005 to model version v004." in rollback_text
    assert model_text == render_source_record_text(build_project4_record(MODEL_ROLLED_BACK_ROW))
    assert prediction_text == render_source_record_text(build_project4_record(PREDICTION_ROW))
    assert rollback_text == render_source_record_text(build_project4_record(ROLLBACK_ROW))


def test_project4_sample_rows_have_exactly_the_view_columns() -> None:
    columns_by_tag = {view.domain_tag: set(view.column_names) for view in PROJECT4_VIEWS}

    for row in PROJECT4_SAMPLE_ROWS:
        assert set(row) == columns_by_tag[row["domain_tag"]]


def test_project4_view_templates_never_render_null_markers() -> None:
    for row in PROJECT4_SAMPLE_ROWS:
        text = render_source_record_text(build_project4_record(row))

        assert "None" not in text
        assert "null" not in text
        assert UNKNOWN_VALUE not in text
        assert ".." not in text


def test_project4_renderers_cover_exactly_the_contract_view_tags() -> None:
    assert set(PROJECT4_VIEW_RENDERERS) == {view.domain_tag for view in PROJECT4_VIEWS}
    assert set(PROJECT4_VIEW_RENDERERS) == {
        "ml_model_registry",
        "anomaly_predictions",
        "ml_observability",
    }


@pytest.mark.parametrize(
    ("domain_tag", "expected_opening"),
    (
        ("ml_model_registry", "ML-Pipeline-Anomaly-Detection model registry record row_1 from "
            "some_view."),
        ("anomaly_predictions", "ML-Pipeline-Anomaly-Detection prediction record row_1 from "
            "some_view."),
        ("ml_observability", "ML-Pipeline-Anomaly-Detection observability event row_1 from "
            "some_view."),
    ),
)
def test_project4_view_template_with_empty_payload_renders_only_lineage(
    domain_tag: str,
    expected_opening: str,
) -> None:
    record = {
        "source_project": "project4",
        "source_entity": "some_view",
        "source_record_id": "row_1",
        "domain_tag": domain_tag,
        "event_timestamp": None,
        "payload": {},
    }

    assert render_source_record_text(record) == f"{expected_opening} Domain tag: {domain_tag}."


@pytest.mark.parametrize(
    "domain_tag",
    ("ml_predictions", "anomaly_detection", "model_monitoring", "ml_anomaly_detection"),
)
def test_project4_tags_outside_the_contract_use_the_generic_template(domain_tag: str) -> None:
    record = {
        "source_project": "project4",
        "source_system": "postgresql",
        "source_entity": "predictions",
        "source_record_id": "prediction_001",
        "domain_tag": domain_tag,
        "payload": {"model_version": "v002"},
    }

    assert render_source_record_text(record).startswith("Source record prediction_001 from ")


def test_project4_view_tags_do_not_fire_for_other_projects() -> None:
    record = {**build_project4_record(MODEL_PRODUCTION_ROW), "source_project": "project2"}

    assert render_source_record_text(record).startswith("Source record ")


def test_project4_rollback_event_with_one_version_labels_it_without_a_sentence() -> None:
    row = {**ROLLBACK_ROW, "from_model_version": None}

    text = render_source_record_text(build_project4_record(row))

    assert "To model version: v004." in text
    assert "Rollback from" not in text
    assert "From model version" not in text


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
        "Real-time-personalization-pipeline streaming event record evt_sample_002 from "
        "events_sample. "
        "Domain tag: streaming_events. "
        "Event timestamp: 2026-06-17T08:31:00+00:00. "
        "User unknown performed event unknown for product unknown."
    )
