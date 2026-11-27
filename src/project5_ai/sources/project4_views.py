"""ML-Pipeline-Anomaly-Detection integration view specification.

AI-Decision-Intelligence-Layer reads the anomaly platform only through three views in the
integration schema.
This module records each view: its columns in ordinal order, their PostgreSQL
data types, and a signature of that list. The same specification is recorded in
contracts/project4_sources.yaml, and tests prove that the two agree.

Record shape. A row read from one of these views is carried as a source record
with the lineage fields (source_project, source_system, source_entity,
source_record_id, domain_tag, event_timestamp, schema_version) at the record's
top level, and every view column, lineage columns included, under
record["payload"]. The document templates read the record in that shape.

This module runs no SQL and opens no connection.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

PROJECT4_INTEGRATION_SCHEMA: Final[str] = "integration"
PROJECT4_SCHEMA_VERSION: Final[str] = "project4.integration.v1"
PROJECT4_SOURCE_SYSTEM: Final[str] = "postgresql"


@dataclass(frozen=True, slots=True)
class Project4ViewColumn:
    """One view column: its name and its PostgreSQL data type."""

    name: str
    data_type: str


def compute_view_signature(columns: Iterable[Project4ViewColumn]) -> str:
    """Return the md5 of name:type pairs joined by a comma in ordinal order."""
    joined = ",".join(f"{column.name}:{column.data_type}" for column in columns)
    return hashlib.md5(joined.encode("utf-8"), usedforsecurity=False).hexdigest()


@dataclass(frozen=True, slots=True)
class Project4ViewSpec:
    """One ML-Pipeline-Anomaly-Detection integration view that this repository is allowed to
    read."""

    source_id: str
    view_name: str
    domain_tag: str
    signature: str
    columns: tuple[Project4ViewColumn, ...]
    schema: str = PROJECT4_INTEGRATION_SCHEMA
    schema_version: str = PROJECT4_SCHEMA_VERSION

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.view_name}"

    @property
    def column_count(self) -> int:
        return len(self.columns)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


def _columns(*pairs: tuple[str, str]) -> tuple[Project4ViewColumn, ...]:
    return tuple(Project4ViewColumn(name, data_type) for name, data_type in pairs)


MODEL_METADATA_VIEW: Final[Project4ViewSpec] = Project4ViewSpec(
    source_id="project4.postgres.model_metadata",
    view_name="model_metadata",
    domain_tag="ml_model_registry",
    signature="6ac0c9195b96abda9db79a6822b10dbd",
    columns=_columns(
        ("source_project", "text"),
        ("source_system", "text"),
        ("source_entity", "text"),
        ("source_record_id", "text"),
        ("event_timestamp", "timestamp with time zone"),
        ("schema_version", "text"),
        ("domain_tag", "text"),
        ("recorded_at", "timestamp with time zone"),
        ("model_id", "uuid"),
        ("model_name", "text"),
        ("model_version", "text"),
        ("algorithm", "text"),
        ("status", "text"),
        ("approved_for_prod", "boolean"),
        ("is_active", "boolean"),
        ("active_pointer_version", "bigint"),
        ("feature_schema_version", "text"),
        ("dataset_snapshot_id", "text"),
        ("training_dataset_id", "uuid"),
        ("training_started_at", "timestamp with time zone"),
        ("training_finished_at", "timestamp with time zone"),
        ("baseline_anomaly_rate", "numeric"),
        ("threshold_used", "numeric"),
        ("promoted_at", "timestamp with time zone"),
        ("archived_at", "timestamp with time zone"),
        ("notes", "text"),
    ),
)

PREDICTION_OUTPUTS_VIEW: Final[Project4ViewSpec] = Project4ViewSpec(
    source_id="project4.postgres.prediction_outputs",
    view_name="prediction_outputs",
    domain_tag="anomaly_predictions",
    signature="36f6f02f015e3c84cdfbbc68bfc67364",
    columns=_columns(
        ("source_project", "text"),
        ("source_system", "text"),
        ("source_entity", "text"),
        ("source_record_id", "text"),
        ("event_timestamp", "timestamp with time zone"),
        ("schema_version", "text"),
        ("domain_tag", "text"),
        ("recorded_at", "timestamp with time zone"),
        ("prediction_source", "text"),
        ("batch_run_id", "uuid"),
        ("model_name", "text"),
        ("model_version", "text"),
        ("feature_schema_version", "text"),
        ("dataset_snapshot_id", "text"),
        ("entity_type", "text"),
        ("entity_id", "text"),
        ("anomaly_score", "numeric"),
        ("is_anomaly", "boolean"),
        ("threshold_used", "numeric"),
        ("drift_status", "text"),
        ("prediction_status", "text"),
        ("latency_ms", "numeric"),
        ("feature_payload_hash", "text"),
    ),
)

DRIFT_VALIDATION_ROLLBACK_VIEW: Final[Project4ViewSpec] = Project4ViewSpec(
    source_id="project4.postgres.drift_validation_rollback",
    view_name="drift_validation_rollback",
    domain_tag="ml_observability",
    signature="093e2da8861ba8a59567bcf5d0692daa",
    columns=_columns(
        ("source_project", "text"),
        ("source_system", "text"),
        ("source_entity", "text"),
        ("source_record_id", "text"),
        ("event_timestamp", "timestamp with time zone"),
        ("schema_version", "text"),
        ("domain_tag", "text"),
        ("recorded_at", "timestamp with time zone"),
        ("event_type", "text"),
        ("model_name", "text"),
        ("model_version", "text"),
        ("status", "text"),
        ("severity", "text"),
        ("subject", "text"),
        ("message", "text"),
        ("metric_name", "text"),
        ("metric_value", "numeric"),
        ("threshold_value", "numeric"),
        ("from_model_version", "text"),
        ("to_model_version", "text"),
        ("triggered_by", "text"),
        ("entity_type", "text"),
    ),
)

PROJECT4_VIEWS: Final[tuple[Project4ViewSpec, ...]] = (
    MODEL_METADATA_VIEW,
    PREDICTION_OUTPUTS_VIEW,
    DRIFT_VALIDATION_ROLLBACK_VIEW,
)
