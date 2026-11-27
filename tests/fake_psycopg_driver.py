"""A stand-in for the psycopg driver, used only by tests.

Tests copy this file to <directory>/psycopg/__init__.py and put the directory
first on PYTHONPATH. It opens no socket. It answers exactly the statements the
ML-Pipeline-Anomaly-Detection reader issues, with rows shaped like the three integration views and
the Python types a real driver returns.

It runs no SQL. The selection rules of the two sliced views are written out
here in Python (prediction_slice, drift_slice). A separate test runs the real
statements in an SQL engine and proves that they choose the same rows.

Environment variables choose the volume and the failure to simulate:
FAKE_P4_DRIFT_ROWS, FAKE_P4_ANOMALY_ROWS, FAKE_P4_NORMAL_ROWS, FAKE_P4_MODEL_NOTE,
FAKE_P4_ONLINE_ONLY (every prediction is online, so there is no batch run),
FAKE_P4_RUN (the number of the batch run, 1 by default: a later run has another
batch_run_id, new record ids for its predictions and a later recorded_at),
FAKE_P4_FAIL (drift, connect, duplicate, foreign_run).
"""

from __future__ import annotations

import os
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID

from project5_ai.sources.project4_reader import (
    CATALOG_STATEMENT,
    build_count_statement,
    build_latest_run_record_statement,
    build_select_statement,
    build_selection_count_statement,
)
from project5_ai.sources.project4_views import (
    DRIFT_VALIDATION_ROLLBACK_VIEW,
    MODEL_METADATA_VIEW,
    PREDICTION_OUTPUTS_VIEW,
    PROJECT4_VIEWS,
    Project4ViewSpec,
)

__version__ = "0.0.0-test-stand-in"
IsolationLevel = SimpleNamespace(REPEATABLE_READ="repeatable read")
BASE_TIME = datetime(2026, 11, 15, 2, 6, 41, 822030, tzinfo=UTC)
SESSION_ZONE = timezone(timedelta(hours=5, minutes=30))
LEAK_MARKER = "hunter2-value"
LEAKY_MESSAGE = (
    "connection to server at 127.0.0.1, port 5435 failed: FATAL: authentication "
    "failed for user project5_reader " + LEAK_MARKER
)
REFUSED_KEYWORDS = frozenset({"pass" + "word", "passfile", "conninfo", "dsn"})
MODEL_STATUSES = ("retired", "archived", "retired", "production", "rolled_back")


def _number(name: str, default: int) -> int:
    return int(os.environ.get(name, default))


def _ordered(view: Project4ViewSpec, values: dict[str, Any]) -> dict[str, Any]:
    lineage = {
        "source_project": "project4",
        "source_system": "postgresql",
        "source_entity": view.view_name,
        "schema_version": view.schema_version,
        "domain_tag": view.domain_tag,
    }
    merged = {**lineage, **values}
    return {name: merged[name] for name in view.column_names}


def model_rows() -> list[dict[str, Any]]:
    rows = []
    for number, status in enumerate(MODEL_STATUSES, start=1):
        moment = BASE_TIME + timedelta(hours=number)
        note = "Model note"
        if status == "production":
            note = os.environ.get("FAKE_P4_MODEL_NOTE", "Promoted as the production model")
        record_id = f"isolation_forest:v00{number}"
        if os.environ.get("FAKE_P4_FAIL") == "duplicate" and number == 2:
            record_id = "isolation_forest-v001"
        rows.append(
            _ordered(
                MODEL_METADATA_VIEW,
                {
                    "source_record_id": record_id,
                    "event_timestamp": moment,
                    "recorded_at": moment,
                    "model_id": UUID(int=number),
                    "model_name": "isolation_forest",
                    "model_version": f"v00{number}",
                    "algorithm": "IsolationForest",
                    "status": status,
                    "approved_for_prod": status != "retired",
                    "is_active": status == "production",
                    "active_pointer_version": 4 if status == "production" else None,
                    "feature_schema_version": "feature_schema_v003",
                    "dataset_snapshot_id": f"real_source_{number}",
                    "training_dataset_id": UUID(int=100 + number) if number % 2 == 0 else None,
                    "training_started_at": moment,
                    "training_finished_at": moment + timedelta(seconds=4),
                    "baseline_anomaly_rate": Decimal("0.05071884984025559"),
                    "threshold_used": None,
                    "promoted_at": None if status == "retired" else moment,
                    "archived_at": moment if status == "archived" else None,
                    "notes": note,
                },
            )
        )
    return rows


def drift_rows() -> list[dict[str, Any]]:
    rows = []
    total = _number("FAKE_P4_DRIFT_ROWS", 175)
    for number in range(total - 1):
        moment = BASE_TIME + timedelta(minutes=number)
        rows.append(
            _ordered(
                DRIFT_VALIDATION_ROLLBACK_VIEW,
                {
                    "source_record_id": str(UUID(int=1000 + number)),
                    "event_timestamp": moment,
                    "recorded_at": moment,
                    "event_type": "drift",
                    "model_name": "isolation_forest",
                    "model_version": "v004",
                    "status": "normal",
                    "severity": None,
                    "subject": f"feature_{number:03d}",
                    "message": "Compared the current feature statistics against the baseline.",
                    "metric_name": "mean_delta_percent",
                    "metric_value": Decimal("0.0"),
                    "threshold_value": Decimal("0.3"),
                    "from_model_version": None,
                    "to_model_version": None,
                    "triggered_by": None,
                    "entity_type": "campaign",
                },
            )
        )
    moment = BASE_TIME + timedelta(days=1)
    rows.append(
        _ordered(
            DRIFT_VALIDATION_ROLLBACK_VIEW,
            {
                "source_record_id": "rollback_" + f"{4131556232024:032x}",
                "event_timestamp": moment,
                "recorded_at": moment,
                "event_type": "rollback",
                "model_name": "isolation_forest",
                "model_version": "v004",
                "status": "applied",
                "severity": None,
                "subject": "v005 -> v004",
                "message": "Rolled the active model back to the previous version",
                "metric_name": None,
                "metric_value": None,
                "threshold_value": None,
                "from_model_version": "v005",
                "to_model_version": "v004",
                "triggered_by": "operator",
                "entity_type": None,
            },
        )
    )
    return rows


def prediction_rows() -> list[dict[str, Any]]:
    rows = []
    anomalies = _number("FAKE_P4_ANOMALY_ROWS", 1143)
    normals = _number("FAKE_P4_NORMAL_ROWS", 25)
    online_only = os.environ.get("FAKE_P4_ONLINE_ONLY") == "1"
    run = _number("FAKE_P4_RUN", 1)
    for number in range(anomalies + normals):
        is_anomaly = number < anomalies
        in_batch = bool(number % 2) and not online_only
        moment = (BASE_TIME + timedelta(seconds=number)).astimezone(SESSION_ZONE)
        record_number = 50_000 + number + (1_000_000 * (run - 1) if in_batch else 0)
        recorded_at = moment + timedelta(hours=run - 1) if in_batch else moment
        rows.append(
            _ordered(
                PREDICTION_OUTPUTS_VIEW,
                {
                    "source_record_id": str(UUID(int=record_number)),
                    "event_timestamp": moment,
                    "recorded_at": recorded_at,
                    "prediction_source": "batch" if in_batch else "online",
                    "batch_run_id": UUID(int=6 + run) if in_batch else None,
                    "model_name": "isolation_forest",
                    "model_version": "v004",
                    "feature_schema_version": "feature_schema_v003",
                    "dataset_snapshot_id": "real_source_4",
                    "entity_type": ("campaign", "product", "user")[number % 3],
                    "entity_id": f"entity_{number:05d}",
                    "anomaly_score": Decimal("0.6412") + Decimal(number % 300) / Decimal(1000),
                    "is_anomaly": is_anomaly,
                    "threshold_used": Decimal("0.6"),
                    "drift_status": None if number % 2 else "normal",
                    "prediction_status": "success",
                    "latency_ms": Decimal("12.40"),
                    "feature_payload_hash": f"{number:064x}",
                },
            )
        )
    return rows


def _returned_order(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda row: (row["event_timestamp"], row["source_record_id"]))


def latest_run(rows: list[dict[str, Any]]) -> tuple[Any, Any] | None:
    """Return (recorded_at, batch_run_id) of the batch run recorded last, or None."""
    runs = [
        (row["recorded_at"], row["batch_run_id"])
        for row in rows
        if row["batch_run_id"] is not None
    ]
    return max(runs) if runs else None


def latest_run_anomalies(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the anomalies of the batch run that was recorded last."""
    run = latest_run(rows)
    if run is None:
        return []
    return [row for row in rows if row["is_anomaly"] is True and row["batch_run_id"] == run[1]]


def prediction_slice(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Return the slice of the prediction read: rank 1 of every entity_type, then rank 2."""
    ranked: list[tuple[int, str, dict[str, Any]]] = []
    seen: dict[str, int] = {}
    for row in sorted(
        latest_run_anomalies(rows),
        key=lambda row: (row["anomaly_score"], row["source_record_id"]),
    ):
        seen[row["entity_type"]] = seen.get(row["entity_type"], 0) + 1
        ranked.append((seen[row["entity_type"]], row["entity_type"], row))
    ranked.sort(key=lambda item: item[:2])
    return _returned_order([row for _rank, _segment, row in ranked[:limit]])


def drift_slice(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Return the newest rows of the drift view, oldest first."""
    newest = sorted(rows, key=lambda row: (row["event_type"], row["source_record_id"]))
    newest.sort(key=lambda row: row["event_timestamp"], reverse=True)
    return _returned_order(newest[:limit])


ROW_BUILDERS = {
    MODEL_METADATA_VIEW.view_name: model_rows,
    PREDICTION_OUTPUTS_VIEW.view_name: prediction_rows,
    DRIFT_VALIDATION_ROLLBACK_VIEW.view_name: drift_rows,
}


class Cursor:
    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.pending: list[tuple[Any, ...]] = []

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> None:
        self.pending = self.connection.answer(statement, tuple(parameters))

    def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        batch, self.pending = self.pending[:size], self.pending[size:]
        return batch

    def close(self) -> None:
        return None


class Connection:
    def __init__(self, user: str) -> None:
        self.user = user
        self.read_only = False
        self.isolation_level = None

    def cursor(self) -> Cursor:
        return Cursor(self)

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        return None

    def answer(self, statement: str, parameters: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        if statement == "SELECT current_user":
            return [(self.user,)]
        if statement == "SHOW transaction_read_only":
            return [("on" if self.read_only else "off",)]
        if statement == "SHOW transaction_isolation":
            return [(self.isolation_level,)]
        if statement == CATALOG_STATEMENT:
            _schema, view_name = parameters
            view = next(item for item in PROJECT4_VIEWS if item.view_name == view_name)
            columns = [(column.name, column.data_type) for column in view.columns]
            if os.environ.get("FAKE_P4_FAIL") == "drift" and view is DRIFT_VALIDATION_ROLLBACK_VIEW:
                columns[-1] = (columns[-1][0], "integer")
            return columns
        if statement == build_latest_run_record_statement():
            run = latest_run(prediction_rows())
            if run is None:
                return []
            recorded_at, run_id = run
            if os.environ.get("FAKE_P4_FAIL") == "foreign_run":
                run_id = UUID(int=8)
            return [(run_id, recorded_at)]
        for view in PROJECT4_VIEWS:
            rows = ROW_BUILDERS[view.view_name]()
            if statement == build_count_statement(view):
                return [(len(rows),)]
            if view is PREDICTION_OUTPUTS_VIEW and (
                statement == build_selection_count_statement(view)
            ):
                return [(len(latest_run_anomalies(rows)),)]
            if statement == build_select_statement(view):
                (limit,) = parameters
                if view is PREDICTION_OUTPUTS_VIEW:
                    rows = prediction_slice(rows, limit)
                elif view is DRIFT_VALIDATION_ROLLBACK_VIEW:
                    rows = drift_slice(rows, limit)
                else:
                    rows = _returned_order(rows)[:limit]
                return [tuple(row.values()) for row in rows]
        raise AssertionError(f"unexpected statement: {statement}")


def connect(**keywords: Any) -> Connection:
    if REFUSED_KEYWORDS & set(keywords):
        raise AssertionError("the reader must not pass a credential or a connection string")
    if os.environ.get("FAKE_P4_FAIL") == "connect":
        raise RuntimeError(LEAKY_MESSAGE)
    return Connection(user=keywords["user"])
