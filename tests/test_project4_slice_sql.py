"""The sliced ML-Pipeline-Anomaly-Detection statements, run in an SQL engine.

The reader tests use a fake cursor, which runs no SQL. Here the exact text of
the statements is run by SQLite in memory, so the rules they state are tested
as SQL: which batch run is the latest, which rows a slice takes, and that the
ordering leaves nothing to chance. No file and no socket is opened.

SQLite is not PostgreSQL. It runs the same statement text, with the parameter
mark replaced, against tables named like the views, with a collation named C
that compares byte by byte as the C collation of PostgreSQL does. What this
proves is the logic of the statements; it does not prove their speed or their
plan on the anomaly platform.
"""

from __future__ import annotations

import importlib.util
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest

from project5_ai.sources.project4_reader import (
    build_latest_run_record_statement,
    build_latest_run_statement,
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

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_TIME = datetime(2026, 11, 20, 3, 0, 0, tzinfo=UTC)
OLD_RUN = UUID(int=0xFFFF)
NEW_RUN = UUID(int=0x0001)
SEGMENTS = ("campaign", "customer", "funnel_day", "product", "user", "web_customer")


def load_fake_driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fake_psycopg_driver_for_slice_sql_tests",
        REPO_ROOT / "tests" / "fake_psycopg_driver.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKE_DRIVER = load_fake_driver()


def stored(value: Any) -> Any:
    """Return a value in a form SQLite orders the way PostgreSQL orders the original."""
    if isinstance(value, datetime):
        return value.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, bool):
        return int(value)
    return value


def byte_order(left: str, right: str) -> int:
    first, second = left.encode("utf-8"), right.encode("utf-8")
    return (first > second) - (first < second)


def database(rows_by_view: dict[str, list[dict[str, Any]]]) -> sqlite3.Connection:
    connection = sqlite3.connect(":memory:", isolation_level=None)
    connection.create_collation("C", byte_order)
    connection.execute("ATTACH DATABASE ':memory:' AS integration")
    for view in PROJECT4_VIEWS:
        columns = ", ".join(f'"{name}"' for name in view.column_names)
        marks = ", ".join("?" for _name in view.column_names)
        connection.execute(f'CREATE TABLE integration."{view.view_name}" ({columns})')
        connection.executemany(
            f'INSERT INTO integration."{view.view_name}" VALUES ({marks})',
            [
                tuple(stored(row[name]) for name in view.column_names)
                for row in rows_by_view.get(view.view_name, [])
            ],
        )
    return connection


def run(connection: sqlite3.Connection, statement: str, *parameters: Any) -> list[tuple[Any, ...]]:
    return connection.execute(statement.replace("%s", "?"), parameters).fetchall()


def record_ids(
    connection: sqlite3.Connection, view: Project4ViewSpec, limit: int
) -> list[str]:
    position = view.column_names.index("source_record_id")
    return [row[position] for row in run(connection, build_select_statement(view), limit)]


def prediction(
    number: int,
    *,
    run_id: UUID | None = NEW_RUN,
    recorded_at: datetime = BASE_TIME,
    segment: str = "campaign",
    score: str = "-0.10",
    is_anomaly: bool = True,
    record_id: str | None = None,
) -> dict[str, Any]:
    values = {
        "source_project": "project4",
        "source_system": "postgresql",
        "source_entity": "prediction_outputs",
        "source_record_id": record_id or str(UUID(int=10_000 + number)),
        "event_timestamp": recorded_at,
        "schema_version": PREDICTION_OUTPUTS_VIEW.schema_version,
        "domain_tag": PREDICTION_OUTPUTS_VIEW.domain_tag,
        "recorded_at": recorded_at,
        "prediction_source": "online" if run_id is None else "batch",
        "batch_run_id": run_id,
        "model_name": "isolation_forest",
        "model_version": "v006",
        "feature_schema_version": "feature_schema_v003",
        "dataset_snapshot_id": "made_up_snapshot",
        "entity_type": segment,
        "entity_id": f"entity_{number:06d}",
        "anomaly_score": Decimal(score),
        "is_anomaly": is_anomaly,
        "threshold_used": Decimal("0.0"),
        "drift_status": None,
        "prediction_status": "success",
        "latency_ms": Decimal("0.02"),
        "feature_payload_hash": f"{number:064x}",
    }
    return {name: values[name] for name in PREDICTION_OUTPUTS_VIEW.column_names}


def drift_event(
    number: int,
    *,
    event_timestamp: datetime | None,
    event_type: str = "drift",
    record_id: str | None = None,
) -> dict[str, Any]:
    values = {name: None for name in DRIFT_VALIDATION_ROLLBACK_VIEW.column_names}
    values.update(
        {
            "source_project": "project4",
            "source_system": "postgresql",
            "source_entity": "drift_validation_rollback",
            "source_record_id": record_id or str(UUID(int=70_000 + number)),
            "event_timestamp": event_timestamp,
            "schema_version": DRIFT_VALIDATION_ROLLBACK_VIEW.schema_version,
            "domain_tag": DRIFT_VALIDATION_ROLLBACK_VIEW.domain_tag,
            "recorded_at": BASE_TIME,
            "event_type": event_type,
            "model_name": "isolation_forest",
            "model_version": "v006",
            "status": "normal",
        }
    )
    return values


def two_runs_and_online_rows() -> list[dict[str, Any]]:
    earlier, later = BASE_TIME, BASE_TIME + timedelta(hours=6)
    return [
        # The earlier run has the greater run id. The time it was recorded decides.
        prediction(1, run_id=OLD_RUN, recorded_at=earlier, score="-0.90"),
        prediction(2, run_id=OLD_RUN, recorded_at=earlier, score="-0.80"),
        prediction(3, run_id=NEW_RUN, recorded_at=later, score="-0.20"),
        prediction(4, run_id=NEW_RUN, recorded_at=later, score="-0.10"),
        prediction(5, run_id=NEW_RUN, recorded_at=later, score="0.30", is_anomaly=False),
        # Online anomalies belong to no run, however late they were recorded.
        prediction(6, run_id=None, recorded_at=later + timedelta(hours=1), score="-0.95"),
    ]


def test_the_latest_run_is_the_one_recorded_last_and_only_its_anomalies_are_read() -> None:
    connection = database({"prediction_outputs": two_runs_and_online_rows()})

    assert run(connection, build_latest_run_statement()) == [(str(NEW_RUN),)]
    # The statement that records the run picks the same row, with its time.
    assert run(connection, build_latest_run_record_statement()) == [
        (str(NEW_RUN), stored(BASE_TIME + timedelta(hours=6)))
    ]
    assert record_ids(connection, PREDICTION_OUTPUTS_VIEW, 2_000) == [
        str(UUID(int=10_003)),
        str(UUID(int=10_004)),
    ]
    assert run(connection, build_selection_count_statement(PREDICTION_OUTPUTS_VIEW)) == [(2,)]


def test_two_runs_recorded_at_the_same_instant_are_told_apart_by_their_run_id() -> None:
    rows = [
        prediction(1, run_id=UUID(int=3), score="-0.5"),
        prediction(2, run_id=UUID(int=4), score="-0.5"),
    ]

    for ordered in (rows, list(reversed(rows))):
        connection = database({"prediction_outputs": ordered})
        assert run(connection, build_latest_run_statement()) == [(str(UUID(int=4)),)]
        assert run(connection, build_latest_run_record_statement()) == [
            (str(UUID(int=4)), stored(BASE_TIME))
        ]
        assert record_ids(connection, PREDICTION_OUTPUTS_VIEW, 10) == [str(UUID(int=10_002))]


def test_a_view_with_no_batch_run_gives_no_prediction() -> None:
    connection = database({"prediction_outputs": [prediction(1, run_id=None)]})

    assert run(connection, build_latest_run_statement()) == []
    assert run(connection, build_latest_run_record_statement()) == []
    assert record_ids(connection, PREDICTION_OUTPUTS_VIEW, 2_000) == []
    assert run(connection, build_selection_count_statement(PREDICTION_OUTPUTS_VIEW)) == [(0,)]


def segments_of_unequal_size() -> list[dict[str, Any]]:
    """Three small segments and three large ones, every row an anomaly of one run."""
    sizes = dict(zip(SEGMENTS, (2, 40, 3, 40, 40, 1), strict=True))
    rows = []
    number = 0
    for segment, size in sizes.items():
        for position in range(size):
            number += 1
            # A lower score is more anomalous. Position 0 is the most anomalous.
            rows.append(prediction(number, segment=segment, score=f"-0.{99 - position:02d}"))
    return rows


def test_the_slice_takes_small_segments_whole_and_shares_the_rest_equally() -> None:
    rows = segments_of_unequal_size()
    connection = database({"prediction_outputs": rows})
    position = PREDICTION_OUTPUTS_VIEW.column_names.index("entity_type")
    score = PREDICTION_OUTPUTS_VIEW.column_names.index("anomaly_score")

    taken = run(connection, build_select_statement(PREDICTION_OUTPUTS_VIEW), 36)

    counts = {segment: 0 for segment in SEGMENTS}
    for row in taken:
        counts[row[position]] += 1
    assert counts == {
        "campaign": 2,
        "customer": 10,
        "funnel_day": 3,
        "product": 10,
        "user": 10,
        "web_customer": 1,
    }
    # Inside a segment the rows taken are its most anomalous ones.
    for segment in ("customer", "product", "user"):
        scores = sorted(row[score] for row in taken if row[position] == segment)
        assert scores == sorted(
            float(row["anomaly_score"]) for row in rows if row["entity_type"] == segment
        )[:10]
    assert run(connection, build_selection_count_statement(PREDICTION_OUTPUTS_VIEW)) == [(126,)]


def test_rows_with_the_same_score_are_chosen_by_record_id_whatever_order_they_arrive_in() -> None:
    rows = [
        prediction(number, score="-0.50", record_id=record_id)
        for number, record_id in enumerate(("b-2", "B-1", "a-3", "a_3", "c-0"))
    ]
    expected = sorted(row["source_record_id"].encode("utf-8") for row in rows)[:3]

    results = []
    for ordered in (rows, list(reversed(rows)), rows[2:] + rows[:2]):
        connection = database({"prediction_outputs": ordered})
        results.append(sorted(record_ids(connection, PREDICTION_OUTPUTS_VIEW, 3)))

    assert results[0] == results[1] == results[2]
    assert [value.encode("utf-8") for value in results[0]] == expected


def test_the_statements_and_the_stand_in_rules_choose_the_same_rows() -> None:
    """The fake cursor of the other tests follows these rules; here they meet the SQL."""
    predictions = two_runs_and_online_rows()[:2] + [
        prediction(
            100 + number,
            segment=SEGMENTS[number % 6 if number % 5 else 0],
            score=f"-0.{(number * 37) % 90 + 10}",
            is_anomaly=number % 7 != 0,
            recorded_at=BASE_TIME + timedelta(hours=1),
        )
        for number in range(200)
    ]
    events = [
        drift_event(
            number,
            event_timestamp=BASE_TIME + timedelta(minutes=number // 4),
            event_type=("alert", "drift", "rollback")[number % 3],
        )
        for number in range(60)
    ]
    connection = database({"prediction_outputs": predictions, "drift_validation_rollback": events})

    for limit in (1, 5, 17, 60, 171, 172, 400):
        assert record_ids(connection, PREDICTION_OUTPUTS_VIEW, limit) == [
            row["source_record_id"] for row in FAKE_DRIVER.prediction_slice(predictions, limit)
        ]
    for limit in (1, 7, 22, 59, 60, 61):
        assert record_ids(connection, DRIFT_VALIDATION_ROLLBACK_VIEW, limit) == [
            row["source_record_id"] for row in FAKE_DRIVER.drift_slice(events, limit)
        ]
    assert run(connection, build_selection_count_statement(PREDICTION_OUTPUTS_VIEW)) == [
        (len(FAKE_DRIVER.latest_run_anomalies(predictions)),)
    ]


def test_the_drift_view_gives_its_newest_rows_with_a_total_tie_break() -> None:
    same_instant = BASE_TIME + timedelta(hours=2)
    events = [
        drift_event(1, event_timestamp=BASE_TIME, record_id="oldest"),
        drift_event(2, event_timestamp=same_instant, event_type="rollback", record_id="r-1"),
        drift_event(3, event_timestamp=same_instant, event_type="drift", record_id="d-2"),
        drift_event(4, event_timestamp=same_instant, event_type="drift", record_id="d-1"),
        drift_event(5, event_timestamp=same_instant, event_type="alert", record_id="z-9"),
        drift_event(6, event_timestamp=None, record_id="no-time"),
    ]

    for ordered in (events, list(reversed(events))):
        connection = database({"drift_validation_rollback": ordered})
        # Ties go by event_type, then by record id: alert, drift d-1, drift d-2.
        assert sorted(record_ids(connection, DRIFT_VALIDATION_ROLLBACK_VIEW, 3)) == [
            "d-1",
            "d-2",
            "z-9",
        ]
        # A row without a time is the last one a slice would take.
        assert "no-time" not in record_ids(connection, DRIFT_VALIDATION_ROLLBACK_VIEW, 5)
        assert len(record_ids(connection, DRIFT_VALIDATION_ROLLBACK_VIEW, 6)) == 6


@pytest.mark.parametrize(
    "view", (PREDICTION_OUTPUTS_VIEW, DRIFT_VALIDATION_ROLLBACK_VIEW, MODEL_METADATA_VIEW),
    ids=lambda view: view.view_name,
)
def test_a_view_below_its_limit_is_returned_whole_in_the_order_it_always_had(
    view: Project4ViewSpec,
) -> None:
    rows = {
        "prediction_outputs": [
            prediction(number, recorded_at=BASE_TIME + timedelta(seconds=9 - number))
            for number in range(9)
        ],
        "drift_validation_rollback": [
            drift_event(number, event_timestamp=BASE_TIME + timedelta(seconds=9 - number))
            for number in range(9)
        ],
    }
    connection = database(rows)

    returned = record_ids(connection, view, 2_000)

    expected = sorted(
        rows.get(view.view_name, []),
        key=lambda row: (row["event_timestamp"], row["source_record_id"]),
    )
    assert returned == [row["source_record_id"] for row in expected]
