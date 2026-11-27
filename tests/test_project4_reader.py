"""Tests for the read-only ML-Pipeline-Anomaly-Detection view reader.

No database is used. A fake connection records every statement and returns rows
shaped like the real views, with the types a PostgreSQL driver returns.
"""

from __future__ import annotations

import importlib.util
import inspect
import re
import subprocess
import sys
import tomllib
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest

import project5_ai.sources.project4_reader as reader_module
from project5_ai.documents.templates import render_source_record_text
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project4_adapter import default_project4_postgres_config
from project5_ai.sources.project4_reader import (
    CATALOG_STATEMENT,
    Project4BatchRun,
    Project4ContractDriftError,
    Project4DriverMissingError,
    Project4ReaderError,
    Project4ReadSettings,
    Project4ViewReader,
    build_count_statement,
    build_latest_run_record_statement,
    build_latest_run_statement,
    build_prediction_selection,
    build_project4_source_records,
    build_select_statement,
    build_selection_count_statement,
    build_session_options,
    connect_with_psycopg,
)
from project5_ai.sources.project4_views import (
    DRIFT_VALIDATION_ROLLBACK_VIEW,
    MODEL_METADATA_VIEW,
    PREDICTION_OUTPUTS_VIEW,
    PROJECT4_VIEWS,
    Project4ViewColumn,
    Project4ViewSpec,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
READER_ROLE = "project5_reader"
FORBIDDEN_VARIABLE = "PGPASSWORD"
LEAKY_DRIVER_MESSAGE = (
    'connection to server at "127.0.0.1", port 5435 failed: FATAL: password '
    'authentication failed for user "project5_reader" dsn=host=127.0.0.1 hunter2-value'
)
WRITE_WORDS = re.compile(
    r"\b(INSERT|UPDATE|DELETE|MERGE|TRUNCATE|DROP|ALTER|CREATE|GRANT|REVOKE|COPY|CALL|"
    r"VACUUM|REINDEX|REFRESH|LOCK|COMMIT)\b",
    re.IGNORECASE,
)
EVENT_TIME = datetime(2026, 11, 16, 4, 18, 54, 69261, tzinfo=UTC)
ONE_RUN = UUID(int=900)


def load_fake_driver() -> Any:
    """Load the stand-in driver, whose slice rules answer the sliced statements."""
    spec = importlib.util.spec_from_file_location(
        "fake_psycopg_driver_for_project4_reader_tests",
        REPO_ROOT / "tests" / "fake_psycopg_driver.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKE_DRIVER = load_fake_driver()


def anomalies_of_one_run(count: int) -> list[dict[str, Any]]:
    """Return made-up anomalies that all belong to one batch run and one entity type."""
    return [
        native_row(
            PREDICTION_OUTPUTS_VIEW,
            index,
            batch_run_id=ONE_RUN,
            entity_type="campaign",
            anomaly_score=Decimal(index) / Decimal(100) - Decimal(1),
        )
        for index in range(count)
    ]


@pytest.fixture(autouse=True)
def forbidden_variable_is_absent(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start every test without the forbidden variable, whatever the caller's shell holds."""
    monkeypatch.delenv(FORBIDDEN_VARIABLE, raising=False)


def native_value(column: Project4ViewColumn, index: int) -> Any:
    """Return a value of the Python type the driver gives for a column type."""
    by_type: dict[str, Any] = {
        "text": f"{column.name}_{index}",
        "timestamp with time zone": EVENT_TIME,
        "uuid": UUID(int=index + 1),
        "numeric": Decimal("0.6412"),
        "boolean": True,
        "bigint": 4,
    }
    return by_type[column.data_type]


def native_row(view: Project4ViewSpec, index: int = 0, **overrides: Any) -> dict[str, Any]:
    row = {column.name: native_value(column, index) for column in view.columns}
    row.update(
        {
            "source_project": "project4",
            "source_system": "postgresql",
            "source_entity": view.view_name,
            "source_record_id": f"{view.view_name}_row_{index}",
            "schema_version": view.schema_version,
            "domain_tag": view.domain_tag,
        }
    )
    row.update(overrides)
    return row


class FakeCursor:
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection
        self.pending: list[tuple[Any, ...]] = []

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> None:
        self.connection.statements.append((statement, tuple(parameters)))
        if self.connection.fail_on is not None and self.connection.fail_on in statement:
            raise RuntimeError(LEAKY_DRIVER_MESSAGE)
        self.pending = list(self.connection.answer(statement, tuple(parameters)))

    def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        self.connection.fetch_sizes.append(size)
        batch, self.pending = self.pending[:size], self.pending[size:]
        return batch

    def close(self) -> None:
        self.connection.closed_cursors += 1


class FakeConnection:
    """Records statements and answers them like the three contract views."""

    def __init__(
        self,
        *,
        rows_by_view: dict[str, list[dict[str, Any]]] | None = None,
        current_user: str = READER_ROLE,
        read_only: str = "on",
        isolation: str = "repeatable read",
        catalog_overrides: dict[str, list[tuple[str, str]]] | None = None,
        fail_on: str | None = None,
    ) -> None:
        self.rows_by_view = rows_by_view or {view.view_name: [] for view in PROJECT4_VIEWS}
        self.current_user = current_user
        self.read_only = read_only
        self.isolation = isolation
        self.catalog_overrides = catalog_overrides or {}
        self.fail_on = fail_on
        self.statements: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_sizes: list[int] = []
        self.closed_cursors = 0
        self.calls: list[str] = []
        # Set to make the selection count disagree with the rows.
        self.selection_count: int | None = None
        # Set to make the run check name another run than the rows carry.
        self.run_override: tuple[Any, Any] | None = None

    def cursor(self) -> FakeCursor:
        return FakeCursor(self)

    def rollback(self) -> None:
        self.calls.append("rollback")

    def close(self) -> None:
        self.calls.append("close")

    def commit(self) -> None:
        self.calls.append("commit")

    def answer(self, statement: str, parameters: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        if statement == "SELECT current_user":
            return [(self.current_user,)]
        if statement == "SHOW transaction_read_only":
            return [(self.read_only,)]
        if statement == "SHOW transaction_isolation":
            return [(self.isolation,)]
        if statement == CATALOG_STATEMENT:
            schema, view_name = parameters
            assert schema == "integration"
            if view_name in self.catalog_overrides:
                return list(self.catalog_overrides[view_name])
            view = next(item for item in PROJECT4_VIEWS if item.view_name == view_name)
            return [(column.name, column.data_type) for column in view.columns]
        if statement == build_latest_run_record_statement():
            if self.run_override is not None:
                return [self.run_override]
            predictions = self.rows_by_view.get(PREDICTION_OUTPUTS_VIEW.view_name, [])
            run = FAKE_DRIVER.latest_run(predictions)
            return [] if run is None else [(run[1], run[0])]
        for view in PROJECT4_VIEWS:
            rows = self.rows_by_view.get(view.view_name, [])
            if view is PREDICTION_OUTPUTS_VIEW and (
                statement == build_selection_count_statement(view)
            ):
                if self.selection_count is not None:
                    return [(self.selection_count,)]
                return [(len(FAKE_DRIVER.latest_run_anomalies(rows)),)]
            if statement == build_count_statement(view):
                return [(len(rows),)]
            if statement == build_select_statement(view):
                (limit,) = parameters
                if view is PREDICTION_OUTPUTS_VIEW:
                    rows = FAKE_DRIVER.prediction_slice(rows, limit)
                elif view is DRIFT_VALIDATION_ROLLBACK_VIEW:
                    rows = FAKE_DRIVER.drift_slice(rows, limit)
                else:
                    rows = rows[:limit]
                return [tuple(row[name] for name in view.column_names) for row in rows]
        raise AssertionError(f"unexpected statement: {statement}")

    def data_statements(self) -> list[str]:
        return [
            statement
            for statement, _parameters in self.statements
            if ' FROM "integration".' in statement
        ]


def build_reader(
    connection: FakeConnection,
    *,
    config: PostgresConnectionConfig | None = None,
    settings: Project4ReadSettings | None = None,
) -> tuple[Project4ViewReader, list[Any]]:
    opened: list[Any] = []

    def factory(config: PostgresConnectionConfig, settings: Project4ReadSettings) -> Any:
        opened.append((config, settings))
        return connection

    reader = Project4ViewReader(
        config=config or default_project4_postgres_config(),
        settings=settings or Project4ReadSettings(),
        connection_factory=factory,
    )
    return reader, opened


def sample_rows() -> dict[str, list[dict[str, Any]]]:
    return {
        MODEL_METADATA_VIEW.view_name: [
            native_row(
                MODEL_METADATA_VIEW,
                0,
                model_name="isolation_forest",
                model_version="v004",
                status="production",
                training_dataset_id=None,
                threshold_used=None,
                archived_at=None,
            ),
            native_row(MODEL_METADATA_VIEW, 1, is_active=False, active_pointer_version=None),
        ],
        PREDICTION_OUTPUTS_VIEW.view_name: [
            native_row(PREDICTION_OUTPUTS_VIEW, 0, batch_run_id=None, drift_status=None),
        ],
        DRIFT_VALIDATION_ROLLBACK_VIEW.view_name: [
            native_row(
                DRIFT_VALIDATION_ROLLBACK_VIEW,
                0,
                event_type="rollback",
                model_version="v004",
                from_model_version="v005",
                to_model_version="v004",
                severity=None,
                metric_name=None,
                metric_value=None,
                threshold_value=None,
                entity_type=None,
            ),
        ],
    }


@pytest.mark.parametrize("view", PROJECT4_VIEWS, ids=lambda view: view.view_name)
def test_select_statement_names_every_contract_column_and_nothing_else(
    view: Project4ViewSpec,
) -> None:
    statement = build_select_statement(view)
    quoted_columns = ", ".join(f'"{name}"' for name in view.column_names)
    quoted_view = f'"integration"."{view.view_name}"'

    assert statement.startswith(f"SELECT {quoted_columns} FROM ")
    assert f"FROM {quoted_view}" in statement
    assert ' ORDER BY "event_timestamp", "source_record_id"' in statement
    assert " LIMIT %s" in statement
    assert "*" not in statement
    assert ";" not in statement
    assert statement.count("%s") == 1
    assert build_count_statement(view) == f"SELECT count(*) FROM {quoted_view}"


def test_only_the_prediction_read_is_filtered_to_the_anomalies_of_the_latest_run() -> None:
    latest_run = (
        'SELECT "batch_run_id" FROM "integration"."prediction_outputs" '
        'WHERE "batch_run_id" IS NOT NULL '
        'ORDER BY "recorded_at" DESC, "batch_run_id" DESC LIMIT 1'
    )
    selection = f'"is_anomaly" IS TRUE AND "batch_run_id" = ({latest_run})'
    statement = build_select_statement(PREDICTION_OUTPUTS_VIEW)

    assert build_latest_run_statement() == latest_run
    assert build_prediction_selection() == selection
    assert statement.count(f" WHERE {selection}") == 1
    assert build_selection_count_statement(PREDICTION_OUTPUTS_VIEW) == (
        f'SELECT count(*) FROM "integration"."prediction_outputs" WHERE {selection}'
    )
    assert "WHERE" not in build_select_statement(MODEL_METADATA_VIEW)
    assert "WHERE" not in build_select_statement(DRIFT_VALIDATION_ROLLBACK_VIEW)
    for view in (MODEL_METADATA_VIEW, DRIFT_VALIDATION_ROLLBACK_VIEW):
        assert build_selection_count_statement(view) == build_count_statement(view)


def test_the_database_orders_and_cuts_every_read() -> None:
    """The text of each statement carries its whole ordering and one LIMIT parameter."""
    predictions = build_select_statement(PREDICTION_OUTPUTS_VIEW)
    drift = build_select_statement(DRIFT_VALIDATION_ROLLBACK_VIEW)
    models = build_select_statement(MODEL_METADATA_VIEW)

    assert (
        'row_number() OVER (PARTITION BY "entity_type" ORDER BY "anomaly_score", '
        '"source_record_id" COLLATE "C") AS "slice_rank"'
    ) in predictions
    assert (
        ') AS "ranked" ORDER BY "slice_rank", "entity_type" COLLATE "C" LIMIT %s) AS "slice" '
        'ORDER BY "event_timestamp", "source_record_id"'
    ) in predictions
    assert predictions.endswith('AS "slice" ORDER BY "event_timestamp", "source_record_id"')
    assert (
        ' ORDER BY "event_timestamp" DESC NULLS LAST, "event_type" COLLATE "C", '
        '"source_record_id" COLLATE "C" LIMIT %s) AS "slice" '
        'ORDER BY "event_timestamp", "source_record_id"'
    ) in drift
    assert models.endswith(
        ' FROM "integration"."model_metadata" '
        'ORDER BY "event_timestamp", "source_record_id" LIMIT %s'
    )
    for statement in (predictions, drift, models):
        assert statement.count("LIMIT %s") == 1
        assert statement.count("%s") == 1


def test_read_all_checks_the_session_and_every_contract_before_reading_rows() -> None:
    connection = FakeConnection(rows_by_view=sample_rows())
    reader, opened = build_reader(connection)

    result = reader.read_all()

    statements = [statement for statement, _parameters in connection.statements]
    assert statements[:3] == [
        "SELECT current_user",
        "SHOW transaction_read_only",
        "SHOW transaction_isolation",
    ]
    assert statements[3:6] == [CATALOG_STATEMENT] * 3
    assert [parameters for _statement, parameters in connection.statements[3:6]] == [
        ("integration", view.view_name) for view in PROJECT4_VIEWS
    ]
    assert statements[6:] == [
        build_count_statement(MODEL_METADATA_VIEW),
        build_select_statement(MODEL_METADATA_VIEW),
        build_count_statement(PREDICTION_OUTPUTS_VIEW),
        build_latest_run_record_statement(),
        build_selection_count_statement(PREDICTION_OUTPUTS_VIEW),
        build_select_statement(PREDICTION_OUTPUTS_VIEW),
        build_count_statement(DRIFT_VALIDATION_ROLLBACK_VIEW),
        build_select_statement(DRIFT_VALIDATION_ROLLBACK_VIEW),
    ]
    assert len(opened) == 1
    assert connection.calls == ["rollback", "close"]
    assert set(result) == {view.view_name for view in PROJECT4_VIEWS}
    assert result["model_metadata"].selected_row_count == 2
    assert result["model_metadata"].total_row_count == 2
    assert result["prediction_outputs"].total_row_count == 1
    assert [
        (read.slice_limit, read.truncated, read.selection_row_count)
        for read in (result[view.view_name] for view in PROJECT4_VIEWS)
    ] == [(None, False, 2), (2_000, False, 0), (1_000, False, 1)]
    # The one prediction of the sample is an online one: it belongs to no run.
    assert result["prediction_outputs"].selected_row_count == 0
    assert result["prediction_outputs"].batch_run == Project4BatchRun(None, None)
    assert result["model_metadata"].batch_run is None
    assert result["drift_validation_rollback"].batch_run is None


def test_rows_keep_contract_column_order_and_native_types() -> None:
    connection = FakeConnection(rows_by_view=sample_rows())
    reader, _opened = build_reader(connection)

    row = reader.read_view(MODEL_METADATA_VIEW).rows[0]

    assert tuple(row) == MODEL_METADATA_VIEW.column_names
    assert isinstance(row["event_timestamp"], datetime) and row["event_timestamp"].tzinfo
    assert isinstance(row["model_id"], UUID)
    assert isinstance(row["baseline_anomaly_rate"], Decimal)
    assert row["is_active"] is True
    assert row["active_pointer_version"] == 4
    assert row["training_dataset_id"] is None
    assert row["archived_at"] is None


def test_a_view_outside_the_contract_is_refused_without_connecting() -> None:
    connection = FakeConnection()
    reader, opened = build_reader(connection)
    forged = Project4ViewSpec(
        source_id="project4.postgres.models",
        view_name="models",
        domain_tag="ml_model_registry",
        signature=MODEL_METADATA_VIEW.signature,
        columns=MODEL_METADATA_VIEW.columns,
        schema="ml",
    )
    copy_of_real_view = Project4ViewSpec(
        source_id=MODEL_METADATA_VIEW.source_id,
        view_name=MODEL_METADATA_VIEW.view_name,
        domain_tag=MODEL_METADATA_VIEW.domain_tag,
        signature=MODEL_METADATA_VIEW.signature,
        columns=MODEL_METADATA_VIEW.columns,
    )

    for view in (forged, copy_of_real_view):
        with pytest.raises(
            Project4ReaderError, match="three ML-Pipeline-Anomaly-Detection integration views"
        ):
            reader.read_view(view)

    assert opened == []
    assert connection.statements == []


@pytest.mark.parametrize("username", (None, "project4", "postgres"))
def test_a_config_without_the_reader_role_is_refused_without_connecting(
    username: str | None,
) -> None:
    connection = FakeConnection()
    config = PostgresConnectionConfig(
        host="127.0.0.1",
        port=5435,
        database="project4_ml",
        username=username,
    )
    reader, opened = build_reader(connection, config=config)

    with pytest.raises(Project4ReaderError, match="Refusing to connect") as raised:
        reader.read_all()

    assert opened == []
    assert connection.statements == []
    if username is not None:
        assert username not in str(raised.value)


@pytest.mark.parametrize("supplied", ("hunter2-value", ""), ids=("set", "empty"))
def test_the_reader_refuses_to_connect_while_the_password_variable_is_present(
    supplied: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(FORBIDDEN_VARIABLE, supplied)
    connection = FakeConnection(rows_by_view=sample_rows())
    reader, opened = build_reader(connection)

    with pytest.raises(Project4ReaderError) as raised:
        reader.read_all()

    message = str(raised.value)
    assert FORBIDDEN_VARIABLE in message
    assert "Refusing to connect" in message
    assert "pgpass file named by PGPASSFILE" in message
    assert "hunter2-value" not in message
    assert opened == []
    assert connection.statements == []


def test_the_reader_connects_when_the_password_variable_is_absent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(FORBIDDEN_VARIABLE, raising=False)
    connection = FakeConnection(rows_by_view=sample_rows())
    reader, opened = build_reader(connection)

    result = reader.read_all()

    assert len(opened) == 1
    assert set(result) == {view.view_name for view in PROJECT4_VIEWS}


def test_the_password_variable_is_refused_before_the_driver_is_imported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect_calls: list[Any] = []
    fake_driver = SimpleNamespace(
        connect=lambda **keywords: connect_calls.append(keywords),
        IsolationLevel=SimpleNamespace(REPEATABLE_READ="repeatable-read-level"),
    )
    monkeypatch.setitem(sys.modules, "psycopg", fake_driver)
    monkeypatch.setenv(FORBIDDEN_VARIABLE, "hunter2-value")

    with pytest.raises(Project4ReaderError, match=FORBIDDEN_VARIABLE) as raised:
        connect_with_psycopg(default_project4_postgres_config(), Project4ReadSettings())

    assert not isinstance(raised.value, Project4DriverMissingError)
    assert "hunter2-value" not in str(raised.value)
    assert connect_calls == []

    monkeypatch.setitem(sys.modules, "psycopg", None)
    with pytest.raises(Project4ReaderError, match=FORBIDDEN_VARIABLE) as raised_without_driver:
        connect_with_psycopg(default_project4_postgres_config(), Project4ReadSettings())

    assert not isinstance(raised_without_driver.value, Project4DriverMissingError)


@pytest.mark.parametrize(
    ("session", "expected_message", "statements_issued"),
    (
        (
            {"current_user": "project4"},
            "not running as the ML-Pipeline-Anomaly-Detection reader role",
            1,
        ),
        ({"read_only": "off"}, "not read-only", 2),
        ({"isolation": "read committed"}, "repeatable-read snapshot", 3),
    ),
)
def test_a_session_that_is_not_the_read_only_reader_session_is_refused(
    session: dict[str, str],
    expected_message: str,
    statements_issued: int,
) -> None:
    connection = FakeConnection(rows_by_view=sample_rows(), **session)
    reader, _opened = build_reader(connection)

    with pytest.raises(Project4ReaderError, match=expected_message):
        reader.read_all()

    assert len(connection.statements) == statements_issued
    assert connection.data_statements() == []
    assert connection.calls == ["rollback", "close"]


def drifted_catalogs() -> dict[str, list[tuple[str, str]]]:
    columns = [(column.name, column.data_type) for column in DRIFT_VALIDATION_ROLLBACK_VIEW.columns]
    return {
        "retyped": [(columns[0][0], "integer"), *columns[1:]],
        "extra-column": [*columns, ("new_column", "text")],
        "reordered": [columns[1], columns[0], *columns[2:]],
        "missing-column": columns[:-1],
        "not-visible": [],
    }


@pytest.mark.parametrize("drift", sorted(drifted_catalogs()))
def test_a_drifted_view_stops_the_whole_read_before_any_row_is_read(drift: str) -> None:
    connection = FakeConnection(
        rows_by_view=sample_rows(),
        catalog_overrides={DRIFT_VALIDATION_ROLLBACK_VIEW.view_name: drifted_catalogs()[drift]},
    )
    reader, _opened = build_reader(connection)

    with pytest.raises(Project4ContractDriftError, match="Nothing was read") as raised:
        reader.read_all()

    assert "integration.drift_validation_rollback" in str(raised.value)
    assert connection.data_statements() == []
    assert connection.calls == ["rollback", "close"]


def limit_parameters(connection: FakeConnection, view: Project4ViewSpec) -> list[tuple[Any, ...]]:
    return [
        parameters
        for statement, parameters in connection.statements
        if statement == build_select_statement(view)
    ]


@pytest.mark.parametrize(
    ("anomaly_count", "read_count", "truncated"),
    ((7, 3, True), (4, 3, True), (3, 3, False), (2, 2, False), (0, 0, False)),
)
def test_predictions_over_the_slice_limit_are_cut_and_reported_never_refused(
    anomaly_count: int, read_count: int, truncated: bool
) -> None:
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = anomalies_of_one_run(anomaly_count)
    connection = FakeConnection(rows_by_view=rows)
    reader, _opened = build_reader(
        connection, settings=Project4ReadSettings(prediction_slice_limit=3)
    )

    result = reader.read_all()[PREDICTION_OUTPUTS_VIEW.view_name]

    assert result.selected_row_count == read_count
    assert (result.slice_limit, result.truncated) == (3, truncated)
    assert result.selection_row_count == anomaly_count
    assert result.total_row_count == anomaly_count
    # The database is asked for the slice and never for a row more.
    assert limit_parameters(connection, PREDICTION_OUTPUTS_VIEW) == [(3,)]
    # The most anomalous rows are the ones taken: the lowest scores.
    assert sorted(row["source_record_id"] for row in result.rows) == sorted(
        f"prediction_outputs_row_{index}" for index in range(read_count)
    )


def test_only_the_anomalies_of_the_latest_batch_run_are_read() -> None:
    earlier, later = EVENT_TIME, EVENT_TIME + timedelta(hours=1)
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = [
        # The earlier run has the greater run id: the time decides, not the id.
        native_row(PREDICTION_OUTPUTS_VIEW, 0, batch_run_id=UUID(int=999), recorded_at=earlier),
        native_row(PREDICTION_OUTPUTS_VIEW, 1, batch_run_id=UUID(int=5), recorded_at=later),
        native_row(PREDICTION_OUTPUTS_VIEW, 2, batch_run_id=UUID(int=5), recorded_at=later),
        native_row(
            PREDICTION_OUTPUTS_VIEW, 3, batch_run_id=UUID(int=5), recorded_at=later,
            is_anomaly=False,
        ),
        # An online prediction belongs to no run, however late it was recorded.
        native_row(
            PREDICTION_OUTPUTS_VIEW, 4, batch_run_id=None,
            recorded_at=later + timedelta(hours=1),
        ),
    ]
    reader, _opened = build_reader(FakeConnection(rows_by_view=rows))

    result = reader.read_view(PREDICTION_OUTPUTS_VIEW)

    assert [row["source_record_id"] for row in result.rows] == [
        "prediction_outputs_row_1",
        "prediction_outputs_row_2",
    ]
    assert (result.selection_row_count, result.total_row_count) == (2, 5)
    assert result.truncated is False
    # The read records the run it took and when that run was recorded.
    assert result.batch_run == Project4BatchRun(batch_run_id=str(UUID(int=5)), recorded_at=later)


def test_the_run_check_names_the_same_run_as_the_selection() -> None:
    assert build_latest_run_record_statement() == (
        'SELECT "batch_run_id", "recorded_at" FROM "integration"."prediction_outputs" '
        'WHERE "batch_run_id" IS NOT NULL '
        'ORDER BY "recorded_at" DESC, "batch_run_id" DESC LIMIT 1'
    )
    assert build_latest_run_record_statement().split(" FROM ", 1)[1] == (
        build_latest_run_statement().split(" FROM ", 1)[1]
    )


def test_a_prediction_read_with_no_batch_run_gives_no_rows_and_no_run() -> None:
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = [
        native_row(PREDICTION_OUTPUTS_VIEW, index, batch_run_id=None) for index in range(4)
    ]
    reader, _opened = build_reader(FakeConnection(rows_by_view=rows))

    result = reader.read_view(PREDICTION_OUTPUTS_VIEW)

    assert result.rows == ()
    assert (result.selection_row_count, result.total_row_count) == (0, 4)
    assert (result.slice_limit, result.truncated) == (2_000, False)
    assert result.batch_run == Project4BatchRun(batch_run_id=None, recorded_at=None)


def test_a_row_from_another_run_than_the_run_check_names_stops_the_read() -> None:
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = anomalies_of_one_run(2)
    connection = FakeConnection(rows_by_view=rows)
    connection.run_override = (UUID(int=901), EVENT_TIME)
    reader, _opened = build_reader(connection)

    with pytest.raises(Project4ReaderError, match="not from the latest batch run"):
        reader.read_all()
    assert connection.calls == ["rollback", "close"]


@pytest.mark.parametrize("answer", [[(None, EVENT_TIME)], [(ONE_RUN, None)], [(ONE_RUN,)]])
def test_a_run_check_with_an_unexpected_answer_stops_the_read(answer: list[Any]) -> None:
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = anomalies_of_one_run(2)
    connection = FakeConnection(rows_by_view=rows)
    connection.run_override = answer[0]
    reader, _opened = build_reader(connection)

    with pytest.raises(Project4ReaderError, match="run check: unexpected result"):
        reader.read_all()


def test_the_drift_view_gives_its_newest_rows_and_says_when_it_left_some() -> None:
    rows = sample_rows()
    rows[DRIFT_VALIDATION_ROLLBACK_VIEW.view_name] = [
        native_row(
            DRIFT_VALIDATION_ROLLBACK_VIEW,
            index,
            event_timestamp=EVENT_TIME + timedelta(minutes=index),
        )
        for index in range(5)
    ]
    connection = FakeConnection(rows_by_view=rows)
    reader, _opened = build_reader(connection, settings=Project4ReadSettings(drift_slice_limit=2))

    result = reader.read_view(DRIFT_VALIDATION_ROLLBACK_VIEW)
    whole, _opened = build_reader(
        FakeConnection(rows_by_view=rows), settings=Project4ReadSettings(drift_slice_limit=5)
    )

    assert [row["source_record_id"] for row in result.rows] == [
        "drift_validation_rollback_row_3",
        "drift_validation_rollback_row_4",
    ]
    assert (result.slice_limit, result.truncated, result.selection_row_count) == (2, True, 5)
    assert limit_parameters(connection, DRIFT_VALIDATION_ROLLBACK_VIEW) == [(2,)]
    assert whole.read_view(DRIFT_VALIDATION_ROLLBACK_VIEW).truncated is False


def test_the_model_registry_is_read_in_full_or_refused_never_cut() -> None:
    rows = sample_rows()
    rows[MODEL_METADATA_VIEW.view_name] = [
        native_row(MODEL_METADATA_VIEW, index) for index in range(4)
    ]
    connection = FakeConnection(rows_by_view=rows)
    reader, _opened = build_reader(connection, settings=Project4ReadSettings(max_rows_per_view=3))

    with pytest.raises(Project4ReaderError, match="more than 3 rows. Nothing was read"):
        reader.read_all()

    assert limit_parameters(connection, MODEL_METADATA_VIEW) == [(4,)]
    assert limit_parameters(connection, PREDICTION_OUTPUTS_VIEW) == []

    exact_limit_reader, _opened = build_reader(
        FakeConnection(rows_by_view=rows),
        settings=Project4ReadSettings(max_rows_per_view=4),
    )
    read = exact_limit_reader.read_view(MODEL_METADATA_VIEW)
    assert (read.selected_row_count, read.slice_limit, read.truncated) == (4, None, False)


def test_a_slice_that_does_not_hold_what_its_count_promises_stops_the_read() -> None:
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = anomalies_of_one_run(2)
    connection = FakeConnection(rows_by_view=rows)
    connection.selection_count = 5
    reader, _opened = build_reader(connection)

    with pytest.raises(Project4ReaderError, match="does not hold the rows its count promises"):
        reader.read_all()


def test_the_slice_limits_are_fixed_numbers() -> None:
    settings = Project4ReadSettings()

    assert (settings.prediction_slice_limit, settings.drift_slice_limit) == (2_000, 1_000)
    assert settings.max_rows_per_view == 5_000
    for name in ("prediction_slice_limit", "drift_slice_limit"):
        with pytest.raises(ValueError, match="positive integer"):
            Project4ReadSettings(**{name: 0})


def test_rows_are_fetched_in_batches_of_the_configured_size() -> None:
    rows = sample_rows()
    rows[PREDICTION_OUTPUTS_VIEW.view_name] = anomalies_of_one_run(7)
    connection = FakeConnection(rows_by_view=rows)
    reader, _opened = build_reader(connection, settings=Project4ReadSettings(fetch_batch_size=3))

    result = reader.read_view(PREDICTION_OUTPUTS_VIEW)

    assert result.selected_row_count == 7
    assert set(connection.fetch_sizes) == {3}
    assert [row["source_record_id"] for row in result.rows] == [
        f"prediction_outputs_row_{index}" for index in range(7)
    ]


def test_no_write_is_possible_through_the_public_interface() -> None:
    connection = FakeConnection(rows_by_view=sample_rows())
    reader, _opened = build_reader(connection)

    reader.read_all()
    for view in PROJECT4_VIEWS:
        reader.read_view(view)

    for statement, _parameters in connection.statements:
        assert statement.startswith(("SELECT ", "SHOW "))
        assert not WRITE_WORDS.search(statement)
        assert ";" not in statement
    assert "commit" not in connection.calls

    public_callables = [
        value
        for name, value in vars(reader_module).items()
        if not name.startswith("_")
        and inspect.isfunction(value)
        and value.__module__ == reader_module.__name__
    ] + [
        value
        for name, value in vars(Project4ViewReader).items()
        if not name.startswith("_") and inspect.isfunction(value)
    ]
    assert len(public_callables) >= 8
    for function in public_callables:
        parameter_names = set(inspect.signature(function).parameters)
        assert not parameter_names & {"sql", "query", "statement", "where", "columns", "table"}

    source = inspect.getsource(reader_module)
    code_lines = [line for line in source.splitlines() if "SELECT" in line or "SHOW " in line]
    assert code_lines
    for line in code_lines:
        assert not WRITE_WORDS.search(line)
    assert ".commit(" not in source
    assert ".execute(statement, parameters)" in source
    assert source.count(".execute(") == 1
    assert "autocommit=False" in source


@pytest.mark.parametrize("failing_step", ("connect", "SELECT current_user", "information_schema"))
def test_driver_errors_never_leak_connection_details(failing_step: str) -> None:
    if failing_step == "connect":

        def failing_factory(config: Any, settings: Any) -> Any:
            raise RuntimeError(LEAKY_DRIVER_MESSAGE)

        reader = Project4ViewReader(
            config=default_project4_postgres_config(),
            connection_factory=failing_factory,
        )
    else:
        reader, _opened = build_reader(FakeConnection(fail_on=failing_step))

    with pytest.raises(Project4ReaderError) as raised:
        reader.read_all()

    message = str(raised.value)
    assert "127.0.0.1:5435/project4_ml" in message
    assert "RuntimeError" in message
    for forbidden in ("password", "FATAL", "hunter2-value", "dsn=", READER_ROLE, "user"):
        assert forbidden not in message
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__ is True


def test_reader_repr_shows_only_the_non_secret_target() -> None:
    reader, _opened = build_reader(FakeConnection())
    text = repr(reader)

    assert text.startswith("Project4ViewReader(target=")
    assert "127.0.0.1:5435/project4_ml" in text
    assert READER_ROLE not in text
    assert "username" not in text


def test_missing_driver_is_reported_with_the_extra_to_install(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "psycopg", None)

    with pytest.raises(Project4DriverMissingError, match=r'pip install "\.\[project4\]"'):
        connect_with_psycopg(default_project4_postgres_config(), Project4ReadSettings())


def test_default_connection_is_read_only_bounded_and_passes_no_password(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}
    connection = SimpleNamespace(read_only=None, isolation_level=None)

    def fake_connect(**keywords: Any) -> Any:
        seen.update(keywords)
        return connection

    fake_driver = SimpleNamespace(
        connect=fake_connect,
        IsolationLevel=SimpleNamespace(REPEATABLE_READ="repeatable-read-level"),
    )
    monkeypatch.setitem(sys.modules, "psycopg", fake_driver)
    settings = Project4ReadSettings(connect_timeout_seconds=7, statement_timeout_ms=12_000)

    result = connect_with_psycopg(default_project4_postgres_config(), settings)

    assert result is connection
    assert seen == {
        "host": "127.0.0.1",
        "port": 5435,
        "dbname": "project4_ml",
        "user": READER_ROLE,
        "connect_timeout": 7,
        "application_name": "project5_view_reader",
        "options": build_session_options(settings),
        "autocommit": False,
    }
    assert not {"password", "passfile", "conninfo", "dsn"} & set(seen)
    assert seen["options"] == (
        "-c default_transaction_read_only=on -c statement_timeout=12000 "
        "-c lock_timeout=12000 -c idle_in_transaction_session_timeout=24000"
    )
    assert connection.read_only is True
    assert connection.isolation_level == "repeatable-read-level"


@pytest.mark.parametrize("invalid", (0, -1, True, 2.5, "5"))
def test_read_settings_accept_only_positive_integers(invalid: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        Project4ReadSettings(statement_timeout_ms=invalid)


def test_records_have_the_agreed_shape_and_render_through_the_templates() -> None:
    rows = sample_rows()
    texts: dict[str, str] = {}

    for view in PROJECT4_VIEWS:
        records = build_project4_source_records(view, rows[view.view_name], pipeline_run_id="run_1")
        record = records[0]
        assert record.source_id == view.source_id
        assert record.source_project == "project4"
        assert record.source_system == "postgresql"
        assert record.source_entity == view.view_name
        assert record.domain_tag == view.domain_tag
        assert record.schema_version == "project4.integration.v1"
        assert record.event_timestamp == EVENT_TIME
        assert tuple(record.payload) == view.column_names
        assert record.pipeline_run_id == "run_1"
        assert len(record.document_hash) == 64

        mapping = {**record.to_source_metadata(), "text": record.text, "payload": record.payload}
        text = render_source_record_text(mapping)
        texts[view.view_name] = text
        for marker in ("None", "Decimal(", "UUID(", "datetime", "unknown"):
            assert marker not in text
        assert text.startswith("ML-Pipeline-Anomaly-Detection ")
        assert "Event timestamp: 2026-11-16T04:18:54.069261+00:00." in text

    assert "Model isolation_forest version v004." in texts["model_metadata"]
    assert "Baseline anomaly rate: 0.6412." in texts["model_metadata"]
    assert "Training dataset id" not in texts["model_metadata"]
    assert "Anomaly flag: true." in texts["prediction_outputs"]
    assert "Batch run id" not in texts["prediction_outputs"]
    assert "Rollback from model version v005 to model version v004." in (
        texts["drift_validation_rollback"]
    )
    assert "Target model version: v004." in texts["drift_validation_rollback"]


def test_records_are_refused_when_a_row_breaks_the_lineage_contract() -> None:
    wrong_tag = native_row(MODEL_METADATA_VIEW, 0, domain_tag="another_tag")
    wrong_columns = dict(native_row(MODEL_METADATA_VIEW, 0))
    wrong_columns.pop("notes")

    with pytest.raises(Project4ReaderError, match="unexpected domain_tag"):
        build_project4_source_records(MODEL_METADATA_VIEW, [wrong_tag])
    with pytest.raises(Project4ReaderError, match="contract columns"):
        build_project4_source_records(MODEL_METADATA_VIEW, [wrong_columns])


def test_importing_the_reader_does_not_import_the_driver() -> None:
    program = (
        "import sys\n"
        "import project5_ai.sources.project4_reader\n"
        "import project5_ai.api.app\n"
        "assert 'psycopg' not in sys.modules, 'driver was imported'\n"
        "print('driver not imported')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "driver not imported"


def test_the_driver_is_an_optional_extra_that_ci_does_not_install() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    extras = project["optional-dependencies"]
    workflow = (REPO_ROOT / ".github/workflows/project5-validation.yml").read_text(encoding="utf-8")
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    assert extras["project4"] == ["psycopg[binary]>=3.3.9,<4.0.0"]
    assert not [name for name in project["dependencies"] if "psycopg" in name]
    assert not [name for name in extras["dev"] if "psycopg" in name]
    assert [name for name in project["dependencies"] if name.lower().startswith("pydantic")]
    assert [name for name in project["dependencies"] if name.lower().startswith("pyyaml")]
    assert "project4" not in workflow
    assert "psycopg" not in workflow
    assert "project4" not in dockerfile
