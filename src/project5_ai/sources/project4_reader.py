"""Read-only reader for the three ML-Pipeline-Anomaly-Detection integration views.

The reader returns rows from the views listed in project4_views.py and from
nothing else. Every statement it can issue is built in this module from the
identifiers of that specification. Callers cannot pass SQL or identifiers.

Safety properties:

- It connects only as the ML-Pipeline-Anomaly-Detection reader role and refuses any other identity.
- It refuses to connect while PGPASSWORD is present in the environment. The
  password is never handled here: libpq reads it from the pgpass file named by
  PGPASSFILE.
- The session is read-only, with statement and connect timeouts. The reader
  checks with the server that the session really is read-only before it reads.
- Before any row is read, the column signature of every requested view is
  computed from the database catalog and compared with the recorded signature.
  A drifted view stops the whole read, so nothing is half-ingested.
- The database driver is optional and is imported only when a connection is
  opened.
- Two views are read as a bounded slice, chosen and cut in the database, so the
  reader never fetches more rows than the slice holds:
  prediction_outputs gives the anomalies of the latest batch run only, at most
  prediction_slice_limit of them; drift_validation_rollback gives its newest
  drift_slice_limit rows. A slice that leaves rows behind is reported with
  truncated = True. The slices are fixed choices in this module.
- The prediction read records the run it took: batch_run_id and the
  recorded_at of that run, both read in the same snapshot as the rows. Every
  row read must carry that batch_run_id. When the anomaly platform holds no batch run the
  read gives no rows, is not truncated and records no run.
- model_metadata is read in full. More than max_rows_per_view rows there is
  refused, never cut: a registry with a missing version would mislead.
- Driver errors are replaced by messages that carry no connection parameters.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Final

from project5_ai.sources.base import ExtractedSourceRecord
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project4_adapter import PROJECT4_READER_ROLE
from project5_ai.sources.project4_views import (
    DRIFT_VALIDATION_ROLLBACK_VIEW,
    PREDICTION_OUTPUTS_VIEW,
    PROJECT4_SOURCE_SYSTEM,
    PROJECT4_VIEWS,
    Project4ViewColumn,
    Project4ViewSpec,
    compute_view_signature,
)

DRIVER_EXTRA: Final[str] = "project4"
SOURCE_PROJECT: Final[str] = "project4"
ANOMALY_FLAG_COLUMN: Final[str] = "is_anomaly"
# A batch run is named by batch_run_id. The anomaly platform writes one run in one
# transaction, so every row of a run has the same recorded_at, and the latest
# run is the one whose rows were recorded last. Online predictions have no
# batch_run_id and belong to no run.
RUN_ID_COLUMN: Final[str] = "batch_run_id"
RUN_ORDER_COLUMN: Final[str] = "recorded_at"
SEGMENT_COLUMN: Final[str] = "entity_type"
SCORE_COLUMN: Final[str] = "anomaly_score"
EVENT_TYPE_COLUMN: Final[str] = "event_type"
SLICE_RANK_ALIAS: Final[str] = "slice_rank"
# Text is compared byte by byte in the orderings that choose a slice, so the
# choice does not depend on the locale of the database.
BYTE_ORDER: Final[str] = 'COLLATE "C"'
PREDICTION_SLICE_LIMIT: Final[int] = 2_000
DRIFT_SLICE_LIMIT: Final[int] = 1_000
READ_ONLY_SETTING: Final[str] = "on"
REQUIRED_ISOLATION: Final[str] = "repeatable read"
FORBIDDEN_ENVIRONMENT_VARIABLE: Final[str] = "PGPASSWORD"
PGPASS_FILE_VARIABLE: Final[str] = "PGPASSFILE"

_IDENTIFIER: Final[re.Pattern[str]] = re.compile(r"[a-z_][a-z0-9_]*")

SESSION_ROLE_STATEMENT: Final[str] = "SELECT current_user"
SESSION_READ_ONLY_STATEMENT: Final[str] = "SHOW transaction_read_only"
SESSION_ISOLATION_STATEMENT: Final[str] = "SHOW transaction_isolation"
CATALOG_STATEMENT: Final[str] = (
    "SELECT column_name, data_type FROM information_schema.columns "
    "WHERE table_schema = %s AND table_name = %s ORDER BY ordinal_position"
)


class Project4ReaderError(RuntimeError):
    """An ML-Pipeline-Anomaly-Detection read was refused or failed. The message is safe to log."""


class Project4DriverMissingError(Project4ReaderError):
    """The optional database driver is not installed."""


class Project4ContractDriftError(Project4ReaderError):
    """A view in the database no longer matches the recorded contract."""


@dataclass(frozen=True, slots=True)
class Project4ReadSettings:
    """Limits for one read. All values are fixed numbers, never SQL text."""

    connect_timeout_seconds: int = 5
    statement_timeout_ms: int = 30_000
    fetch_batch_size: int = 1_000
    max_rows_per_view: int = 5_000
    prediction_slice_limit: int = PREDICTION_SLICE_LIMIT
    drift_slice_limit: int = DRIFT_SLICE_LIMIT

    def __post_init__(self) -> None:
        for name in (
            "connect_timeout_seconds",
            "statement_timeout_ms",
            "fetch_batch_size",
            "max_rows_per_view",
            "prediction_slice_limit",
            "drift_slice_limit",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class Project4BatchRun:
    """The batch run a prediction read took, or the fact that there was none.

    batch_run_id and recorded_at are both None when the anomaly platform holds no batch
    run. recorded_at is the greatest recorded_at of the run's rows.
    """

    batch_run_id: str | None
    recorded_at: datetime | None

    def __post_init__(self) -> None:
        if (self.batch_run_id is None) != (self.recorded_at is None):
            raise ValueError("a batch run has both an id and a recorded_at, or neither.")
        if self.batch_run_id is not None and not self.batch_run_id:
            raise ValueError("batch_run_id must not be empty.")


@dataclass(frozen=True, slots=True)
class Project4ViewRead:
    """The rows read from one view, with the counts needed to judge coverage.

    total_row_count is every row of the view. selection_row_count is how many
    rows the selection rule of the view matches before any limit. slice_limit
    is the most rows a sliced view gives, or None for a view read in full.
    truncated is True when the selection holds more rows than were read.
    batch_run is the run a prediction read took; it is None for the other
    views.
    """

    view_name: str
    rows: tuple[dict[str, Any], ...]
    total_row_count: int
    selection_row_count: int
    slice_limit: int | None = None
    truncated: bool = False
    batch_run: Project4BatchRun | None = None

    @property
    def selected_row_count(self) -> int:
        return len(self.rows)


ConnectionFactory = Callable[[PostgresConnectionConfig, Project4ReadSettings], Any]


def quote_identifier(name: str) -> str:
    """Return a double-quoted identifier. Only plain lower-case names are allowed."""
    if not _IDENTIFIER.fullmatch(name):
        raise ValueError("identifier is not a plain lower-case name.")
    return f'"{name}"'


def qualified_view_name(view: Project4ViewSpec) -> str:
    """Return the quoted schema-qualified view name."""
    return f"{quote_identifier(view.schema)}.{quote_identifier(view.view_name)}"


def build_count_statement(view: Project4ViewSpec) -> str:
    """Return the statement that counts every row of a view."""
    return f"SELECT count(*) FROM {qualified_view_name(view)}"


def _latest_run_query(select_list: str) -> str:
    run_id = quote_identifier(RUN_ID_COLUMN)
    return (
        f"SELECT {select_list} FROM {qualified_view_name(PREDICTION_OUTPUTS_VIEW)} "
        f"WHERE {run_id} IS NOT NULL "
        f"ORDER BY {quote_identifier(RUN_ORDER_COLUMN)} DESC, {run_id} DESC LIMIT 1"
    )


def build_latest_run_statement() -> str:
    """Return the statement that names the latest batch run.

    The ordering is total: two runs with the same recorded_at are told apart
    by batch_run_id.
    """
    return _latest_run_query(quote_identifier(RUN_ID_COLUMN))


def build_latest_run_record_statement() -> str:
    """Return the statement that gives the latest batch run and its recorded_at.

    It picks the same row as build_latest_run_statement, so it names the same
    run. It returns no row when the anomaly platform holds no batch run.
    """
    return _latest_run_query(
        f"{quote_identifier(RUN_ID_COLUMN)}, {quote_identifier(RUN_ORDER_COLUMN)}"
    )


def build_prediction_selection() -> str:
    """Return the predicate of the prediction read: anomalies of the latest batch run."""
    return (
        f"{quote_identifier(ANOMALY_FLAG_COLUMN)} IS TRUE "
        f"AND {quote_identifier(RUN_ID_COLUMN)} = ({build_latest_run_statement()})"
    )


def build_selection_count_statement(view: Project4ViewSpec) -> str:
    """Return the statement that counts the rows the selection rule of a view matches."""
    if view is PREDICTION_OUTPUTS_VIEW:
        return f"{build_count_statement(view)} WHERE {build_prediction_selection()}"
    return build_count_statement(view)


def build_select_statement(view: Project4ViewSpec) -> str:
    """Return the statement that reads a view with an explicit column list.

    Every statement takes one parameter, its row limit, and the database does
    the ordering and the cut.

    prediction_outputs: the anomalies of the latest batch run. Inside each
    entity_type they are ranked from the lowest anomaly_score, which is the
    most anomalous, with source_record_id as the tie-break. The slice takes
    rank 1 of every entity_type, then rank 2 of every entity_type, and so on.
    A small entity_type is therefore taken whole and the large ones share the
    rest equally. The ordering is total: source_record_id is unique inside one
    run, so no two rows of an entity_type share a rank, and no two rows share
    a rank and an entity_type.

    drift_validation_rollback: the newest rows by event_timestamp. The
    tie-break is event_type, then source_record_id, which is unique inside one
    event_type.

    model_metadata: every row.

    The rows of a slice are returned by event_timestamp and source_record_id,
    the order every view was read in before the slices existed.
    """
    columns = ", ".join(quote_identifier(column.name) for column in view.columns)
    source = qualified_view_name(view)
    order = ", ".join(
        quote_identifier(name) for name in ("event_timestamp", "source_record_id")
    )
    record_id = f"{quote_identifier('source_record_id')} {BYTE_ORDER}"

    if view is PREDICTION_OUTPUTS_VIEW:
        segment = quote_identifier(SEGMENT_COLUMN)
        rank = quote_identifier(SLICE_RANK_ALIAS)
        ranked = (
            f"SELECT {columns}, row_number() OVER (PARTITION BY {segment} "
            f"ORDER BY {quote_identifier(SCORE_COLUMN)}, {record_id}) AS {rank} "
            f"FROM {source} WHERE {build_prediction_selection()}"
        )
        chosen = (
            f'SELECT {columns} FROM ({ranked}) AS "ranked" '
            f"ORDER BY {rank}, {segment} {BYTE_ORDER} LIMIT %s"
        )
        return f'SELECT {columns} FROM ({chosen}) AS "slice" ORDER BY {order}'

    if view is DRIFT_VALIDATION_ROLLBACK_VIEW:
        newest = (
            f"SELECT {columns} FROM {source} "
            f"ORDER BY {quote_identifier('event_timestamp')} DESC NULLS LAST, "
            f"{quote_identifier(EVENT_TYPE_COLUMN)} {BYTE_ORDER}, {record_id} LIMIT %s"
        )
        return f'SELECT {columns} FROM ({newest}) AS "slice" ORDER BY {order}'

    return f"SELECT {columns} FROM {source} ORDER BY {order} LIMIT %s"


def build_session_options(settings: Project4ReadSettings) -> str:
    """Return the libpq options that make the session read-only and bounded."""
    return (
        "-c default_transaction_read_only=on "
        f"-c statement_timeout={settings.statement_timeout_ms} "
        f"-c lock_timeout={settings.statement_timeout_ms} "
        f"-c idle_in_transaction_session_timeout={settings.statement_timeout_ms * 2}"
    )


def require_password_variable_is_absent() -> None:
    """Refuse to continue while the password environment variable is present.

    The variable is refused whatever it holds, including an empty string. Its
    value is never read into a message.
    """
    if FORBIDDEN_ENVIRONMENT_VARIABLE in os.environ:
        raise Project4ReaderError(
            f"{FORBIDDEN_ENVIRONMENT_VARIABLE} is present in the environment. Refusing to "
            "connect: the ML-Pipeline-Anomaly-Detection password must come from the pgpass "
            "file named by "
            f"{PGPASS_FILE_VARIABLE}. Unset {FORBIDDEN_ENVIRONMENT_VARIABLE} and run again."
        )


def connect_with_psycopg(
    config: PostgresConnectionConfig,
    settings: Project4ReadSettings,
) -> Any:
    """Open a read-only connection with the optional psycopg driver.

    No password is passed. libpq takes it from the file named by PGPASSFILE.
    """
    require_password_variable_is_absent()

    try:
        import psycopg
    except ImportError:
        raise Project4DriverMissingError(
            "The ML-Pipeline-Anomaly-Detection reader needs the optional database driver. "
            f'Install it with: pip install ".[{DRIVER_EXTRA}]"'
        ) from None

    connection = psycopg.connect(
        host=config.host,
        port=config.port,
        dbname=config.database,
        user=config.username,
        connect_timeout=settings.connect_timeout_seconds,
        application_name="project5_view_reader",
        options=build_session_options(settings),
        autocommit=False,
    )
    connection.read_only = True
    connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return connection


def _require_contract_view(view: Project4ViewSpec) -> None:
    if not any(view is known_view for known_view in PROJECT4_VIEWS):
        raise Project4ReaderError(
            "Only the three ML-Pipeline-Anomaly-Detection integration views in the contract "
            "can be read."
        )


def _require_reader_identity(config: PostgresConnectionConfig) -> None:
    if config.username is None:
        raise Project4ReaderError(
            "No reader role is configured for this connection. Refusing to connect."
        )
    if config.username != PROJECT4_READER_ROLE:
        raise Project4ReaderError(
            "ML-Pipeline-Anomaly-Detection is read only through its read-only reader role. "
            "Refusing to connect."
        )


@dataclass(frozen=True, slots=True, repr=False)
class Project4ViewReader:
    """Reads the ML-Pipeline-Anomaly-Detection integration views. It has no method that writes."""

    config: PostgresConnectionConfig
    settings: Project4ReadSettings = field(default_factory=Project4ReadSettings)
    connection_factory: ConnectionFactory = connect_with_psycopg

    def __repr__(self) -> str:
        return f"Project4ViewReader(target={self.config.checked_value!r})"

    def read_view(self, view: Project4ViewSpec) -> Project4ViewRead:
        """Read one contract view."""
        return self.read_views((view,))[view.view_name]

    def read_all(self) -> dict[str, Project4ViewRead]:
        """Read all three contract views in one read-only transaction."""
        return self.read_views(PROJECT4_VIEWS)

    def read_views(self, views: Sequence[Project4ViewSpec]) -> dict[str, Project4ViewRead]:
        """Read the given contract views. Either every view is read or none is."""
        for view in views:
            _require_contract_view(view)
        _require_reader_identity(self.config)
        require_password_variable_is_absent()

        with self._guard("connect"):
            connection = self.connection_factory(self.config, self.settings)

        try:
            self._verify_session(connection)
            for view in views:
                self._verify_signature(connection, view)
            return {view.view_name: self._read_rows(connection, view) for view in views}
        finally:
            self._close(connection)

    @contextmanager
    def _guard(self, step: str) -> Iterator[None]:
        """Replace any driver error with a message that names no connection detail."""
        try:
            yield
        except Project4ReaderError:
            raise
        except Exception as error:
            state = getattr(error, "sqlstate", None)
            suffix = f", SQLSTATE {state}" if isinstance(state, str) and state else ""
            raise Project4ReaderError(
                f"ML-Pipeline-Anomaly-Detection read failed during {step} "
                f"for {self.config.checked_value} "
                f"({type(error).__name__}{suffix})."
            ) from None

    def _fetch_all(
        self,
        connection: Any,
        step: str,
        statement: str,
        parameters: tuple[Any, ...] = (),
    ) -> list[tuple[Any, ...]]:
        with self._guard(step):
            cursor = connection.cursor()
            try:
                cursor.execute(statement, parameters)
                rows: list[tuple[Any, ...]] = []
                while True:
                    batch = cursor.fetchmany(self.settings.fetch_batch_size)
                    if not batch:
                        break
                    rows.extend(tuple(row) for row in batch)
                return rows
            finally:
                cursor.close()

    def _fetch_value(self, connection: Any, step: str, statement: str) -> Any:
        rows = self._fetch_all(connection, step, statement)
        if len(rows) != 1 or len(rows[0]) != 1:
            raise Project4ReaderError(
                f"ML-Pipeline-Anomaly-Detection read failed during {step}: unexpected result."
            )
        return rows[0][0]

    def _verify_session(self, connection: Any) -> None:
        role = self._fetch_value(connection, "session check", SESSION_ROLE_STATEMENT)
        if role != PROJECT4_READER_ROLE:
            raise Project4ReaderError(
                "The session is not running as the ML-Pipeline-Anomaly-Detection reader role. "
                "Refusing to read."
            )

        read_only = self._fetch_value(connection, "session check", SESSION_READ_ONLY_STATEMENT)
        if read_only != READ_ONLY_SETTING:
            raise Project4ReaderError("The session is not read-only. Refusing to read.")

        isolation = self._fetch_value(connection, "session check", SESSION_ISOLATION_STATEMENT)
        if isolation != REQUIRED_ISOLATION:
            raise Project4ReaderError(
                "The session does not use a repeatable-read snapshot. Refusing to read."
            )

    def _verify_signature(self, connection: Any, view: Project4ViewSpec) -> None:
        rows = self._fetch_all(
            connection,
            "contract check",
            CATALOG_STATEMENT,
            (view.schema, view.view_name),
        )
        if not rows:
            raise Project4ContractDriftError(
                f"{view.qualified_name} is not visible to the reader role. Nothing was read."
            )

        found_columns = tuple(Project4ViewColumn(str(name), str(kind)) for name, kind in rows)
        found_signature = compute_view_signature(found_columns)
        if found_columns != view.columns or found_signature != view.signature:
            raise Project4ContractDriftError(
                f"{view.qualified_name} has column signature {found_signature} "
                f"({len(found_columns)} columns), but the contract records "
                f"{view.signature} ({view.column_count} columns). Nothing was read. "
                "Review the change in ML-Pipeline-Anomaly-Detection and update the contract first."
            )

    def _slice_limit(self, view: Project4ViewSpec) -> int | None:
        """Return the slice limit of a sliced view, or None for a view read in full."""
        if view is PREDICTION_OUTPUTS_VIEW:
            return self.settings.prediction_slice_limit
        if view is DRIFT_VALIDATION_ROLLBACK_VIEW:
            return self.settings.drift_slice_limit
        return None

    def _latest_batch_run(self, connection: Any) -> Project4BatchRun:
        """Return the latest batch run, read in the snapshot of the rows."""
        rows = self._fetch_all(connection, "run check", build_latest_run_record_statement())
        if not rows:
            return Project4BatchRun(batch_run_id=None, recorded_at=None)
        if len(rows) != 1 or len(rows[0]) != 2:
            raise Project4ReaderError(
                "ML-Pipeline-Anomaly-Detection read failed during run check: unexpected result."
            )
        run_id, recorded_at = rows[0]
        if run_id is None or not isinstance(recorded_at, datetime):
            raise Project4ReaderError(
                "ML-Pipeline-Anomaly-Detection read failed during run check: unexpected result."
            )
        return Project4BatchRun(batch_run_id=str(run_id), recorded_at=recorded_at)

    def _read_rows(self, connection: Any, view: Project4ViewSpec) -> Project4ViewRead:
        total = int(self._fetch_value(connection, "row count", build_count_statement(view)))
        slice_limit = self._slice_limit(view)
        batch_run: Project4BatchRun | None = None

        if slice_limit is None:
            selection = total
            limit = self.settings.max_rows_per_view
            rows = self._fetch_all(
                connection,
                "row read",
                build_select_statement(view),
                (limit + 1,),
            )
            if len(rows) > limit:
                raise Project4ReaderError(
                    f"{view.qualified_name}: the view holds more than {limit} rows. "
                    "Nothing was read. This view is read in full or not at all."
                )
        else:
            selection = total
            if view is PREDICTION_OUTPUTS_VIEW:
                batch_run = self._latest_batch_run(connection)
                selection = int(
                    self._fetch_value(
                        connection,
                        "selection count",
                        build_selection_count_statement(view),
                    )
                )
            rows = self._fetch_all(
                connection,
                "row read",
                build_select_statement(view),
                (slice_limit,),
            )
            # The count and the rows come from one snapshot, so they must agree.
            if len(rows) != min(selection, slice_limit):
                raise Project4ReaderError(
                    f"{view.qualified_name}: the slice does not hold the rows its count "
                    "promises. Nothing was read."
                )

        names = view.column_names
        for row in rows:
            if len(row) != len(names):
                raise Project4ReaderError(
                    f"{view.qualified_name}: a row does not have {len(names)} columns."
                )

        if batch_run is not None:
            # The rows were chosen by the same rule in the same snapshot, so each
            # one belongs to the run named above.
            run_index = names.index(RUN_ID_COLUMN)
            if any(
                row[run_index] is None or str(row[run_index]) != batch_run.batch_run_id
                for row in rows
            ):
                raise Project4ReaderError(
                    f"{view.qualified_name}: a row read is not from the latest batch run. "
                    "Nothing was read."
                )

        return Project4ViewRead(
            view_name=view.view_name,
            rows=tuple(dict(zip(names, row, strict=True)) for row in rows),
            total_row_count=total,
            selection_row_count=selection,
            slice_limit=slice_limit,
            truncated=slice_limit is not None and selection > slice_limit,
            batch_run=batch_run,
        )

    def _close(self, connection: Any) -> None:
        for action in ("rollback", "close"):
            try:
                getattr(connection, action)()
            except Exception:  # noqa: BLE001 - closing must never raise or leak details
                continue


def build_project4_source_records(
    view: Project4ViewSpec,
    rows: Sequence[dict[str, Any]],
    *,
    pipeline_run_id: str | None = None,
) -> tuple[ExtractedSourceRecord, ...]:
    """Turn view rows into source records in the shape the templates expect.

    Lineage fields are at the top level of the record. Every view column,
    lineage columns included, is under payload with the type the driver
    returned (datetime, Decimal, UUID, bool, None).
    """
    _require_contract_view(view)
    expected = {
        "source_project": SOURCE_PROJECT,
        "source_system": PROJECT4_SOURCE_SYSTEM,
        "source_entity": view.view_name,
        "schema_version": view.schema_version,
        "domain_tag": view.domain_tag,
    }
    records: list[ExtractedSourceRecord] = []

    for row in rows:
        if tuple(row) != view.column_names:
            raise Project4ReaderError(
                f"{view.qualified_name}: a row does not have the contract columns."
            )
        for name, value in expected.items():
            if row[name] != value:
                raise Project4ReaderError(
                    f"{view.qualified_name}: a row has an unexpected {name}. Nothing was built."
                )

        source_record_id = row["source_record_id"]
        records.append(
            ExtractedSourceRecord(
                source_id=view.source_id,
                source_project=row["source_project"],
                source_system=row["source_system"],
                source_entity=row["source_entity"],
                source_record_id=source_record_id,
                domain_tag=row["domain_tag"],
                schema_version=row["schema_version"],
                payload=dict(row),
                text=f"ML-Pipeline-Anomaly-Detection {view.view_name} row {source_record_id}",
                event_timestamp=row["event_timestamp"],
                pipeline_run_id=pipeline_run_id,
            )
        )

    return tuple(records)
