"""Read-only reader for the three Project 4 integration views.

The reader returns rows from the views listed in project4_views.py and from
nothing else. Every statement it can issue is built in this module from the
identifiers of that specification. Callers cannot pass SQL or identifiers.

Safety properties:

- It connects only as the Project 4 reader role and refuses any other identity.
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
- Driver errors are replaced by messages that carry no connection parameters.
"""

from __future__ import annotations

import os
import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Final

from project5_ai.sources.base import ExtractedSourceRecord
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project4_adapter import PROJECT4_READER_ROLE
from project5_ai.sources.project4_views import (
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
    """A Project 4 read was refused or failed. The message is safe to log."""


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

    def __post_init__(self) -> None:
        for name in (
            "connect_timeout_seconds",
            "statement_timeout_ms",
            "fetch_batch_size",
            "max_rows_per_view",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class Project4ViewRead:
    """The rows read from one view, with the counts needed to judge coverage."""

    view_name: str
    rows: tuple[dict[str, Any], ...]
    total_row_count: int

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


def build_select_statement(view: Project4ViewSpec) -> str:
    """Return the statement that reads a view with an explicit column list.

    Predictions are restricted to anomalous rows. That rule is fixed here and is
    complete under its predicate: it is not a moving window, so a row never
    leaves the selection only because newer rows arrived.
    """
    columns = ", ".join(quote_identifier(column.name) for column in view.columns)
    statement = f"SELECT {columns} FROM {qualified_view_name(view)}"

    if view is PREDICTION_OUTPUTS_VIEW:
        statement += f" WHERE {quote_identifier(ANOMALY_FLAG_COLUMN)} IS TRUE"

    order = ", ".join(
        quote_identifier(name) for name in ("event_timestamp", "source_record_id")
    )
    return f"{statement} ORDER BY {order} LIMIT %s"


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
            "connect: the Project 4 password must come from the pgpass file named by "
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
            "The Project 4 reader needs the optional database driver. "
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
            "Only the three Project 4 integration views in the contract can be read."
        )


def _require_reader_identity(config: PostgresConnectionConfig) -> None:
    if config.username is None:
        raise Project4ReaderError(
            "No reader role is configured for this connection. Refusing to connect."
        )
    if config.username != PROJECT4_READER_ROLE:
        raise Project4ReaderError(
            "Project 4 is read only through its read-only reader role. Refusing to connect."
        )


@dataclass(frozen=True, slots=True, repr=False)
class Project4ViewReader:
    """Reads the Project 4 integration views. It has no method that writes."""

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
                f"Project 4 read failed during {step} for {self.config.checked_value} "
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
            raise Project4ReaderError(f"Project 4 read failed during {step}: unexpected result.")
        return rows[0][0]

    def _verify_session(self, connection: Any) -> None:
        role = self._fetch_value(connection, "session check", SESSION_ROLE_STATEMENT)
        if role != PROJECT4_READER_ROLE:
            raise Project4ReaderError(
                "The session is not running as the Project 4 reader role. Refusing to read."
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
                "Review the change in Project 4 and update the contract first."
            )

    def _read_rows(self, connection: Any, view: Project4ViewSpec) -> Project4ViewRead:
        total = self._fetch_value(connection, "row count", build_count_statement(view))
        limit = self.settings.max_rows_per_view
        rows = self._fetch_all(
            connection,
            "row read",
            build_select_statement(view),
            (limit + 1,),
        )

        if len(rows) > limit:
            raise Project4ReaderError(
                f"{view.qualified_name}: the selection holds more than {limit} rows. "
                "Nothing was read. Raise max_rows_per_view to read it in full."
            )

        names = view.column_names
        for row in rows:
            if len(row) != len(names):
                raise Project4ReaderError(
                    f"{view.qualified_name}: a row does not have {len(names)} columns."
                )

        return Project4ViewRead(
            view_name=view.view_name,
            rows=tuple(dict(zip(names, row, strict=True)) for row in rows),
            total_row_count=int(total),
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
                text=f"Project 4 {view.view_name} row {source_record_id}",
                event_timestamp=row["event_timestamp"],
                pipeline_run_id=pipeline_run_id,
            )
        )

    return tuple(records)
