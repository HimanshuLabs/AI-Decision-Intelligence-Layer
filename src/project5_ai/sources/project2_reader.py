"""Read-only reader for the Batch-Lakehouse-Marketing-Analytics marts.

The reader returns rows and summaries from the marts listed in
project2_marts.py and from nothing else. Every statement it can issue is built
in this repository, here or in project2_summaries.py, from the identifiers of
that specification. Callers cannot pass SQL or identifiers.

Safety properties:

- It connects only as the lakehouse's read-only consumer role and refuses any
  other identity.
- It refuses to connect while PGPASSWORD is present in the environment. The
  password is never handled here: libpq reads it from the pgpass file named by
  PGPASSFILE.
- The session is read-only, with statement and connect timeouts, and uses one
  repeatable-read snapshot. The reader checks both with the server before it
  reads. Every row and every summary of one read therefore describe the same
  state of the lakehouse, so a total always agrees with the rows beside it.
- Before any row is read, the column signature of every mart is computed from
  the database catalog and compared with the recorded signature. A drifted
  mart stops the whole read, so nothing is half-ingested.
- A row read names its columns. The personal columns of the customer mart
  (CUSTOMER_COLUMNS_NEVER_READ) are in no statement, and a customer's
  membership tier is in no row read: it is used only in totals.
- The campaign, product and daily revenue marts are read in full. More than
  max_rows_per_mart rows there is refused, never cut: a campaign list with a
  missing campaign would mislead.
- The customer mart is read as a bounded slice: the customers whose id is one
  of the whole numbers CUSTOMER_FIRST_ID to CUSTOMER_LAST_ID. That is the id
  range of the users the Real-time-personalization-pipeline read covers, so a
  customer has a record from both repositories. The slice is a fixed choice
  in this module. It is reported with truncated = True when the mart holds
  more customers than were read.
- The marketing funnel mart is used only through summary statements.
- Driver errors are replaced by messages that carry no connection parameters.
- The database driver is optional and is imported only when a connection is
  opened.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Final

from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project2_marts import (
    CUSTOMER_360_MART,
    CUSTOMER_COLUMNS_NEVER_READ,
    CUSTOMER_COLUMNS_ONLY_IN_TOTALS,
    LAKEHOUSE_MARTS,
    LAKEHOUSE_ROW_MARTS,
    MartColumn,
    MartSpec,
    compute_mart_signature,
)
from project5_ai.sources.project2_project3_adapter import PROJECT2_READER_ROLE
from project5_ai.sources.project2_summaries import (
    AS_OF_STATEMENT,
    SUMMARY_STATEMENTS,
    SummaryStatement,
    qualified_mart_name,
)
from project5_ai.sources.project4_reader import (
    BYTE_ORDER,
    CATALOG_STATEMENT,
    FORBIDDEN_ENVIRONMENT_VARIABLE,
    PGPASS_FILE_VARIABLE,
    READ_ONLY_SETTING,
    REQUIRED_ISOLATION,
    SESSION_ISOLATION_STATEMENT,
    SESSION_READ_ONLY_STATEMENT,
    SESSION_ROLE_STATEMENT,
    quote_identifier,
)

# The optional dependency group of pyproject.toml that holds the database driver.
DRIVER_EXTRA: Final[str] = "project4"
APPLICATION_NAME: Final[str] = "project5_mart_reader"
CUSTOMER_FIRST_ID: Final[int] = 5
CUSTOMER_LAST_ID: Final[int] = 1054
CUSTOMER_SLICE_LIMIT: Final[int] = CUSTOMER_LAST_ID - CUSTOMER_FIRST_ID + 1
LAKEHOUSE_NAME: Final[str] = "Batch-Lakehouse-Marketing-Analytics"


class LakehouseReaderError(RuntimeError):
    """A lakehouse read was refused or failed. The message is safe to log."""


class LakehouseDriverMissingError(LakehouseReaderError):
    """The optional database driver is not installed."""


class LakehouseContractDriftError(LakehouseReaderError):
    """A mart in the database no longer matches the recorded contract."""


@dataclass(frozen=True, slots=True)
class LakehouseReadSettings:
    """Limits for one read. All values are fixed numbers, never SQL text."""

    connect_timeout_seconds: int = 5
    # The slowest statement on the live marts, the marketing funnel summary,
    # took about 100 seconds on 1 Dec 2026.
    statement_timeout_ms: int = 300_000
    fetch_batch_size: int = 1_000
    max_rows_per_mart: int = 5_000

    def __post_init__(self) -> None:
        for name in (
            "connect_timeout_seconds",
            "statement_timeout_ms",
            "fetch_batch_size",
            "max_rows_per_mart",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")


@dataclass(frozen=True, slots=True)
class MartRead:
    """The rows read from one mart, with the counts needed to judge coverage.

    total_row_count is every row of the mart. slice_limit is the most rows a
    sliced mart gives, or None for a mart read in full. truncated is True
    when the mart holds more rows than were read.
    """

    relation_name: str
    rows: tuple[dict[str, Any], ...]
    total_row_count: int
    slice_limit: int | None = None
    truncated: bool = False

    @property
    def selected_row_count(self) -> int:
        return len(self.rows)


@dataclass(frozen=True, slots=True)
class LakehouseRead:
    """Everything one read took, all from one snapshot.

    as_of is the last day the lakehouse holds revenue for. marts maps a
    relation name to its rows. summaries maps a statement name to its result
    rows, each a mapping of the statement's columns.
    """

    as_of: date
    marts: Mapping[str, MartRead]
    summaries: Mapping[str, tuple[dict[str, Any], ...]]


ConnectionFactory = Callable[[PostgresConnectionConfig, LakehouseReadSettings], Any]


def build_count_statement(mart: MartSpec) -> str:
    """Return the statement that counts every row of a mart."""
    return f"SELECT count(*) FROM {qualified_mart_name(mart)}"


def customer_slice_ids() -> tuple[str, ...]:
    """Return the customer ids of the slice, as the text the mart stores."""
    return tuple(str(number) for number in range(CUSTOMER_FIRST_ID, CUSTOMER_LAST_ID + 1))


def build_select_statement(mart: MartSpec) -> str:
    """Return the statement that reads the rows of a mart, with an explicit column list.

    A mart read in full takes one parameter, its row limit. The customer mart
    takes none: its statement lists the ids of the slice, which are whole
    numbers written by this module. Rows are returned by the key column
    compared byte by byte, so the order does not depend on the locale of the
    database.
    """
    if not mart.read_columns or mart.key_column is None:
        raise LakehouseReaderError(f"{mart.qualified_name} is used only through summaries.")
    columns = ", ".join(quote_identifier(name) for name in mart.read_columns)
    key = quote_identifier(mart.key_column)
    key_type = next(c.data_type for c in mart.columns if c.name == mart.key_column)
    order = f"{key} {BYTE_ORDER}" if key_type == "text" else key
    source = qualified_mart_name(mart)

    if mart is CUSTOMER_360_MART:
        ids = ", ".join(f"'{customer_id}'" for customer_id in customer_slice_ids())
        return f"SELECT {columns} FROM {source} WHERE {key} IN ({ids}) ORDER BY {order}"

    return f"SELECT {columns} FROM {source} ORDER BY {order} LIMIT %s"


def build_session_options(settings: LakehouseReadSettings) -> str:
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
        raise LakehouseReaderError(
            f"{FORBIDDEN_ENVIRONMENT_VARIABLE} is present in the environment. Refusing to "
            f"connect: the {LAKEHOUSE_NAME} password must come from the pgpass file named by "
            f"{PGPASS_FILE_VARIABLE}. Unset {FORBIDDEN_ENVIRONMENT_VARIABLE} and run again."
        )


def connect_with_psycopg(
    config: PostgresConnectionConfig,
    settings: LakehouseReadSettings,
) -> Any:
    """Open a read-only connection with the optional psycopg driver.

    No password is passed. libpq takes it from the file named by PGPASSFILE.
    """
    require_password_variable_is_absent()

    try:
        import psycopg
    except ImportError:
        raise LakehouseDriverMissingError(
            f"The {LAKEHOUSE_NAME} reader needs the optional database driver. "
            f'Install it with: pip install ".[{DRIVER_EXTRA}]"'
        ) from None

    connection = psycopg.connect(
        host=config.host,
        port=config.port,
        dbname=config.database,
        user=config.username,
        connect_timeout=settings.connect_timeout_seconds,
        application_name=APPLICATION_NAME,
        options=build_session_options(settings),
        autocommit=False,
    )
    connection.read_only = True
    connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    return connection


def _require_reader_identity(config: PostgresConnectionConfig) -> None:
    if config.username is None:
        raise LakehouseReaderError(
            "No reader role is configured for this connection. Refusing to connect."
        )
    if config.username != PROJECT2_READER_ROLE:
        raise LakehouseReaderError(
            f"{LAKEHOUSE_NAME} is read only through its read-only consumer role. "
            "Refusing to connect."
        )


def _require_no_personal_column(
    statement: str,
    columns: frozenset[str] = CUSTOMER_COLUMNS_NEVER_READ,
) -> None:
    """Refuse a statement that names a customer column it must not read."""
    for name in columns:
        if quote_identifier(name) in statement:
            raise LakehouseReaderError(
                "A statement names a customer column that is never read. Nothing was read."
            )


@dataclass(frozen=True, slots=True, repr=False)
class LakehouseMartReader:
    """Reads the lakehouse marts. It has no method that writes."""

    config: PostgresConnectionConfig
    settings: LakehouseReadSettings = field(default_factory=LakehouseReadSettings)
    connection_factory: ConnectionFactory = connect_with_psycopg

    def __repr__(self) -> str:
        return f"LakehouseMartReader(target={self.config.checked_value!r})"

    def read_all(self) -> LakehouseRead:
        """Read every row mart and every summary in one read-only snapshot, or nothing."""
        _require_reader_identity(self.config)
        require_password_variable_is_absent()
        row_statements = [build_select_statement(mart) for mart in LAKEHOUSE_ROW_MARTS]
        for statement in row_statements + [item.sql for item in SUMMARY_STATEMENTS]:
            _require_no_personal_column(statement)
        for statement in row_statements:
            _require_no_personal_column(statement, CUSTOMER_COLUMNS_ONLY_IN_TOTALS)

        with self._guard("connect"):
            connection = self.connection_factory(self.config, self.settings)

        try:
            self._verify_session(connection)
            for mart in LAKEHOUSE_MARTS:
                self._verify_signature(connection, mart)
            as_of = self._fetch_value(connection, "as-of date", AS_OF_STATEMENT)
            if type(as_of) is not date:
                raise LakehouseReaderError(
                    f"{LAKEHOUSE_NAME} holds no day of revenue. Nothing was read."
                )
            marts = {
                mart.relation_name: self._read_rows(connection, mart)
                for mart in LAKEHOUSE_ROW_MARTS
            }
            summaries = {
                statement.name: self._read_summary(connection, statement)
                for statement in SUMMARY_STATEMENTS
            }
            return LakehouseRead(as_of=as_of, marts=marts, summaries=summaries)
        finally:
            self._close(connection)

    @contextmanager
    def _guard(self, step: str) -> Iterator[None]:
        """Replace any driver error with a message that names no connection detail."""
        try:
            yield
        except LakehouseReaderError:
            raise
        except Exception as error:
            state = getattr(error, "sqlstate", None)
            suffix = f", SQLSTATE {state}" if isinstance(state, str) and state else ""
            raise LakehouseReaderError(
                f"{LAKEHOUSE_NAME} read failed during {step} "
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
            raise LakehouseReaderError(
                f"{LAKEHOUSE_NAME} read failed during {step}: unexpected result."
            )
        return rows[0][0]

    def _verify_session(self, connection: Any) -> None:
        role = self._fetch_value(connection, "session check", SESSION_ROLE_STATEMENT)
        if role != PROJECT2_READER_ROLE:
            raise LakehouseReaderError(
                f"The session is not running as the {LAKEHOUSE_NAME} consumer role. "
                "Refusing to read."
            )

        read_only = self._fetch_value(connection, "session check", SESSION_READ_ONLY_STATEMENT)
        if read_only != READ_ONLY_SETTING:
            raise LakehouseReaderError("The session is not read-only. Refusing to read.")

        isolation = self._fetch_value(connection, "session check", SESSION_ISOLATION_STATEMENT)
        if isolation != REQUIRED_ISOLATION:
            raise LakehouseReaderError(
                "The session does not use a repeatable-read snapshot. Refusing to read."
            )

    def _verify_signature(self, connection: Any, mart: MartSpec) -> None:
        rows = self._fetch_all(
            connection,
            "contract check",
            CATALOG_STATEMENT,
            (mart.schema, mart.relation_name),
        )
        if not rows:
            raise LakehouseContractDriftError(
                f"{mart.qualified_name} is not visible to the reader role. Nothing was read."
            )

        found_columns = tuple(MartColumn(str(name), str(kind)) for name, kind in rows)
        found_signature = compute_mart_signature(found_columns)
        if found_columns != mart.columns or found_signature != mart.signature:
            raise LakehouseContractDriftError(
                f"{mart.qualified_name} has column signature {found_signature} "
                f"({len(found_columns)} columns), but the contract records "
                f"{mart.signature} ({mart.column_count} columns). Nothing was read. "
                f"Review the change in {LAKEHOUSE_NAME} and update the contract first."
            )

    def _read_rows(self, connection: Any, mart: MartSpec) -> MartRead:
        total = int(self._fetch_value(connection, "row count", build_count_statement(mart)))
        statement = build_select_statement(mart)
        names = mart.read_columns

        if mart is CUSTOMER_360_MART:
            slice_limit: int | None = CUSTOMER_SLICE_LIMIT
            rows = self._fetch_all(connection, "row read", statement)
            if len(rows) > CUSTOMER_SLICE_LIMIT:
                raise LakehouseReaderError(
                    f"{mart.qualified_name}: the slice holds more rows than its ids. "
                    "Nothing was read."
                )
        else:
            slice_limit = None
            limit = self.settings.max_rows_per_mart
            rows = self._fetch_all(connection, "row read", statement, (limit + 1,))
            if len(rows) > limit:
                raise LakehouseReaderError(
                    f"{mart.qualified_name}: the mart holds more than {limit} rows. "
                    "Nothing was read. This mart is read in full or not at all."
                )
            # The count and the rows come from one snapshot, so they must agree.
            if len(rows) != total:
                raise LakehouseReaderError(
                    f"{mart.qualified_name}: the rows read do not match the row count. "
                    "Nothing was read."
                )

        for row in rows:
            if len(row) != len(names):
                raise LakehouseReaderError(
                    f"{mart.qualified_name}: a row does not have {len(names)} columns."
                )

        return MartRead(
            relation_name=mart.relation_name,
            rows=tuple(dict(zip(names, row, strict=True)) for row in rows),
            total_row_count=total,
            slice_limit=slice_limit,
            truncated=slice_limit is not None and total > len(rows),
        )

    def _read_summary(
        self,
        connection: Any,
        statement: SummaryStatement,
    ) -> tuple[dict[str, Any], ...]:
        rows = self._fetch_all(connection, f"summary {statement.name}", statement.sql)
        for row in rows:
            if len(row) != len(statement.columns):
                raise LakehouseReaderError(
                    f"{LAKEHOUSE_NAME} summary {statement.name}: a row does not have "
                    f"{len(statement.columns)} columns."
                )
        return tuple(dict(zip(statement.columns, row, strict=True)) for row in rows)

    def _close(self, connection: Any) -> None:
        for action in ("rollback", "close"):
            try:
                getattr(connection, action)()
            except Exception:  # noqa: BLE001 - closing must never raise or leak details
                continue


def read_message(mart: MartSpec, read: MartRead) -> str:
    """Return the sentence that says what one mart read took and what it left."""
    if read.slice_limit is not None:
        return (
            f"Read {read.selected_row_count} of {read.total_row_count} rows from "
            f"{mart.qualified_name}: the customers with an id from {CUSTOMER_FIRST_ID} to "
            f"{CUSTOMER_LAST_ID}, without their personal columns; slice limit "
            f"{read.slice_limit}, truncated {str(read.truncated).lower()}."
        )
    return (
        f"Read {read.selected_row_count} of {read.total_row_count} rows "
        f"from {mart.qualified_name}."
    )


def summary_statement_names(statements: Sequence[SummaryStatement] = SUMMARY_STATEMENTS) -> str:
    """Return the names of the summary statements, for a message."""
    return ", ".join(statement.name for statement in statements)
