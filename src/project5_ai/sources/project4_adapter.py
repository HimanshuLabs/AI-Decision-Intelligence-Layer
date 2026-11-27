"""ML-Pipeline-Anomaly-Detection source adapter bundle.

The anomaly platform covers ML and anomaly detection context:
- model versions
- prediction outputs
- anomaly flags
- drift and rollback metadata

This shell composes the generic PostgreSQL adapter only. It does not run SQL,
call the ML-Pipeline-Anomaly-Detection FastAPI service, inspect model artifacts, or claim table
availability yet.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Final

from project5_ai.sources.base import ExtractionResult
from project5_ai.sources.postgres_adapter import (
    PostgresConnectionConfig,
    PostgresSourceAdapter,
)

PROJECT4_READER_ROLE: Final[str] = "project5_reader"
PROJECT4_USER_ENV_VAR: Final[str] = "PROJECT5_P4_PG_USER"


def resolve_project4_reader_role() -> str:
    """Return the only PostgreSQL role AI-Decision-Intelligence-Layer may use for the anomaly
    platform.

    The environment variable may be unset, empty, or exactly the reader role.
    Any other value is rejected. The supplied value is never echoed.
    """
    supplied = os.environ.get(PROJECT4_USER_ENV_VAR)

    if supplied is None or not supplied.strip():
        return PROJECT4_READER_ROLE

    if supplied == PROJECT4_READER_ROLE:
        return PROJECT4_READER_ROLE

    raise ValueError(
        f"{PROJECT4_USER_ENV_VAR} must be unset, empty, or exactly "
        f"{PROJECT4_READER_ROLE!r}. AI-Decision-Intelligence-Layer reads "
        "ML-Pipeline-Anomaly-Detection only through "
        "that read-only role."
    )


def default_project4_postgres_config() -> PostgresConnectionConfig:
    """Return the local ML-Pipeline-Anomaly-Detection PostgreSQL connection target.

    The identity is the anomaly platform's least-privilege read-only role. Its password is
    never handled by AI-Decision-Intelligence-Layer code; libpq reads it from the pgpass file named
    by PGPASSFILE, kept outside this repository.
    """
    return PostgresConnectionConfig(
        host="127.0.0.1",
        port=5435,
        database="project4_ml",
        username=resolve_project4_reader_role(),
        timeout_seconds=0.25,
    )


@dataclass(frozen=True, slots=True)
class Project4SourceAdapters:
    """Container for ML-Pipeline-Anomaly-Detection extraction adapters."""

    ml_postgres: PostgresSourceAdapter

    def extract_all(self) -> tuple[ExtractionResult, ...]:
        """Run all ML-Pipeline-Anomaly-Detection extraction adapters with graceful degradation."""
        return (self.ml_postgres.extract(),)


def build_project4_source_adapters(
    *,
    postgres_connection: PostgresConnectionConfig | None = None,
) -> Project4SourceAdapters:
    """Build ML-Pipeline-Anomaly-Detection source adapters for local extraction."""
    ml_postgres = PostgresSourceAdapter(
        source_id="project4.postgres.project4_ml",
        connection=postgres_connection or default_project4_postgres_config(),
    )

    return Project4SourceAdapters(
        ml_postgres=ml_postgres,
    )
