"""Project 4 source adapter bundle.

Project 4 covers ML and anomaly detection context:
- model versions
- prediction outputs
- anomaly flags
- drift and rollback metadata

This shell composes the generic PostgreSQL adapter only. It does not run SQL,
call the Project 4 FastAPI service, inspect model artifacts, or claim table
availability yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from project5_ai.sources.base import ExtractionResult
from project5_ai.sources.postgres_adapter import (
    PostgresConnectionConfig,
    PostgresSourceAdapter,
)


def default_project4_postgres_config() -> PostgresConnectionConfig:
    """Return the local Project 4 PostgreSQL connection target."""
    return PostgresConnectionConfig(
        host="127.0.0.1",
        port=5435,
        database="project4_ml",
        username="manshu",
        timeout_seconds=0.25,
    )


@dataclass(frozen=True, slots=True)
class Project4SourceAdapters:
    """Container for Project 4 extraction adapters."""

    ml_postgres: PostgresSourceAdapter

    def extract_all(self) -> tuple[ExtractionResult, ...]:
        """Run all Project 4 extraction adapters with graceful degradation."""
        return (self.ml_postgres.extract(),)


def build_project4_source_adapters(
    *,
    postgres_connection: PostgresConnectionConfig | None = None,
) -> Project4SourceAdapters:
    """Build Project 4 source adapters for local extraction."""
    ml_postgres = PostgresSourceAdapter(
        source_id="project4.postgres.project4_ml",
        connection=postgres_connection or default_project4_postgres_config(),
    )

    return Project4SourceAdapters(
        ml_postgres=ml_postgres,
    )
