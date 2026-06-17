"""Project 2/3 source adapter bundle.

Project 2/3 covers the batch analytics and warehouse context:
- Project 2 batch lakehouse / marketing analytics signals
- Project 3 warehouse, marts, SCD2, dbt, PostgreSQL, and reporting layer

This shell composes existing generic adapters. It does not run SQL, inspect dbt
artifacts, parse lakehouse files, or claim table availability yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from project5_ai.sources.base import ExtractionResult
from project5_ai.sources.postgres_adapter import (
    PostgresConnectionConfig,
    PostgresSourceAdapter,
)


def default_project2_project3_postgres_config() -> PostgresConnectionConfig:
    """Return the local Project 2/3 PostgreSQL connection target."""
    return PostgresConnectionConfig(
        host="127.0.0.1",
        port=5434,
        database="marketing_analytics",
        username="manshu",
        timeout_seconds=0.25,
    )


@dataclass(frozen=True, slots=True)
class Project2Project3SourceAdapters:
    """Container for Project 2/3 extraction adapters."""

    warehouse_postgres: PostgresSourceAdapter

    def extract_all(self) -> tuple[ExtractionResult, ...]:
        """Run all Project 2/3 extraction adapters with graceful degradation."""
        return (self.warehouse_postgres.extract(),)


def build_project2_project3_source_adapters(
    *,
    postgres_connection: PostgresConnectionConfig | None = None,
) -> Project2Project3SourceAdapters:
    """Build Project 2/3 source adapters for local extraction."""
    warehouse_postgres = PostgresSourceAdapter(
        source_id="project2_project3.postgres.marketing_analytics",
        connection=postgres_connection or default_project2_project3_postgres_config(),
    )

    return Project2Project3SourceAdapters(
        warehouse_postgres=warehouse_postgres,
    )
