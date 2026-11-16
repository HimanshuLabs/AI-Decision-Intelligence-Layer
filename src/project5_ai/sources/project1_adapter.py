"""Project 1 source adapter bundle.

Project 1 covers real-time personalization context:
- local/sample streaming events
- PostgreSQL user feature table availability

This shell composes existing generic adapters. It does not run SQL, consume
Kafka, call FastAPI, or inspect Spark outputs yet.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from project5_ai.sources.base import ExtractionResult
from project5_ai.sources.file_adapter import JsonlFileSourceAdapter
from project5_ai.sources.postgres_adapter import (
    PostgresConnectionConfig,
    PostgresSourceAdapter,
)

DEFAULT_PROJECT1_EVENTS_SAMPLE_PATH = Path("data/sample/project1_events_sample.jsonl")


def default_project1_postgres_config() -> PostgresConnectionConfig:
    """Return the local Project 1 PostgreSQL connection target.

    Project 1 does not define a read-only role for consumers yet, so Project 5
    holds no identity for it. Only a TCP availability probe is performed.
    Project 5 never uses Project 1's owner role.
    """
    return PostgresConnectionConfig(
        host="127.0.0.1",
        port=5433,
        database="personalization_db",
        username=None,
        timeout_seconds=0.25,
    )


@dataclass(frozen=True, slots=True)
class Project1SourceAdapters:
    """Container for Project 1 extraction adapters."""

    events_sample: JsonlFileSourceAdapter
    user_features_postgres: PostgresSourceAdapter

    def extract_all(self) -> tuple[ExtractionResult, ...]:
        """Run all Project 1 extraction adapters with graceful degradation."""
        return (
            self.events_sample.extract(),
            self.user_features_postgres.extract(),
        )


def build_project1_source_adapters(
    *,
    repo_root: Path | str = Path("."),
    postgres_connection: PostgresConnectionConfig | None = None,
) -> Project1SourceAdapters:
    """Build Project 1 source adapters for local extraction."""
    root = Path(repo_root).expanduser()

    events_sample = JsonlFileSourceAdapter(
        source_id="project1.files.events_sample",
        path=root / DEFAULT_PROJECT1_EVENTS_SAMPLE_PATH,
        source_project="project1",
        source_system="local_file",
        source_entity="events_sample",
        domain_tag="streaming_events",
        schema_version="source_schema_v001",
        pipeline_run_id="local_project1_adapter",
    )

    user_features_postgres = PostgresSourceAdapter(
        source_id="project1.postgres.user_features",
        connection=postgres_connection or default_project1_postgres_config(),
    )

    return Project1SourceAdapters(
        events_sample=events_sample,
        user_features_postgres=user_features_postgres,
    )
