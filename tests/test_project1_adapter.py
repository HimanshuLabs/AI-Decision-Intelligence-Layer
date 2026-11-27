"""Tests for Real-time-personalization-pipeline source adapter bundle."""

from __future__ import annotations

import socket
from pathlib import Path

from project5_ai.sources.base import ExtractionStatus
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project1_adapter import (
    DEFAULT_PROJECT1_EVENTS_SAMPLE_PATH,
    build_project1_source_adapters,
    default_project1_postgres_config,
)


def test_default_project1_postgres_config_uses_reserved_project1_port() -> None:
    config = default_project1_postgres_config()

    assert config.host == "127.0.0.1"
    assert config.port == 5433
    assert config.database == "personalization_db"
    assert config.username is None
    assert config.checked_value == "127.0.0.1:5433/personalization_db"


def test_build_project1_source_adapters_wires_expected_sources() -> None:
    adapters = build_project1_source_adapters()

    assert adapters.events_sample.source_id == "project1.files.events_sample"
    assert adapters.events_sample.path == Path(".") / DEFAULT_PROJECT1_EVENTS_SAMPLE_PATH
    assert adapters.events_sample.source_project == "project1"
    assert adapters.events_sample.source_system == "local_file"
    assert adapters.events_sample.source_entity == "events_sample"
    assert adapters.events_sample.domain_tag == "streaming_events"

    assert adapters.user_features_postgres.source_id == "project1.postgres.user_features"
    assert adapters.user_features_postgres.connection.port == 5433
    assert adapters.user_features_postgres.connection.database == "personalization_db"


def test_project1_extract_all_extracts_sample_and_skips_closed_postgres_port() -> None:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()

    postgres_connection = PostgresConnectionConfig(
        host=host,
        port=port,
        database="personalization_db",
        username=None,
        timeout_seconds=0.2,
    )

    adapters = build_project1_source_adapters(
        postgres_connection=postgres_connection,
    )

    results = adapters.extract_all()

    assert len(results) == 2

    events_result = results[0]
    postgres_result = results[1]

    assert events_result.source_id == "project1.files.events_sample"
    assert events_result.status is ExtractionStatus.SUCCESS
    assert events_result.record_count == 2
    assert events_result.records[0].source_project == "project1"
    assert events_result.records[0].source_entity == "events_sample"

    assert postgres_result.source_id == "project1.postgres.user_features"
    assert postgres_result.status is ExtractionStatus.SKIPPED
    assert postgres_result.record_count == 0
    assert postgres_result.message == (
        "PostgreSQL source is not available for extraction: "
        "TCP port is not reachable."
    )
