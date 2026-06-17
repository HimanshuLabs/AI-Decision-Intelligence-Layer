"""Tests for Project 4 source adapter bundle."""

from __future__ import annotations

import socket

from project5_ai.sources.base import ExtractionStatus
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project4_adapter import (
    build_project4_source_adapters,
    default_project4_postgres_config,
)


def test_default_project4_postgres_config_uses_expected_port() -> None:
    config = default_project4_postgres_config()

    assert config.host == "127.0.0.1"
    assert config.port == 5435
    assert config.database == "project4_ml"
    assert config.username == "manshu"
    assert config.checked_value == "127.0.0.1:5435/project4_ml"


def test_build_project4_source_adapters_wires_expected_source() -> None:
    adapters = build_project4_source_adapters()

    assert adapters.ml_postgres.source_id == "project4.postgres.project4_ml"
    assert adapters.ml_postgres.connection.port == 5435
    assert adapters.ml_postgres.connection.database == "project4_ml"


def test_project4_extract_all_skips_closed_postgres_port() -> None:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()

    postgres_connection = PostgresConnectionConfig(
        host=host,
        port=port,
        database="project4_ml",
        username="manshu",
        timeout_seconds=0.2,
    )

    adapters = build_project4_source_adapters(
        postgres_connection=postgres_connection,
    )

    results = adapters.extract_all()

    assert len(results) == 1

    ml_result = results[0]

    assert ml_result.source_id == "project4.postgres.project4_ml"
    assert ml_result.status is ExtractionStatus.SKIPPED
    assert ml_result.is_successful is False
    assert ml_result.is_usable_for_indexing is False
    assert ml_result.record_count == 0
    assert ml_result.message == (
        "PostgreSQL source is not available for extraction: "
        "TCP port is not reachable."
    )
