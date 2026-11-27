"""Tests for Batch-Lakehouse-Marketing-Analytics source adapter bundle."""

from __future__ import annotations

import socket

import pytest

from project5_ai.sources.base import ExtractionStatus
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project2_project3_adapter import (
    PROJECT2_READER_ROLE,
    build_project2_project3_source_adapters,
    default_project2_project3_postgres_config,
)


def test_default_project2_project3_postgres_config_uses_expected_port() -> None:
    config = default_project2_project3_postgres_config()

    assert config.host == "127.0.0.1"
    assert config.port == 5434
    assert config.database == "marketing_analytics"
    assert config.username == "p2_reader"
    assert config.checked_value == "127.0.0.1:5434/marketing_analytics"


def test_project2_reader_role_constant_matches_project2_contract() -> None:
    assert PROJECT2_READER_ROLE == "p2_reader"


@pytest.mark.parametrize(
    "variable_name",
    ("PROJECT5_P2_PG_USER", "PGUSER", "POSTGRES_USER"),
)
def test_default_project2_project3_postgres_config_has_no_env_override(
    monkeypatch: pytest.MonkeyPatch,
    variable_name: str,
) -> None:
    monkeypatch.setenv(variable_name, "project2")

    assert default_project2_project3_postgres_config().username == "p2_reader"


def test_build_project2_project3_source_adapters_wires_expected_source() -> None:
    adapters = build_project2_project3_source_adapters()

    assert (
        adapters.warehouse_postgres.source_id
        == "project2_project3.postgres.marketing_analytics"
    )
    assert adapters.warehouse_postgres.connection.port == 5434
    assert adapters.warehouse_postgres.connection.database == "marketing_analytics"


def test_project2_project3_extract_all_skips_closed_postgres_port() -> None:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()

    postgres_connection = PostgresConnectionConfig(
        host=host,
        port=port,
        database="marketing_analytics",
        username="p2_reader",
        timeout_seconds=0.2,
    )

    adapters = build_project2_project3_source_adapters(
        postgres_connection=postgres_connection,
    )

    results = adapters.extract_all()

    assert len(results) == 1

    warehouse_result = results[0]

    assert warehouse_result.source_id == "project2_project3.postgres.marketing_analytics"
    assert warehouse_result.status is ExtractionStatus.SKIPPED
    assert warehouse_result.is_successful is False
    assert warehouse_result.is_usable_for_indexing is False
    assert warehouse_result.record_count == 0
    assert warehouse_result.message == (
        "PostgreSQL source is not available for extraction: "
        "TCP port is not reachable."
    )
