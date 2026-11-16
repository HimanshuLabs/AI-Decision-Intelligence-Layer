"""Tests for PostgreSQL source extraction adapter shell."""

from __future__ import annotations

import socket
import threading

import pytest

from project5_ai.sources.base import ExtractionStatus
from project5_ai.sources.postgres_adapter import (
    PostgresConnectionConfig,
    PostgresSourceAdapter,
)
from project5_ai.sources.probes import ProbeStatus


def build_config(**overrides) -> PostgresConnectionConfig:
    values = {
        "host": "127.0.0.1",
        "port": 5436,
        "database": "project5_ai",
        "username": "probe_test_role",
        "timeout_seconds": 0.25,
    }
    values.update(overrides)
    return PostgresConnectionConfig(**values)


def test_postgres_connection_config_exposes_non_secret_checked_value() -> None:
    config = build_config(
        host="127.0.0.1",
        port=5433,
        database="personalization_db",
        username="project1_user",
    )

    assert config.checked_value == "127.0.0.1:5433/personalization_db"
    assert "project1_user" not in config.checked_value


def test_postgres_connection_config_allows_no_identity_for_tcp_only_probe() -> None:
    config = PostgresConnectionConfig(
        host="127.0.0.1",
        port=5433,
        database="personalization_db",
        username=None,
    )

    assert config.username is None
    assert config.checked_value == "127.0.0.1:5433/personalization_db"

    with pytest.raises(TypeError):
        PostgresConnectionConfig(  # type: ignore[call-arg]
            host="127.0.0.1",
            port=5433,
            database="personalization_db",
        )


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("host", "   "),
        ("database", "   "),
        ("username", "   "),
    ),
)
def test_postgres_connection_config_rejects_empty_strings(
    field_name: str,
    value: str,
) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_config(**{field_name: value})


@pytest.mark.parametrize("port", (0, 65536))
def test_postgres_connection_config_rejects_invalid_port(port: int) -> None:
    with pytest.raises(ValueError, match="port must be between 1 and 65535"):
        build_config(port=port)


def test_postgres_connection_config_rejects_invalid_timeout() -> None:
    with pytest.raises(ValueError, match="timeout_seconds must be positive"):
        build_config(timeout_seconds=0)


def test_postgres_adapter_rejects_empty_source_id() -> None:
    with pytest.raises(ValueError, match="source_id must not be empty"):
        PostgresSourceAdapter(
            source_id="   ",
            connection=build_config(),
        )


def test_postgres_adapter_probe_reports_closed_port_as_unavailable() -> None:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()

    adapter = PostgresSourceAdapter(
        source_id="project5.postgres.closed_test",
        connection=build_config(host=host, port=port),
    )

    result = adapter.probe()

    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.is_usable_for_ingestion is False
    assert result.checked_value == f"{host}:{port}/project5_ai"
    assert result.message == "TCP port is not reachable."
    assert result.details is not None
    assert result.details["database"] == "project5_ai"
    assert "username" not in result.details
    assert "probe_test_role" not in str(result.details)


def test_postgres_adapter_probe_uses_database_checked_value_for_open_port() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    host, port = server.getsockname()

    def accept_once() -> None:
        connection, _address = server.accept()
        connection.close()
        server.close()

    thread = threading.Thread(target=accept_once, daemon=True)
    thread.start()

    adapter = PostgresSourceAdapter(
        source_id="project5.postgres.open_probe_test",
        connection=build_config(host=host, port=port, database="project5_ai"),
    )

    result = adapter.probe()
    thread.join(timeout=1.0)

    assert result.status is ProbeStatus.AVAILABLE
    assert result.checked_value == f"{host}:{port}/project5_ai"
    assert result.details is not None
    assert result.details["database"] == "project5_ai"
    assert "username" not in result.details
    assert "probe_test_role" not in str(result.details)


def test_postgres_adapter_extract_skips_when_port_is_closed() -> None:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()

    adapter = PostgresSourceAdapter(
        source_id="project5.postgres.closed_test",
        connection=build_config(host=host, port=port),
    )

    result = adapter.extract()

    assert result.status is ExtractionStatus.SKIPPED
    assert result.is_successful is False
    assert result.is_usable_for_indexing is False
    assert result.record_count == 0
    assert result.message == (
        "PostgreSQL source is not available for extraction: "
        "TCP port is not reachable."
    )


def test_postgres_adapter_extract_skips_until_sql_extraction_is_implemented() -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(1)
    host, port = server.getsockname()

    def accept_once() -> None:
        connection, _address = server.accept()
        connection.close()
        server.close()

    thread = threading.Thread(target=accept_once, daemon=True)
    thread.start()

    adapter = PostgresSourceAdapter(
        source_id="project5.postgres.open_test",
        connection=build_config(host=host, port=port),
    )

    result = adapter.extract()
    thread.join(timeout=1.0)

    assert result.status is ExtractionStatus.SKIPPED
    assert result.is_successful is False
    assert result.is_usable_for_indexing is False
    assert result.record_count == 0
    assert result.message == "PostgreSQL SQL extraction is not implemented yet."
