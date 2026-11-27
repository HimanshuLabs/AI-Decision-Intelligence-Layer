"""Tests for ML-Pipeline-Anomaly-Detection source adapter bundle."""

from __future__ import annotations

import dataclasses
import re
import socket
from pathlib import Path

import pytest

from project5_ai.sources.base import ExtractionStatus
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project4_adapter import (
    PROJECT4_READER_ROLE,
    PROJECT4_USER_ENV_VAR,
    build_project4_source_adapters,
    default_project4_postgres_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
PROJECT4_CONTRACT_PATH = REPO_ROOT / "contracts" / "project4_sources.yaml"
PROJECT4_USER_ENV = PROJECT4_USER_ENV_VAR


def _closed_local_port() -> tuple[str, int]:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()
    return host, port


def test_default_project4_postgres_config_uses_expected_port(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROJECT4_USER_ENV, raising=False)

    config = default_project4_postgres_config()

    assert config.host == "127.0.0.1"
    assert config.port == 5435
    assert config.database == "project4_ml"
    assert config.username == "project5_reader"
    assert config.checked_value == "127.0.0.1:5435/project4_ml"


def test_project4_reader_role_constants_match_contract() -> None:
    assert PROJECT4_READER_ROLE == "project5_reader"
    assert PROJECT4_USER_ENV_VAR == "PROJECT5_P4_PG_USER"


@pytest.mark.parametrize("empty_value", ("", "   ", "\t"))
def test_default_project4_postgres_config_treats_empty_user_env_as_unset(
    monkeypatch: pytest.MonkeyPatch,
    empty_value: str,
) -> None:
    monkeypatch.setenv(PROJECT4_USER_ENV, empty_value)

    config = default_project4_postgres_config()

    assert config.username == "project5_reader"


def test_default_project4_postgres_config_accepts_exact_reader_role(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROJECT4_USER_ENV, "project5_reader")

    config = default_project4_postgres_config()

    assert config.username == "project5_reader"
    assert config.host == "127.0.0.1"
    assert config.port == 5435
    assert config.database == "project4_ml"


@pytest.mark.parametrize(
    "rejected_value",
    ("manshu", "postgres", "project4", "p4_override_reader"),
)
def test_default_project4_postgres_config_rejects_other_roles_without_echo(
    monkeypatch: pytest.MonkeyPatch,
    rejected_value: str,
) -> None:
    monkeypatch.setenv(PROJECT4_USER_ENV, rejected_value)

    with pytest.raises(ValueError) as error:
        default_project4_postgres_config()

    message = str(error.value)
    assert "PROJECT5_P4_PG_USER" in message
    assert "project5_reader" in message
    assert rejected_value not in message


@pytest.mark.parametrize(
    "near_miss",
    (" project5_reader ", "PROJECT5_READER", "project5_reader;", "project5_readers"),
)
def test_default_project4_postgres_config_rejects_near_miss_role_names(
    monkeypatch: pytest.MonkeyPatch,
    near_miss: str,
) -> None:
    monkeypatch.setenv(PROJECT4_USER_ENV, near_miss)

    with pytest.raises(ValueError, match="PROJECT5_P4_PG_USER"):
        default_project4_postgres_config()


def test_build_project4_source_adapters_rejects_other_role_from_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROJECT4_USER_ENV, "postgres")

    with pytest.raises(ValueError, match="PROJECT5_P4_PG_USER"):
        build_project4_source_adapters()


def test_project4_probe_output_does_not_expose_username(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROJECT4_USER_ENV, raising=False)
    host, port = _closed_local_port()

    # Keep the default identity but point at a closed local port so the test
    # never touches the real ML-Pipeline-Anomaly-Detection PostgreSQL on 5435.
    connection = dataclasses.replace(
        default_project4_postgres_config(),
        host=host,
        port=port,
        timeout_seconds=0.2,
    )
    adapters = build_project4_source_adapters(postgres_connection=connection)

    result = adapters.ml_postgres.probe()

    assert connection.username == "project5_reader"
    assert "project5_reader" not in connection.checked_value
    assert result.checked_value == f"{host}:{port}/project4_ml"
    assert "project5_reader" not in result.checked_value
    assert result.details is not None
    assert "username" not in result.details
    assert "project5_reader" not in str(result.details)
    assert "project5_reader" not in result.message


def test_project4_contract_postgres_hosts_are_loopback_ip() -> None:
    text = PROJECT4_CONTRACT_PATH.read_text(encoding="utf-8")

    expected_hosts = re.findall(r"^\s*expected_host:\s*(\S+)\s*$", text, flags=re.MULTILINE)
    postgres_hosts = re.findall(r"^\s*postgres_host:\s*(\S+)\s*$", text, flags=re.MULTILINE)

    assert len(expected_hosts) == 3
    assert expected_hosts == ["127.0.0.1", "127.0.0.1", "127.0.0.1"]
    assert postgres_hosts == ["127.0.0.1"]


def test_project4_contract_url_hints_do_not_use_localhost() -> None:
    lines = PROJECT4_CONTRACT_PATH.read_text(encoding="utf-8").splitlines()

    start = next(
        index for index, line in enumerate(lines) if line.strip() == "expected_url_hints:"
    )
    url_hints: list[str] = []
    for line in lines[start + 1 :]:
        stripped = line.strip()
        if not stripped.startswith("- "):
            break
        url_hints.append(stripped)

    assert len(url_hints) == 2
    assert all("localhost" not in hint for hint in url_hints)
    assert all("http://127.0.0.1:" in hint for hint in url_hints)


def test_project4_contract_does_not_reference_container_internal_api_port() -> None:
    text = PROJECT4_CONTRACT_PATH.read_text(encoding="utf-8")

    assert "local_api_port" not in text
    assert ":8004" not in text
    assert "docker_compose_api_port: 8014" in text


def test_build_project4_source_adapters_wires_expected_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(PROJECT4_USER_ENV, raising=False)

    adapters = build_project4_source_adapters()

    assert adapters.ml_postgres.source_id == "project4.postgres.project4_ml"
    assert adapters.ml_postgres.connection.port == 5435
    assert adapters.ml_postgres.connection.database == "project4_ml"


def test_project4_extract_all_skips_closed_postgres_port() -> None:
    host, port = _closed_local_port()

    postgres_connection = PostgresConnectionConfig(
        host=host,
        port=port,
        database="project4_ml",
        username="project5_reader",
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
