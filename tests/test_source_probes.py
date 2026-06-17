"""Tests for source availability probe result models."""

import socket
import threading

import pytest

from project5_ai.sources.probes import (
    ProbeResult,
    ProbeStatus,
    available_result,
    build_probe_report,
    error_result,
    probe_local_path,
    probe_tcp_port,
    unavailable_result,
    unverified_result,
)


def test_probe_status_values_are_explicit() -> None:
    assert ProbeStatus.AVAILABLE == "available"
    assert ProbeStatus.UNAVAILABLE == "unavailable"
    assert ProbeStatus.UNVERIFIED == "unverified"
    assert ProbeStatus.ERROR == "error"


def test_available_result_is_usable_for_ingestion() -> None:
    result = available_result(
        source_id="project1.postgres.user_features",
        message="PostgreSQL table exists.",
        checked_value="localhost:5433/personalization_db.user_features",
        details={"row_count": 8653},
    )

    assert result.status is ProbeStatus.AVAILABLE
    assert result.is_available is True
    assert result.is_usable_for_ingestion is True
    assert result.source_id == "project1.postgres.user_features"
    assert result.message == "PostgreSQL table exists."
    assert result.checked_value == "localhost:5433/personalization_db.user_features"
    assert result.details == {"row_count": 8653}


@pytest.mark.parametrize(
    ("result", "expected_status"),
    (
        (
            unavailable_result(
                source_id="project1.kafka.user_events",
                message="Kafka port is closed.",
                checked_value="localhost:9092",
            ),
            ProbeStatus.UNAVAILABLE,
        ),
        (
            unverified_result(
                source_id="project2.files.lakehouse_outputs",
                message="Source has not been checked yet.",
            ),
            ProbeStatus.UNVERIFIED,
        ),
        (
            error_result(
                source_id="project4.api.metrics",
                message="Probe raised an exception.",
                checked_value="http://localhost:8004/metrics",
                details={"error_type": "TimeoutError"},
            ),
            ProbeStatus.ERROR,
        ),
    ),
)
def test_non_available_results_are_not_usable_for_ingestion(
    result: ProbeResult,
    expected_status: ProbeStatus,
) -> None:
    assert result.status is expected_status
    assert result.is_available is False
    assert result.is_usable_for_ingestion is False


def test_probe_result_is_immutable() -> None:
    result = unverified_result(
        source_id="project3.postgres.warehouse",
        message="Not checked yet.",
    )

    with pytest.raises(AttributeError):
        result.status = ProbeStatus.AVAILABLE  # type: ignore[misc]


def test_probe_local_path_returns_available_for_existing_file(tmp_path) -> None:
    source_file = tmp_path / "events.jsonl"
    source_file.write_text('{"event_id": "evt_001"}\n', encoding="utf-8")

    result = probe_local_path(
        source_id="project1.files.events_sample",
        path=source_file,
        expect_file=True,
    )

    assert result.status is ProbeStatus.AVAILABLE
    assert result.is_usable_for_ingestion is True
    assert result.checked_value == str(source_file)
    assert result.details == {
        "exists": True,
        "is_file": True,
        "is_directory": False,
    }


def test_probe_local_path_returns_available_for_existing_directory(tmp_path) -> None:
    result = probe_local_path(
        source_id="project2.files.lakehouse_sample",
        path=tmp_path,
        expect_directory=True,
    )

    assert result.status is ProbeStatus.AVAILABLE
    assert result.is_usable_for_ingestion is True
    assert result.checked_value == str(tmp_path)
    assert result.details == {
        "exists": True,
        "is_file": False,
        "is_directory": True,
    }


def test_probe_local_path_returns_unavailable_for_missing_path(tmp_path) -> None:
    missing_path = tmp_path / "missing.parquet"

    result = probe_local_path(
        source_id="project2.files.missing_lakehouse_output",
        path=missing_path,
        expect_file=True,
    )

    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.is_usable_for_ingestion is False
    assert result.message == "Local path does not exist."
    assert result.checked_value == str(missing_path)
    assert result.details == {
        "exists": False,
        "expect_file": True,
        "expect_directory": False,
    }


def test_probe_local_path_rejects_directory_when_file_expected(tmp_path) -> None:
    result = probe_local_path(
        source_id="project4.files.model_registry",
        path=tmp_path,
        expect_file=True,
    )

    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.is_usable_for_ingestion is False
    assert result.message == "Local path exists but is not a file."
    assert result.details == {
        "exists": True,
        "is_file": False,
        "is_directory": True,
    }


def test_probe_local_path_rejects_file_when_directory_expected(tmp_path) -> None:
    source_file = tmp_path / "model.json"
    source_file.write_text('{"model_version": "v002"}\n', encoding="utf-8")

    result = probe_local_path(
        source_id="project4.files.model_artifact",
        path=source_file,
        expect_directory=True,
    )

    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.is_usable_for_ingestion is False
    assert result.message == "Local path exists but is not a directory."
    assert result.details == {
        "exists": True,
        "is_file": True,
        "is_directory": False,
    }


def test_probe_local_path_rejects_conflicting_type_expectations(tmp_path) -> None:
    result = probe_local_path(
        source_id="project5.invalid.local_probe",
        path=tmp_path,
        expect_file=True,
        expect_directory=True,
    )

    assert result.status is ProbeStatus.ERROR
    assert result.is_usable_for_ingestion is False
    assert result.message == "Invalid probe configuration: path cannot be both file and directory."
    assert result.details == {
        "expect_file": True,
        "expect_directory": True,
    }

def test_probe_tcp_port_returns_available_for_open_local_port() -> None:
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

    result = probe_tcp_port(
        source_id="project5.local.test_open_port",
        host=host,
        port=port,
        timeout_seconds=1.0,
    )

    thread.join(timeout=1.0)

    assert result.status is ProbeStatus.AVAILABLE
    assert result.is_usable_for_ingestion is True
    assert result.message == "TCP port is reachable."
    assert result.checked_value == f"{host}:{port}"
    assert result.details == {
        "host": host,
        "port": port,
        "timeout_seconds": 1.0,
    }


def test_probe_tcp_port_returns_unavailable_for_closed_local_port() -> None:
    temporary_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    temporary_socket.bind(("127.0.0.1", 0))
    host, port = temporary_socket.getsockname()
    temporary_socket.close()

    result = probe_tcp_port(
        source_id="project5.local.test_closed_port",
        host=host,
        port=port,
        timeout_seconds=0.2,
    )

    assert result.status is ProbeStatus.UNAVAILABLE
    assert result.is_usable_for_ingestion is False
    assert result.message == "TCP port is not reachable."
    assert result.checked_value == f"{host}:{port}"
    assert result.details is not None
    assert result.details["host"] == host
    assert result.details["port"] == port
    assert result.details["timeout_seconds"] == 0.2
    assert "error_type" in result.details


@pytest.mark.parametrize(
    ("host", "port", "timeout_seconds", "expected_message"),
    (
        (
            "",
            5436,
            0.25,
            "Invalid probe configuration: host cannot be empty.",
        ),
        (
            "127.0.0.1",
            0,
            0.25,
            "Invalid probe configuration: port must be between 1 and 65535.",
        ),
        (
            "127.0.0.1",
            65536,
            0.25,
            "Invalid probe configuration: port must be between 1 and 65535.",
        ),
        (
            "127.0.0.1",
            5436,
            0,
            "Invalid probe configuration: timeout must be positive.",
        ),
    ),
)
def test_probe_tcp_port_rejects_invalid_configuration(
    host: str,
    port: int,
    timeout_seconds: float,
    expected_message: str,
) -> None:
    result = probe_tcp_port(
        source_id="project5.invalid.tcp_probe",
        host=host,
        port=port,
        timeout_seconds=timeout_seconds,
    )

    assert result.status is ProbeStatus.ERROR
    assert result.is_usable_for_ingestion is False
    assert result.message == expected_message

def test_build_probe_report_summarizes_available_sources() -> None:
    report = build_probe_report(
        [
            available_result(
                source_id="project1.postgres.user_features",
                message="PostgreSQL table exists.",
            ),
            available_result(
                source_id="project4.api.health",
                message="API health endpoint is reachable.",
            ),
        ]
    )

    assert report.total_count == 2
    assert report.available_count == 2
    assert report.unavailable_count == 0
    assert report.unverified_count == 0
    assert report.error_count == 0
    assert report.can_ingest is True
    assert report.has_failures is False
    assert report.source_ids_by_status(ProbeStatus.AVAILABLE) == (
        "project1.postgres.user_features",
        "project4.api.health",
    )
    assert report.unusable_source_ids() == ()


def test_build_probe_report_blocks_ingestion_when_any_source_is_unavailable() -> None:
    report = build_probe_report(
        [
            available_result(
                source_id="project1.postgres.user_features",
                message="PostgreSQL table exists.",
            ),
            unavailable_result(
                source_id="project2.postgres.warehouse",
                message="PostgreSQL port is not reachable.",
            ),
        ]
    )

    assert report.total_count == 2
    assert report.available_count == 1
    assert report.unavailable_count == 1
    assert report.can_ingest is False
    assert report.has_failures is True
    assert report.source_ids_by_status(ProbeStatus.UNAVAILABLE) == (
        "project2.postgres.warehouse",
    )
    assert report.unusable_source_ids() == ("project2.postgres.warehouse",)


def test_build_probe_report_counts_unverified_and_error_results() -> None:
    report = build_probe_report(
        (
            unverified_result(
                source_id="project3.files.marts",
                message="Source has not been checked yet.",
            ),
            error_result(
                source_id="project4.postgres.predictions",
                message="Probe raised an exception.",
            ),
        )
    )

    assert report.total_count == 2
    assert report.available_count == 0
    assert report.unavailable_count == 0
    assert report.unverified_count == 1
    assert report.error_count == 1
    assert report.can_ingest is False
    assert report.has_failures is True
    assert report.source_ids_by_status(ProbeStatus.UNVERIFIED) == (
        "project3.files.marts",
    )
    assert report.source_ids_by_status(ProbeStatus.ERROR) == (
        "project4.postgres.predictions",
    )
    assert report.unusable_source_ids() == (
        "project3.files.marts",
        "project4.postgres.predictions",
    )


def test_empty_probe_report_is_not_usable_for_ingestion() -> None:
    report = build_probe_report([])

    assert report.total_count == 0
    assert report.can_ingest is False
    assert report.has_failures is True
    assert report.unusable_source_ids() == ()

