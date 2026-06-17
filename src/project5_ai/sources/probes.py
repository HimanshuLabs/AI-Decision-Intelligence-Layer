"""Source availability probe result models and local probes.

This module defines source availability result objects and small local probes.
It does not connect to PostgreSQL, Kafka, HTTP APIs, metrics endpoints, or
external services.
"""

import socket
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any


class ProbeStatus(StrEnum):
    """Supported source availability states."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    UNVERIFIED = "unverified"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class ProbeResult:
    """Result from checking one local Project 1-4 source."""

    source_id: str
    status: ProbeStatus
    message: str
    checked_value: str | None = None
    details: dict[str, Any] | None = None

    @property
    def is_available(self) -> bool:
        """Return whether the source was proven available."""
        return self.status is ProbeStatus.AVAILABLE

    @property
    def is_usable_for_ingestion(self) -> bool:
        """Return whether ingestion may safely use this source."""
        return self.is_available



@dataclass(frozen=True, slots=True)
class ProbeReport:
    """Aggregated availability report for local Project 1-4 sources."""

    results: tuple[ProbeResult, ...]

    @property
    def total_count(self) -> int:
        """Return the number of probe results in the report."""
        return len(self.results)

    @property
    def available_count(self) -> int:
        """Return the number of proven available sources."""
        return self.count_by_status(ProbeStatus.AVAILABLE)

    @property
    def unavailable_count(self) -> int:
        """Return the number of unavailable sources."""
        return self.count_by_status(ProbeStatus.UNAVAILABLE)

    @property
    def unverified_count(self) -> int:
        """Return the number of unverified sources."""
        return self.count_by_status(ProbeStatus.UNVERIFIED)

    @property
    def error_count(self) -> int:
        """Return the number of errored source probes."""
        return self.count_by_status(ProbeStatus.ERROR)

    @property
    def can_ingest(self) -> bool:
        """Return whether every reported source is usable for ingestion."""
        return self.total_count > 0 and all(
            result.is_usable_for_ingestion for result in self.results
        )

    @property
    def has_failures(self) -> bool:
        """Return whether at least one source is not usable for ingestion."""
        return not self.can_ingest

    def count_by_status(self, status: ProbeStatus) -> int:
        """Return the number of results matching a status."""
        return sum(result.status is status for result in self.results)

    def source_ids_by_status(self, status: ProbeStatus) -> tuple[str, ...]:
        """Return source IDs matching a status."""
        return tuple(
            result.source_id for result in self.results if result.status is status
        )

    def unusable_source_ids(self) -> tuple[str, ...]:
        """Return source IDs that must not be used for ingestion."""
        return tuple(
            result.source_id
            for result in self.results
            if not result.is_usable_for_ingestion
        )


def available_result(
    source_id: str,
    message: str,
    checked_value: str | None = None,
    details: dict[str, Any] | None = None,
) -> ProbeResult:
    """Build a successful source probe result."""
    return ProbeResult(
        source_id=source_id,
        status=ProbeStatus.AVAILABLE,
        message=message,
        checked_value=checked_value,
        details=details,
    )


def unavailable_result(
    source_id: str,
    message: str,
    checked_value: str | None = None,
    details: dict[str, Any] | None = None,
) -> ProbeResult:
    """Build an unavailable source probe result."""
    return ProbeResult(
        source_id=source_id,
        status=ProbeStatus.UNAVAILABLE,
        message=message,
        checked_value=checked_value,
        details=details,
    )


def unverified_result(
    source_id: str,
    message: str,
    checked_value: str | None = None,
    details: dict[str, Any] | None = None,
) -> ProbeResult:
    """Build an unverified source probe result."""
    return ProbeResult(
        source_id=source_id,
        status=ProbeStatus.UNVERIFIED,
        message=message,
        checked_value=checked_value,
        details=details,
    )


def error_result(
    source_id: str,
    message: str,
    checked_value: str | None = None,
    details: dict[str, Any] | None = None,
) -> ProbeResult:
    """Build a failed source probe result."""
    return ProbeResult(
        source_id=source_id,
        status=ProbeStatus.ERROR,
        message=message,
        checked_value=checked_value,
        details=details,
    )


def probe_local_path(
    source_id: str,
    path: str | Path,
    *,
    expect_file: bool = False,
    expect_directory: bool = False,
) -> ProbeResult:
    """Check whether a local path exists and optionally validate its type.

    The probe is intentionally conservative. A path is usable only when it exists
    and matches the requested type constraint.
    """
    checked_path = Path(path).expanduser()
    checked_value = str(checked_path)

    if expect_file and expect_directory:
        return error_result(
            source_id=source_id,
            message="Invalid probe configuration: path cannot be both file and directory.",
            checked_value=checked_value,
            details={
                "expect_file": expect_file,
                "expect_directory": expect_directory,
            },
        )

    if not checked_path.exists():
        return unavailable_result(
            source_id=source_id,
            message="Local path does not exist.",
            checked_value=checked_value,
            details={
                "exists": False,
                "expect_file": expect_file,
                "expect_directory": expect_directory,
            },
        )

    if expect_file and not checked_path.is_file():
        return unavailable_result(
            source_id=source_id,
            message="Local path exists but is not a file.",
            checked_value=checked_value,
            details={
                "exists": True,
                "is_file": checked_path.is_file(),
                "is_directory": checked_path.is_dir(),
            },
        )

    if expect_directory and not checked_path.is_dir():
        return unavailable_result(
            source_id=source_id,
            message="Local path exists but is not a directory.",
            checked_value=checked_value,
            details={
                "exists": True,
                "is_file": checked_path.is_file(),
                "is_directory": checked_path.is_dir(),
            },
        )

    return available_result(
        source_id=source_id,
        message="Local path is available.",
        checked_value=checked_value,
        details={
            "exists": True,
            "is_file": checked_path.is_file(),
            "is_directory": checked_path.is_dir(),
        },
    )

def probe_tcp_port(
    source_id: str,
    host: str,
    port: int,
    *,
    timeout_seconds: float = 0.25,
) -> ProbeResult:
    """Check whether a TCP host and port is reachable.

    This probe only validates socket reachability. It does not authenticate,
    execute SQL, inspect Kafka metadata, call HTTP endpoints, or prove schema
    compatibility.
    """
    normalized_host = host.strip()
    checked_value = f"{normalized_host}:{port}"

    if not normalized_host:
        return error_result(
            source_id=source_id,
            message="Invalid probe configuration: host cannot be empty.",
            checked_value=checked_value,
            details={"host": host, "port": port},
        )

    if port < 1 or port > 65535:
        return error_result(
            source_id=source_id,
            message="Invalid probe configuration: port must be between 1 and 65535.",
            checked_value=checked_value,
            details={"host": normalized_host, "port": port},
        )

    if timeout_seconds <= 0:
        return error_result(
            source_id=source_id,
            message="Invalid probe configuration: timeout must be positive.",
            checked_value=checked_value,
            details={
                "host": normalized_host,
                "port": port,
                "timeout_seconds": timeout_seconds,
            },
        )

    try:
        with socket.create_connection(
            (normalized_host, port),
            timeout=timeout_seconds,
        ):
            return available_result(
                source_id=source_id,
                message="TCP port is reachable.",
                checked_value=checked_value,
                details={
                    "host": normalized_host,
                    "port": port,
                    "timeout_seconds": timeout_seconds,
                },
            )
    except OSError as exc:
        return unavailable_result(
            source_id=source_id,
            message="TCP port is not reachable.",
            checked_value=checked_value,
            details={
                "host": normalized_host,
                "port": port,
                "timeout_seconds": timeout_seconds,
                "error_type": type(exc).__name__,
            },
        )

def build_probe_report(results: list[ProbeResult] | tuple[ProbeResult, ...]) -> ProbeReport:
    """Build an immutable probe report from individual source probe results."""
    return ProbeReport(results=tuple(results))

