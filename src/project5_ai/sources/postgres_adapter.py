"""PostgreSQL source extraction adapter shell.

This module intentionally performs only lightweight TCP availability checks.
It does not authenticate, open a database driver connection, run SQL, inspect
schemas, or extract rows yet.
"""

from __future__ import annotations

from dataclasses import dataclass

from project5_ai.sources.base import ExtractionResult, skipped_extraction
from project5_ai.sources.probes import ProbeResult, probe_tcp_port


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


@dataclass(frozen=True, slots=True)
class PostgresConnectionConfig:
    """Local PostgreSQL connection target for source availability checks.

    ``username`` must always be passed. It is ``None`` when the source project
    has not assigned AI-Decision-Intelligence-Layer a read-only role yet. A TCP availability probe
    does not need an identity; any future reader must refuse to connect while
    it is ``None``.
    """

    host: str
    port: int
    database: str
    username: str | None
    timeout_seconds: float = 0.25

    def __post_init__(self) -> None:
        object.__setattr__(self, "host", _require_non_empty(self.host, "host"))
        object.__setattr__(
            self,
            "database",
            _require_non_empty(self.database, "database"),
        )
        if self.username is not None:
            object.__setattr__(
                self,
                "username",
                _require_non_empty(self.username, "username"),
            )

        if self.port < 1 or self.port > 65535:
            raise ValueError("port must be between 1 and 65535.")

        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive.")

    @property
    def checked_value(self) -> str:
        """Return a non-secret connection label for logs and probe output."""
        return f"{self.host}:{self.port}/{self.database}"


@dataclass(frozen=True, slots=True)
class PostgresSourceAdapter:
    """PostgreSQL source adapter shell with availability-first extraction."""

    source_id: str
    connection: PostgresConnectionConfig

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_id",
            _require_non_empty(self.source_id, "source_id"),
        )

    def probe(self) -> ProbeResult:
        """Check whether the PostgreSQL TCP port is reachable."""
        result = probe_tcp_port(
            source_id=self.source_id,
            host=self.connection.host,
            port=self.connection.port,
            timeout_seconds=self.connection.timeout_seconds,
        )

        details = dict(result.details or {})
        details["database"] = self.connection.database

        return ProbeResult(
            source_id=result.source_id,
            status=result.status,
            message=result.message,
            checked_value=self.connection.checked_value,
            details=details,
        )

    def extract(self) -> ExtractionResult:
        """Skip cleanly when unavailable or until SQL extraction is implemented."""
        probe_result = self.probe()

        if not probe_result.is_usable_for_ingestion:
            return skipped_extraction(
                source_id=self.source_id,
                message=(
                    "PostgreSQL source is not available for extraction: "
                    f"{probe_result.message}"
                ),
            )

        return skipped_extraction(
            source_id=self.source_id,
            message="PostgreSQL SQL extraction is not implemented yet.",
        )
