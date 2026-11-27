"""Typed local alert event models.

These models describe alert records only. They do not send Slack/email messages,
write to PostgreSQL, or evaluate Prometheus rules.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class AlertType(StrEnum):
    """Supported local alert event types."""

    STALE_INDEX = "stale_index"
    EMPTY_RETRIEVAL_SPIKE = "empty_retrieval_spike"
    LOW_SCORE_RETRIEVAL_SPIKE = "low_score_retrieval_spike"
    LLM_PROVIDER_FAILURE = "llm_provider_failure"
    EMBEDDING_FAILURE = "embedding_failure"
    CHUNK_VALIDATION_FAILURE = "chunk_validation_failure"
    EVAL_REGRESSION = "eval_regression"


class AlertSeverity(StrEnum):
    """Alert severity values aligned with the SQL metadata schema."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class AlertStatus(StrEnum):
    """Alert lifecycle values aligned with the SQL metadata schema."""

    OPEN = "open"
    ACKNOWLEDGED = "acknowledged"
    RESOLVED = "resolved"


def current_utc_timestamp() -> datetime:
    """Return a timezone-aware UTC timestamp."""
    return datetime.now(UTC)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _require_timezone_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


@dataclass(frozen=True, slots=True)
class AlertEvent:
    """A local alert event emitted by AI-Decision-Intelligence-Layer observability checks."""

    alert_id: str
    alert_type: AlertType
    severity: AlertSeverity
    component: str
    message: str
    status: AlertStatus = AlertStatus.OPEN
    created_at: datetime = field(default_factory=current_utc_timestamp)
    resolved_at: datetime | None = None
    source: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "alert_id", _require_non_empty(self.alert_id, "alert_id"))
        object.__setattr__(self, "alert_type", AlertType(self.alert_type))
        object.__setattr__(self, "severity", AlertSeverity(self.severity))
        object.__setattr__(self, "component", _require_non_empty(self.component, "component"))
        object.__setattr__(self, "message", _require_non_empty(self.message, "message"))
        object.__setattr__(self, "status", AlertStatus(self.status))
        object.__setattr__(
            self,
            "created_at",
            _require_timezone_aware(self.created_at, "created_at"),
        )
        object.__setattr__(self, "details", dict(self.details))

        if self.source is not None:
            object.__setattr__(self, "source", _require_non_empty(self.source, "source"))

        if self.resolved_at is not None:
            object.__setattr__(
                self,
                "resolved_at",
                _require_timezone_aware(self.resolved_at, "resolved_at"),
            )

        if self.status is AlertStatus.RESOLVED and self.resolved_at is None:
            raise ValueError("resolved alerts must include resolved_at.")

        if self.status is not AlertStatus.RESOLVED and self.resolved_at is not None:
            raise ValueError("resolved_at is only allowed for resolved alerts.")

    @property
    def is_open(self) -> bool:
        """Return whether this alert still requires operator attention."""
        return self.status in {AlertStatus.OPEN, AlertStatus.ACKNOWLEDGED}

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable alert event payload."""
        return {
            "alert_id": self.alert_id,
            "alert_type": self.alert_type.value,
            "severity": self.severity.value,
            "component": self.component,
            "message": self.message,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "resolved_at": self.resolved_at.isoformat() if self.resolved_at else None,
            "source": self.source,
            "details": dict(self.details),
        }
