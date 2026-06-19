"""Deterministic local alert rule evaluation.

This module converts observed local signals into AlertEvent records. It does
not scrape Prometheus, write to PostgreSQL, or send notifications.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from math import isfinite
from typing import Any

from project5_ai.alerts.models import (
    AlertEvent,
    AlertSeverity,
    AlertType,
    current_utc_timestamp,
)


class AlertComparison(StrEnum):
    """Supported numeric threshold comparisons."""

    GREATER_THAN = "greater_than"
    GREATER_THAN_OR_EQUAL = "greater_than_or_equal"
    LESS_THAN = "less_than"
    LESS_THAN_OR_EQUAL = "less_than_or_equal"
    EQUAL = "equal"

    def matches(self, observed_value: float, threshold: float) -> bool:
        """Return whether the observed value crosses the threshold."""
        if self is AlertComparison.GREATER_THAN:
            return observed_value > threshold
        if self is AlertComparison.GREATER_THAN_OR_EQUAL:
            return observed_value >= threshold
        if self is AlertComparison.LESS_THAN:
            return observed_value < threshold
        if self is AlertComparison.LESS_THAN_OR_EQUAL:
            return observed_value <= threshold
        return observed_value == threshold


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _require_finite_number(value: float | int, field_name: str) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{field_name} must be numeric, not boolean.")

    numeric_value = float(value)
    if not isfinite(numeric_value):
        raise ValueError(f"{field_name} must be finite.")
    return numeric_value


def _require_timezone_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError(f"{field_name} must be timezone-aware.")
    return value


def _alert_id_for(rule_id: str, evaluated_at: datetime) -> str:
    timestamp = evaluated_at.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    normalized_rule_id = "".join(
        character if character.isalnum() or character in {"_", "-"} else "_"
        for character in rule_id
    )
    return f"alert_{normalized_rule_id}_{timestamp}"


@dataclass(frozen=True, slots=True)
class AlertRule:
    """A deterministic local threshold rule for one observed signal."""

    rule_id: str
    alert_type: AlertType
    severity: AlertSeverity
    component: str
    metric_name: str
    threshold: float
    comparison: AlertComparison
    message: str
    source: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_id", _require_non_empty(self.rule_id, "rule_id"))
        object.__setattr__(self, "alert_type", AlertType(self.alert_type))
        object.__setattr__(self, "severity", AlertSeverity(self.severity))
        object.__setattr__(self, "component", _require_non_empty(self.component, "component"))
        object.__setattr__(
            self,
            "metric_name",
            _require_non_empty(self.metric_name, "metric_name"),
        )
        object.__setattr__(self, "threshold", _require_finite_number(self.threshold, "threshold"))
        object.__setattr__(self, "comparison", AlertComparison(self.comparison))
        object.__setattr__(self, "message", _require_non_empty(self.message, "message"))
        object.__setattr__(self, "details", dict(self.details))

        if self.source is not None:
            object.__setattr__(self, "source", _require_non_empty(self.source, "source"))

    def evaluate(
        self,
        observed_value: float | int,
        *,
        evaluated_at: datetime | None = None,
        extra_details: Mapping[str, Any] | None = None,
    ) -> AlertRuleEvaluation:
        """Evaluate this rule against one observed value."""
        normalized_observed_value = _require_finite_number(observed_value, "observed_value")
        active_evaluated_at = evaluated_at or current_utc_timestamp()
        _require_timezone_aware(active_evaluated_at, "evaluated_at")

        triggered = self.comparison.matches(normalized_observed_value, self.threshold)
        event = None

        if triggered:
            details = {
                **dict(self.details),
                **dict(extra_details or {}),
                "metric_name": self.metric_name,
                "observed_value": normalized_observed_value,
                "threshold": self.threshold,
                "comparison": self.comparison.value,
            }
            event = AlertEvent(
                alert_id=_alert_id_for(self.rule_id, active_evaluated_at),
                alert_type=self.alert_type,
                severity=self.severity,
                component=self.component,
                message=self.message,
                created_at=active_evaluated_at,
                source=self.source,
                details=details,
            )

        return AlertRuleEvaluation(
            rule_id=self.rule_id,
            metric_name=self.metric_name,
            observed_value=normalized_observed_value,
            threshold=self.threshold,
            comparison=self.comparison,
            triggered=triggered,
            evaluated_at=active_evaluated_at,
            event=event,
        )


@dataclass(frozen=True, slots=True)
class AlertRuleEvaluation:
    """Result of evaluating one local alert rule."""

    rule_id: str
    metric_name: str
    observed_value: float
    threshold: float
    comparison: AlertComparison
    triggered: bool
    evaluated_at: datetime
    event: AlertEvent | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_id", _require_non_empty(self.rule_id, "rule_id"))
        object.__setattr__(
            self,
            "metric_name",
            _require_non_empty(self.metric_name, "metric_name"),
        )
        object.__setattr__(
            self,
            "observed_value",
            _require_finite_number(self.observed_value, "observed_value"),
        )
        object.__setattr__(self, "threshold", _require_finite_number(self.threshold, "threshold"))
        object.__setattr__(self, "comparison", AlertComparison(self.comparison))
        object.__setattr__(
            self,
            "evaluated_at",
            _require_timezone_aware(self.evaluated_at, "evaluated_at"),
        )

        if self.triggered and self.event is None:
            raise ValueError("triggered evaluations must include an alert event.")

        if not self.triggered and self.event is not None:
            raise ValueError("non-triggered evaluations must not include an alert event.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable evaluation payload."""
        return {
            "rule_id": self.rule_id,
            "metric_name": self.metric_name,
            "observed_value": self.observed_value,
            "threshold": self.threshold,
            "comparison": self.comparison.value,
            "triggered": self.triggered,
            "evaluated_at": self.evaluated_at.isoformat(),
            "event": self.event.to_dict() if self.event else None,
        }


def evaluate_alert_rules(
    rules: Iterable[AlertRule],
    observations: Mapping[str, float | int],
    *,
    evaluated_at: datetime | None = None,
) -> tuple[AlertRuleEvaluation, ...]:
    """Evaluate rules that have matching observed metric values."""
    active_evaluated_at = evaluated_at or current_utc_timestamp()
    _require_timezone_aware(active_evaluated_at, "evaluated_at")

    evaluations: list[AlertRuleEvaluation] = []
    for rule in rules:
        if not isinstance(rule, AlertRule):
            raise TypeError("rules must contain AlertRule records.")

        if rule.metric_name not in observations:
            continue

        evaluations.append(
            rule.evaluate(
                observations[rule.metric_name],
                evaluated_at=active_evaluated_at,
            )
        )

    return tuple(evaluations)


def triggered_alert_events(
    evaluations: Iterable[AlertRuleEvaluation],
) -> tuple[AlertEvent, ...]:
    """Return only alert events from triggered evaluations."""
    events: list[AlertEvent] = []
    for evaluation in evaluations:
        if not isinstance(evaluation, AlertRuleEvaluation):
            raise TypeError("evaluations must contain AlertRuleEvaluation records.")

        if evaluation.event is not None:
            events.append(evaluation.event)

    return tuple(events)
