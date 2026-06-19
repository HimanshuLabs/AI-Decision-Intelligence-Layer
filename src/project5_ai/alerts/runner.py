"""Local alert evaluation runner.

This module evaluates alert rules against caller-provided observations and writes
triggered alert events through a supplied local writer.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from project5_ai.alerts.models import AlertEvent
from project5_ai.alerts.rules import (
    AlertRule,
    AlertRuleEvaluation,
    evaluate_alert_rules,
    triggered_alert_events,
)
from project5_ai.alerts.writer import AlertEventWriter


def _require_evaluation(value: AlertRuleEvaluation) -> AlertRuleEvaluation:
    if not isinstance(value, AlertRuleEvaluation):
        raise TypeError("evaluations must contain AlertRuleEvaluation records.")
    return value


def _require_alert_event(value: AlertEvent) -> AlertEvent:
    if not isinstance(value, AlertEvent):
        raise TypeError("events must contain AlertEvent records.")
    return value


@dataclass(frozen=True, slots=True)
class AlertEvaluationRun:
    """Result of evaluating local alert rules and writing triggered events."""

    evaluations: tuple[AlertRuleEvaluation, ...]
    triggered_events: tuple[AlertEvent, ...]
    written_events: tuple[AlertEvent, ...]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "evaluations",
            tuple(_require_evaluation(evaluation) for evaluation in self.evaluations),
        )
        object.__setattr__(
            self,
            "triggered_events",
            tuple(_require_alert_event(event) for event in self.triggered_events),
        )
        object.__setattr__(
            self,
            "written_events",
            tuple(_require_alert_event(event) for event in self.written_events),
        )

        if self.written_events != self.triggered_events:
            raise ValueError("written events must match triggered events.")

    @property
    def evaluated_count(self) -> int:
        """Return the number of evaluated rules."""
        return len(self.evaluations)

    @property
    def triggered_count(self) -> int:
        """Return the number of triggered alert events."""
        return len(self.triggered_events)

    @property
    def written_count(self) -> int:
        """Return the number of written alert events."""
        return len(self.written_events)

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable alert evaluation run payload."""
        return {
            "evaluated_count": self.evaluated_count,
            "triggered_count": self.triggered_count,
            "written_count": self.written_count,
            "evaluations": [evaluation.to_dict() for evaluation in self.evaluations],
            "triggered_events": [event.to_dict() for event in self.triggered_events],
            "written_events": [event.to_dict() for event in self.written_events],
        }


def evaluate_and_write_alerts(
    rules: Iterable[AlertRule],
    observations: Mapping[str, float | int],
    writer: AlertEventWriter,
    *,
    evaluated_at: datetime | None = None,
) -> AlertEvaluationRun:
    """Evaluate local alert rules and write triggered alert events."""
    if not isinstance(writer, AlertEventWriter):
        raise TypeError("writer must implement AlertEventWriter.")

    evaluations = evaluate_alert_rules(
        rules,
        observations,
        evaluated_at=evaluated_at,
    )
    events = triggered_alert_events(evaluations)
    written_events = writer.write_many(events)

    return AlertEvaluationRun(
        evaluations=evaluations,
        triggered_events=events,
        written_events=written_events,
    )
