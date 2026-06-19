"""Tests for deterministic local alert rule evaluation."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from math import inf, nan

import pytest

from project5_ai.alerts import (
    AlertComparison,
    AlertRule,
    AlertRuleEvaluation,
    AlertSeverity,
    AlertType,
    evaluate_alert_rules,
    triggered_alert_events,
)

EVALUATED_AT = datetime(2026, 6, 19, 14, 0, tzinfo=UTC)


def build_rule(**overrides) -> AlertRule:
    values = {
        "rule_id": "empty_retrieval_spike",
        "alert_type": AlertType.EMPTY_RETRIEVAL_SPIKE,
        "severity": AlertSeverity.WARNING,
        "component": "retrieval_api",
        "metric_name": "project5_empty_retrieval_total",
        "threshold": 5.0,
        "comparison": AlertComparison.GREATER_THAN_OR_EQUAL,
        "message": "Empty retrieval count crossed the local warning threshold.",
        "source": "project5_api_metrics",
        "details": {"window": "5m"},
    }
    values.update(overrides)
    return AlertRule(**values)


def test_alert_comparison_values_are_explicit() -> None:
    assert AlertComparison.GREATER_THAN == "greater_than"
    assert AlertComparison.GREATER_THAN_OR_EQUAL == "greater_than_or_equal"
    assert AlertComparison.LESS_THAN == "less_than"
    assert AlertComparison.LESS_THAN_OR_EQUAL == "less_than_or_equal"
    assert AlertComparison.EQUAL == "equal"


@pytest.mark.parametrize(
    ("comparison", "observed", "threshold", "expected"),
    (
        (AlertComparison.GREATER_THAN, 6, 5, True),
        (AlertComparison.GREATER_THAN, 5, 5, False),
        (AlertComparison.GREATER_THAN_OR_EQUAL, 5, 5, True),
        (AlertComparison.LESS_THAN, 4, 5, True),
        (AlertComparison.LESS_THAN_OR_EQUAL, 5, 5, True),
        (AlertComparison.EQUAL, 5, 5, True),
        (AlertComparison.EQUAL, 6, 5, False),
    ),
)
def test_alert_comparison_matches_thresholds(
    comparison: AlertComparison,
    observed: float,
    threshold: float,
    expected: bool,
) -> None:
    assert comparison.matches(observed, threshold) is expected


def test_alert_rule_triggers_alert_event_when_threshold_crosses() -> None:
    rule = build_rule()

    evaluation = rule.evaluate(
        10,
        evaluated_at=EVALUATED_AT,
        extra_details={"observed_window": "last_5m"},
    )

    assert evaluation.triggered is True
    assert evaluation.event is not None
    assert evaluation.event.alert_id == "alert_empty_retrieval_spike_20260619T140000Z"
    assert evaluation.event.alert_type is AlertType.EMPTY_RETRIEVAL_SPIKE
    assert evaluation.event.severity is AlertSeverity.WARNING
    assert evaluation.event.component == "retrieval_api"
    assert evaluation.event.source == "project5_api_metrics"
    assert evaluation.event.details == {
        "window": "5m",
        "observed_window": "last_5m",
        "metric_name": "project5_empty_retrieval_total",
        "observed_value": 10.0,
        "threshold": 5.0,
        "comparison": "greater_than_or_equal",
    }


def test_alert_rule_does_not_trigger_when_threshold_is_not_crossed() -> None:
    rule = build_rule()

    evaluation = rule.evaluate(4, evaluated_at=EVALUATED_AT)

    assert evaluation.triggered is False
    assert evaluation.event is None


def test_alert_rule_evaluation_serializes_to_json_safe_payload() -> None:
    rule = build_rule()
    evaluation = rule.evaluate(10, evaluated_at=EVALUATED_AT)

    payload = evaluation.to_dict()

    assert payload["rule_id"] == "empty_retrieval_spike"
    assert payload["metric_name"] == "project5_empty_retrieval_total"
    assert payload["observed_value"] == 10.0
    assert payload["threshold"] == 5.0
    assert payload["comparison"] == "greater_than_or_equal"
    assert payload["triggered"] is True
    assert payload["evaluated_at"] == "2026-06-19T14:00:00+00:00"
    assert payload["event"]["alert_type"] == "empty_retrieval_spike"


def test_evaluate_alert_rules_skips_rules_without_observations() -> None:
    first = build_rule(rule_id="empty_retrieval_spike")
    second = build_rule(
        rule_id="llm_provider_failure",
        alert_type=AlertType.LLM_PROVIDER_FAILURE,
        metric_name="project5_llm_provider_failure_total",
    )

    evaluations = evaluate_alert_rules(
        [first, second],
        {"project5_empty_retrieval_total": 7},
        evaluated_at=EVALUATED_AT,
    )

    assert len(evaluations) == 1
    assert evaluations[0].rule_id == "empty_retrieval_spike"


def test_triggered_alert_events_returns_only_triggered_events() -> None:
    triggered = build_rule(rule_id="empty_retrieval_spike").evaluate(
        10,
        evaluated_at=EVALUATED_AT,
    )
    not_triggered = build_rule(rule_id="no_empty_retrieval_spike").evaluate(
        1,
        evaluated_at=EVALUATED_AT,
    )

    events = triggered_alert_events([triggered, not_triggered])

    assert events == (triggered.event,)


def test_alert_rule_is_immutable() -> None:
    rule = build_rule()

    with pytest.raises(FrozenInstanceError):
        rule.threshold = 99.0  # type: ignore[misc]


@pytest.mark.parametrize(
    "field_name",
    ("rule_id", "component", "metric_name", "message"),
)
def test_alert_rule_rejects_blank_required_strings(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_rule(**{field_name: "   "})


def test_alert_rule_rejects_blank_source_when_provided() -> None:
    with pytest.raises(ValueError, match="source must not be empty"):
        build_rule(source="   ")


@pytest.mark.parametrize("bad_value", (inf, -inf, nan))
def test_alert_rule_rejects_non_finite_thresholds(bad_value: float) -> None:
    with pytest.raises(ValueError, match="threshold must be finite"):
        build_rule(threshold=bad_value)


def test_alert_rule_rejects_boolean_threshold() -> None:
    with pytest.raises(TypeError, match="threshold must be numeric"):
        build_rule(threshold=True)  # type: ignore[arg-type]


def test_alert_rule_rejects_non_finite_observed_value() -> None:
    rule = build_rule()

    with pytest.raises(ValueError, match="observed_value must be finite"):
        rule.evaluate(nan, evaluated_at=EVALUATED_AT)


def test_alert_rule_rejects_boolean_observed_value() -> None:
    rule = build_rule()

    with pytest.raises(TypeError, match="observed_value must be numeric"):
        rule.evaluate(False, evaluated_at=EVALUATED_AT)


def test_alert_rule_rejects_naive_evaluated_at() -> None:
    rule = build_rule()

    with pytest.raises(ValueError, match="evaluated_at must be timezone-aware"):
        rule.evaluate(10, evaluated_at=datetime(2026, 6, 19, 14, 0))


def test_triggered_evaluation_requires_event() -> None:
    with pytest.raises(ValueError, match="triggered evaluations must include"):
        AlertRuleEvaluation(
            rule_id="bad",
            metric_name="project5_empty_retrieval_total",
            observed_value=10,
            threshold=5,
            comparison=AlertComparison.GREATER_THAN,
            triggered=True,
            evaluated_at=EVALUATED_AT,
            event=None,
        )


def test_non_triggered_evaluation_rejects_event() -> None:
    event = build_rule().evaluate(10, evaluated_at=EVALUATED_AT).event

    with pytest.raises(ValueError, match="non-triggered evaluations must not include"):
        AlertRuleEvaluation(
            rule_id="bad",
            metric_name="project5_empty_retrieval_total",
            observed_value=1,
            threshold=5,
            comparison=AlertComparison.GREATER_THAN,
            triggered=False,
            evaluated_at=EVALUATED_AT,
            event=event,
        )


def test_evaluate_alert_rules_rejects_non_rule_records() -> None:
    with pytest.raises(TypeError, match="rules must contain AlertRule"):
        evaluate_alert_rules(["bad"], {}, evaluated_at=EVALUATED_AT)  # type: ignore[list-item]


def test_triggered_alert_events_rejects_non_evaluation_records() -> None:
    with pytest.raises(TypeError, match="evaluations must contain AlertRuleEvaluation"):
        triggered_alert_events(["bad"])  # type: ignore[list-item]


def test_alert_rule_exports_are_available_from_package() -> None:
    assert AlertComparison.GREATER_THAN.value == "greater_than"
    assert AlertRule.__name__ == "AlertRule"
    assert AlertRuleEvaluation.__name__ == "AlertRuleEvaluation"
