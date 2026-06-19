"""Tests for local alert event models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime

import pytest

from project5_ai.alerts import AlertEvent, AlertSeverity, AlertStatus, AlertType


def build_alert(**overrides) -> AlertEvent:
    values = {
        "alert_id": "alert_empty_retrieval_spike_001",
        "alert_type": AlertType.EMPTY_RETRIEVAL_SPIKE,
        "severity": AlertSeverity.WARNING,
        "component": "retrieval_api",
        "message": "Empty retrieval count crossed the local warning threshold.",
        "status": AlertStatus.OPEN,
        "created_at": datetime(2026, 6, 19, 12, 30, tzinfo=UTC),
        "source": "project5_api_metrics",
        "details": {
            "metric": "project5_empty_retrieval_total",
            "window": "5m",
            "observed_count": 10,
            "threshold": 5,
        },
    }
    values.update(overrides)
    return AlertEvent(**values)


def test_alert_type_values_are_explicit() -> None:
    assert AlertType.STALE_INDEX == "stale_index"
    assert AlertType.EMPTY_RETRIEVAL_SPIKE == "empty_retrieval_spike"
    assert AlertType.LOW_SCORE_RETRIEVAL_SPIKE == "low_score_retrieval_spike"
    assert AlertType.LLM_PROVIDER_FAILURE == "llm_provider_failure"
    assert AlertType.EMBEDDING_FAILURE == "embedding_failure"
    assert AlertType.CHUNK_VALIDATION_FAILURE == "chunk_validation_failure"
    assert AlertType.EVAL_REGRESSION == "eval_regression"


def test_alert_severity_values_match_sql_contract() -> None:
    assert AlertSeverity.INFO == "info"
    assert AlertSeverity.WARNING == "warning"
    assert AlertSeverity.CRITICAL == "critical"


def test_alert_status_values_match_sql_contract() -> None:
    assert AlertStatus.OPEN == "open"
    assert AlertStatus.ACKNOWLEDGED == "acknowledged"
    assert AlertStatus.RESOLVED == "resolved"


def test_alert_event_serializes_to_json_safe_payload() -> None:
    alert = build_alert()

    payload = alert.to_dict()

    assert payload == {
        "alert_id": "alert_empty_retrieval_spike_001",
        "alert_type": "empty_retrieval_spike",
        "severity": "warning",
        "component": "retrieval_api",
        "message": "Empty retrieval count crossed the local warning threshold.",
        "status": "open",
        "created_at": "2026-06-19T12:30:00+00:00",
        "resolved_at": None,
        "source": "project5_api_metrics",
        "details": {
            "metric": "project5_empty_retrieval_total",
            "window": "5m",
            "observed_count": 10,
            "threshold": 5,
        },
    }


def test_open_and_acknowledged_alerts_require_operator_attention() -> None:
    assert build_alert(status=AlertStatus.OPEN).is_open is True
    assert build_alert(status=AlertStatus.ACKNOWLEDGED).is_open is True


def test_resolved_alert_is_not_open() -> None:
    alert = build_alert(
        status=AlertStatus.RESOLVED,
        resolved_at=datetime(2026, 6, 19, 12, 45, tzinfo=UTC),
    )

    assert alert.is_open is False


def test_resolved_alert_requires_resolved_at() -> None:
    with pytest.raises(ValueError, match="resolved alerts must include resolved_at"):
        build_alert(status=AlertStatus.RESOLVED, resolved_at=None)


def test_unresolved_alert_rejects_resolved_at() -> None:
    with pytest.raises(ValueError, match="resolved_at is only allowed"):
        build_alert(
            status=AlertStatus.OPEN,
            resolved_at=datetime(2026, 6, 19, 12, 45, tzinfo=UTC),
        )


@pytest.mark.parametrize(
    "field_name",
    ("alert_id", "component", "message"),
)
def test_alert_event_rejects_blank_required_strings(field_name: str) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        build_alert(**{field_name: "   "})


def test_alert_event_rejects_blank_source_when_provided() -> None:
    with pytest.raises(ValueError, match="source must not be empty"):
        build_alert(source="   ")


def test_alert_event_rejects_naive_created_at() -> None:
    with pytest.raises(ValueError, match="created_at must be timezone-aware"):
        build_alert(created_at=datetime(2026, 6, 19, 12, 30))


def test_alert_event_rejects_naive_resolved_at() -> None:
    with pytest.raises(ValueError, match="resolved_at must be timezone-aware"):
        build_alert(
            status=AlertStatus.RESOLVED,
            resolved_at=datetime(2026, 6, 19, 12, 45),
        )


def test_alert_event_is_immutable() -> None:
    alert = build_alert()

    with pytest.raises(FrozenInstanceError):
        alert.message = "changed"  # type: ignore[misc]


def test_alert_event_exports_are_available_from_package() -> None:
    assert AlertEvent.__name__ == "AlertEvent"
    assert AlertType.LLM_PROVIDER_FAILURE.value == "llm_provider_failure"
