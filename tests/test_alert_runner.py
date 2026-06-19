"""Tests for local alert evaluation runner."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from project5_ai.alerts import (
    DEFAULT_ALERT_RULES,
    AlertEvaluationRun,
    AlertEvent,
    InMemoryAlertEventWriter,
    JsonlAlertEventWriter,
    evaluate_and_write_alerts,
)

EVALUATED_AT = datetime(2026, 6, 19, 16, 0, tzinfo=UTC)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def triggering_observations() -> dict[str, float]:
    return {
        "project5_index_age_seconds": 90000.0,
        "project5_empty_retrieval_total_increase_5m": 7.0,
        "project5_low_score_retrieval_total_increase_5m": 9.0,
        "project5_llm_provider_failure_total_increase_5m": 1.0,
        "project5_embedding_failure_total_increase_5m": 1.0,
        "project5_chunk_validation_failure_total_increase_5m": 2.0,
        "project5_rag_eval_regression_total_increase_1h": 1.0,
    }


def quiet_observations() -> dict[str, float]:
    return {
        "project5_index_age_seconds": 10.0,
        "project5_empty_retrieval_total_increase_5m": 0.0,
        "project5_low_score_retrieval_total_increase_5m": 0.0,
        "project5_llm_provider_failure_total_increase_5m": 0.0,
        "project5_embedding_failure_total_increase_5m": 0.0,
        "project5_chunk_validation_failure_total_increase_5m": 0.0,
        "project5_rag_eval_regression_total_increase_1h": 0.0,
    }


def test_evaluate_and_write_alerts_records_triggered_events_in_memory() -> None:
    writer = InMemoryAlertEventWriter()

    result = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES,
        triggering_observations(),
        writer,
        evaluated_at=EVALUATED_AT,
    )

    assert isinstance(result, AlertEvaluationRun)
    assert result.evaluated_count == len(DEFAULT_ALERT_RULES)
    assert result.triggered_count == len(DEFAULT_ALERT_RULES)
    assert result.written_count == len(DEFAULT_ALERT_RULES)
    assert writer.events == result.triggered_events
    assert result.written_events == result.triggered_events


def test_evaluate_and_write_alerts_writes_no_events_when_thresholds_are_quiet() -> None:
    writer = InMemoryAlertEventWriter()

    result = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES,
        quiet_observations(),
        writer,
        evaluated_at=EVALUATED_AT,
    )

    assert result.evaluated_count == len(DEFAULT_ALERT_RULES)
    assert result.triggered_count == 0
    assert result.written_count == 0
    assert writer.events == ()


def test_evaluate_and_write_alerts_skips_rules_without_observations() -> None:
    writer = InMemoryAlertEventWriter()

    result = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES,
        {},
        writer,
        evaluated_at=EVALUATED_AT,
    )

    assert result.evaluated_count == 0
    assert result.triggered_count == 0
    assert result.written_count == 0
    assert writer.events == ()


def test_evaluate_and_write_alerts_can_write_jsonl_events(tmp_path: Path) -> None:
    path = tmp_path / "alerts" / "alerts.jsonl"
    writer = JsonlAlertEventWriter(path)

    result = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES,
        triggering_observations(),
        writer,
        evaluated_at=EVALUATED_AT,
    )

    assert result.written_count == len(DEFAULT_ALERT_RULES)
    rows = read_jsonl(path)
    assert rows == [event.to_dict() for event in result.triggered_events]


def test_alert_evaluation_run_serializes_to_json_safe_payload() -> None:
    writer = InMemoryAlertEventWriter()
    result = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES[:1],
        {"project5_index_age_seconds": 90000.0},
        writer,
        evaluated_at=EVALUATED_AT,
    )

    payload = result.to_dict()

    assert payload["evaluated_count"] == 1
    assert payload["triggered_count"] == 1
    assert payload["written_count"] == 1
    assert payload["evaluations"][0]["rule_id"] == "stale_index_warning"
    assert payload["triggered_events"][0]["alert_type"] == "stale_index"
    assert payload["written_events"][0]["alert_type"] == "stale_index"


def test_alert_evaluation_run_rejects_written_event_mismatch() -> None:
    writer = InMemoryAlertEventWriter()
    result = evaluate_and_write_alerts(
        DEFAULT_ALERT_RULES[:1],
        {"project5_index_age_seconds": 90000.0},
        writer,
        evaluated_at=EVALUATED_AT,
    )

    with pytest.raises(ValueError, match="written events must match triggered events"):
        AlertEvaluationRun(
            evaluations=result.evaluations,
            triggered_events=result.triggered_events,
            written_events=(),
        )


def test_alert_evaluation_run_rejects_invalid_evaluation_records() -> None:
    with pytest.raises(TypeError, match="evaluations must contain"):
        AlertEvaluationRun(
            evaluations=("bad",),  # type: ignore[arg-type]
            triggered_events=(),
            written_events=(),
        )


def test_alert_evaluation_run_rejects_invalid_event_records() -> None:
    with pytest.raises(TypeError, match="events must contain AlertEvent"):
        AlertEvaluationRun(
            evaluations=(),
            triggered_events=("bad",),  # type: ignore[arg-type]
            written_events=("bad",),  # type: ignore[arg-type]
        )


def test_evaluate_and_write_alerts_rejects_invalid_writer() -> None:
    with pytest.raises(TypeError, match="writer must implement AlertEventWriter"):
        evaluate_and_write_alerts(
            DEFAULT_ALERT_RULES,
            triggering_observations(),
            object(),  # type: ignore[arg-type]
            evaluated_at=EVALUATED_AT,
        )


def test_alert_runner_exports_are_available_from_package() -> None:
    assert AlertEvaluationRun.__name__ == "AlertEvaluationRun"
    assert AlertEvent.__name__ == "AlertEvent"
