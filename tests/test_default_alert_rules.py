"""Tests for predefined AI-Decision-Intelligence-Layer local alert rules."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from project5_ai.alerts import (
    DEFAULT_ALERT_RULES,
    AlertRule,
    AlertSeverity,
    AlertType,
    alert_rules_by_id,
    build_default_alert_rules,
    default_alert_rules_by_id,
    evaluate_alert_rules,
    triggered_alert_events,
)

EVALUATED_AT = datetime(2026, 6, 19, 15, 0, tzinfo=UTC)


def test_default_alert_rules_are_exported_as_immutable_tuple() -> None:
    rules = build_default_alert_rules()

    assert rules is DEFAULT_ALERT_RULES
    assert isinstance(rules, tuple)
    assert all(isinstance(rule, AlertRule) for rule in rules)


def test_default_alert_rules_cover_project5_alert_types() -> None:
    alert_types = {rule.alert_type for rule in DEFAULT_ALERT_RULES}

    assert alert_types == {
        AlertType.STALE_INDEX,
        AlertType.EMPTY_RETRIEVAL_SPIKE,
        AlertType.LOW_SCORE_RETRIEVAL_SPIKE,
        AlertType.LLM_PROVIDER_FAILURE,
        AlertType.EMBEDDING_FAILURE,
        AlertType.CHUNK_VALIDATION_FAILURE,
        AlertType.EVAL_REGRESSION,
    }


def test_default_alert_rule_ids_are_stable() -> None:
    assert tuple(rule.rule_id for rule in DEFAULT_ALERT_RULES) == (
        "stale_index_warning",
        "stale_index_critical",
        "empty_retrieval_spike_warning",
        "low_score_retrieval_spike_warning",
        "llm_provider_failure_critical",
        "embedding_failure_critical",
        "chunk_validation_failure_warning",
        "rag_eval_regression_critical",
    )


def test_default_alert_rules_have_unique_rule_ids() -> None:
    rule_ids = [rule.rule_id for rule in DEFAULT_ALERT_RULES]

    assert len(rule_ids) == len(set(rule_ids))


def test_default_alert_rules_use_expected_severities() -> None:
    rules_by_id = default_alert_rules_by_id()

    assert rules_by_id["stale_index_warning"].severity is AlertSeverity.WARNING
    assert rules_by_id["stale_index_critical"].severity is AlertSeverity.CRITICAL
    assert rules_by_id["empty_retrieval_spike_warning"].severity is AlertSeverity.WARNING
    assert rules_by_id["llm_provider_failure_critical"].severity is AlertSeverity.CRITICAL
    assert rules_by_id["rag_eval_regression_critical"].severity is AlertSeverity.CRITICAL


def test_default_alert_rules_define_metric_observation_names() -> None:
    metric_names = {rule.metric_name for rule in DEFAULT_ALERT_RULES}

    assert "project5_index_age_seconds" in metric_names
    assert "project5_empty_retrieval_total_increase_5m" in metric_names
    assert "project5_low_score_retrieval_total_increase_5m" in metric_names
    assert "project5_llm_provider_failure_total_increase_5m" in metric_names
    assert "project5_embedding_failure_total_increase_5m" in metric_names
    assert "project5_chunk_validation_failure_total_increase_5m" in metric_names
    assert "project5_rag_eval_regression_total_increase_1h" in metric_names


def test_default_alert_rules_can_trigger_events_from_observations() -> None:
    observations = {
        "project5_index_age_seconds": 90000,
        "project5_empty_retrieval_total_increase_5m": 7,
        "project5_low_score_retrieval_total_increase_5m": 9,
        "project5_llm_provider_failure_total_increase_5m": 1,
        "project5_embedding_failure_total_increase_5m": 1,
        "project5_chunk_validation_failure_total_increase_5m": 2,
        "project5_rag_eval_regression_total_increase_1h": 1,
    }

    evaluations = evaluate_alert_rules(
        DEFAULT_ALERT_RULES,
        observations,
        evaluated_at=EVALUATED_AT,
    )
    events = triggered_alert_events(evaluations)

    assert len(evaluations) == len(DEFAULT_ALERT_RULES)
    assert len(events) == len(DEFAULT_ALERT_RULES)
    assert {event.alert_type for event in events} == {
        AlertType.STALE_INDEX,
        AlertType.EMPTY_RETRIEVAL_SPIKE,
        AlertType.LOW_SCORE_RETRIEVAL_SPIKE,
        AlertType.LLM_PROVIDER_FAILURE,
        AlertType.EMBEDDING_FAILURE,
        AlertType.CHUNK_VALIDATION_FAILURE,
        AlertType.EVAL_REGRESSION,
    }


def test_default_alert_rules_do_not_trigger_below_thresholds() -> None:
    observations = {
        "project5_index_age_seconds": 10,
        "project5_empty_retrieval_total_increase_5m": 0,
        "project5_low_score_retrieval_total_increase_5m": 0,
        "project5_llm_provider_failure_total_increase_5m": 0,
        "project5_embedding_failure_total_increase_5m": 0,
        "project5_chunk_validation_failure_total_increase_5m": 0,
        "project5_rag_eval_regression_total_increase_1h": 0,
    }

    evaluations = evaluate_alert_rules(
        DEFAULT_ALERT_RULES,
        observations,
        evaluated_at=EVALUATED_AT,
    )

    assert triggered_alert_events(evaluations) == ()


def test_alert_rules_by_id_returns_rules_keyed_by_rule_id() -> None:
    rules_by_id = alert_rules_by_id(DEFAULT_ALERT_RULES)

    assert set(rules_by_id) == {rule.rule_id for rule in DEFAULT_ALERT_RULES}
    assert rules_by_id["empty_retrieval_spike_warning"].alert_type is (
        AlertType.EMPTY_RETRIEVAL_SPIKE
    )


def test_alert_rules_by_id_rejects_duplicate_rule_ids() -> None:
    duplicate_rule = DEFAULT_ALERT_RULES[0]

    with pytest.raises(ValueError, match="duplicate alert rule id"):
        alert_rules_by_id([duplicate_rule, duplicate_rule])


def test_alert_rules_by_id_rejects_non_rule_records() -> None:
    with pytest.raises(TypeError, match="rules must contain AlertRule"):
        alert_rules_by_id(["bad"])  # type: ignore[list-item]


def test_default_alert_rules_do_not_configure_external_notifications() -> None:
    forbidden_keys = {"slack_channel", "email", "webhook_url", "notification_target"}

    for rule in DEFAULT_ALERT_RULES:
        assert forbidden_keys.isdisjoint(rule.details)
