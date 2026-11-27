"""Default local alert rules for AI-Decision-Intelligence-Layer observability.

These rules define deterministic thresholds only. They do not collect metrics,
write alert events, configure Prometheus alert files, or send notifications.
"""

from __future__ import annotations

from collections.abc import Iterable

from project5_ai.alerts.models import AlertSeverity, AlertType
from project5_ai.alerts.rules import AlertComparison, AlertRule

DEFAULT_ALERT_RULES: tuple[AlertRule, ...] = (
    AlertRule(
        rule_id="stale_index_warning",
        alert_type=AlertType.STALE_INDEX,
        severity=AlertSeverity.WARNING,
        component="indexing_pipeline",
        metric_name="project5_index_age_seconds",
        threshold=3600.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="Local vector index age crossed the warning threshold.",
        source="project5_index_status",
        details={
            "window": "point_in_time",
            "threshold_label": "1h",
        },
    ),
    AlertRule(
        rule_id="stale_index_critical",
        alert_type=AlertType.STALE_INDEX,
        severity=AlertSeverity.CRITICAL,
        component="indexing_pipeline",
        metric_name="project5_index_age_seconds",
        threshold=86400.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="Local vector index age crossed the critical threshold.",
        source="project5_index_status",
        details={
            "window": "point_in_time",
            "threshold_label": "24h",
        },
    ),
    AlertRule(
        rule_id="empty_retrieval_spike_warning",
        alert_type=AlertType.EMPTY_RETRIEVAL_SPIKE,
        severity=AlertSeverity.WARNING,
        component="retrieval_api",
        metric_name="project5_empty_retrieval_total_increase_5m",
        threshold=5.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="Empty retrieval count crossed the local warning threshold.",
        source="project5_api_metrics",
        details={
            "window": "5m",
            "metric_family": "project5_empty_retrieval_total",
        },
    ),
    AlertRule(
        rule_id="low_score_retrieval_spike_warning",
        alert_type=AlertType.LOW_SCORE_RETRIEVAL_SPIKE,
        severity=AlertSeverity.WARNING,
        component="retrieval_engine",
        metric_name="project5_low_score_retrieval_total_increase_5m",
        threshold=5.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="Low-score retrieval count crossed the local warning threshold.",
        source="project5_retrieval_quality",
        details={
            "window": "5m",
            "metric_family": "project5_low_score_retrieval_total",
        },
    ),
    AlertRule(
        rule_id="llm_provider_failure_critical",
        alert_type=AlertType.LLM_PROVIDER_FAILURE,
        severity=AlertSeverity.CRITICAL,
        component="answer_api",
        metric_name="project5_llm_provider_failure_total_increase_5m",
        threshold=1.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="LLM provider failures crossed the local critical threshold.",
        source="project5_api_metrics",
        details={
            "window": "5m",
            "metric_family": "project5_llm_provider_failure_total",
        },
    ),
    AlertRule(
        rule_id="embedding_failure_critical",
        alert_type=AlertType.EMBEDDING_FAILURE,
        severity=AlertSeverity.CRITICAL,
        component="embedding_pipeline",
        metric_name="project5_embedding_failure_total_increase_5m",
        threshold=1.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="Embedding failures crossed the local critical threshold.",
        source="project5_embedding_pipeline",
        details={
            "window": "5m",
            "metric_family": "project5_embedding_failure_total",
        },
    ),
    AlertRule(
        rule_id="chunk_validation_failure_warning",
        alert_type=AlertType.CHUNK_VALIDATION_FAILURE,
        severity=AlertSeverity.WARNING,
        component="chunking_pipeline",
        metric_name="project5_chunk_validation_failure_total_increase_5m",
        threshold=1.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="Chunk validation failures crossed the local warning threshold.",
        source="project5_chunk_validation",
        details={
            "window": "5m",
            "metric_family": "project5_chunk_validation_failure_total",
        },
    ),
    AlertRule(
        rule_id="rag_eval_regression_critical",
        alert_type=AlertType.EVAL_REGRESSION,
        severity=AlertSeverity.CRITICAL,
        component="rag_evaluation",
        metric_name="project5_rag_eval_regression_total_increase_1h",
        threshold=1.0,
        comparison=AlertComparison.GREATER_THAN_OR_EQUAL,
        message="RAG evaluation regression crossed the local critical threshold.",
        source="project5_rag_evaluation",
        details={
            "window": "1h",
            "metric_family": "project5_rag_eval_regression_total",
        },
    ),
)


def build_default_alert_rules() -> tuple[AlertRule, ...]:
    """Return default AI-Decision-Intelligence-Layer local alert rules."""
    return DEFAULT_ALERT_RULES


def alert_rules_by_id(rules: Iterable[AlertRule]) -> dict[str, AlertRule]:
    """Return rules keyed by rule ID, rejecting duplicates."""
    rules_by_id: dict[str, AlertRule] = {}

    for rule in rules:
        if not isinstance(rule, AlertRule):
            raise TypeError("rules must contain AlertRule records.")

        if rule.rule_id in rules_by_id:
            raise ValueError(f"duplicate alert rule id: {rule.rule_id}")

        rules_by_id[rule.rule_id] = rule

    return rules_by_id


def default_alert_rules_by_id() -> dict[str, AlertRule]:
    """Return default AI-Decision-Intelligence-Layer alert rules keyed by rule ID."""
    return alert_rules_by_id(DEFAULT_ALERT_RULES)
