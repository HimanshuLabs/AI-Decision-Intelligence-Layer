"""Local alert event models, rules, runners, and writers for AI-Decision-Intelligence-Layer
observability."""

from project5_ai.alerts.default_rules import (
    DEFAULT_ALERT_RULES,
    alert_rules_by_id,
    build_default_alert_rules,
    default_alert_rules_by_id,
)
from project5_ai.alerts.models import (
    AlertEvent,
    AlertSeverity,
    AlertStatus,
    AlertType,
)
from project5_ai.alerts.observations import (
    DEFAULT_ALERT_OBSERVATION_NAMES,
    PROJECT5_CHUNK_VALIDATION_FAILURE_TOTAL_INCREASE_5M,
    PROJECT5_EMBEDDING_FAILURE_TOTAL_INCREASE_5M,
    PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M,
    PROJECT5_INDEX_AGE_SECONDS,
    PROJECT5_LLM_PROVIDER_FAILURE_TOTAL_INCREASE_5M,
    PROJECT5_LOW_SCORE_RETRIEVAL_TOTAL_INCREASE_5M,
    PROJECT5_RAG_EVAL_REGRESSION_TOTAL_INCREASE_1H,
    AlertObservationSnapshot,
    build_alert_observation_snapshot,
    build_index_age_observation_snapshot,
)
from project5_ai.alerts.rules import (
    AlertComparison,
    AlertRule,
    AlertRuleEvaluation,
    evaluate_alert_rules,
    triggered_alert_events,
)
from project5_ai.alerts.runner import (
    AlertEvaluationRun,
    evaluate_and_write_alerts,
)
from project5_ai.alerts.writer import (
    AlertEventWriter,
    InMemoryAlertEventWriter,
    JsonlAlertEventWriter,
)

__all__ = [
    "DEFAULT_ALERT_RULES",
    "DEFAULT_ALERT_OBSERVATION_NAMES",
    "PROJECT5_CHUNK_VALIDATION_FAILURE_TOTAL_INCREASE_5M",
    "PROJECT5_EMBEDDING_FAILURE_TOTAL_INCREASE_5M",
    "PROJECT5_EMPTY_RETRIEVAL_TOTAL_INCREASE_5M",
    "PROJECT5_INDEX_AGE_SECONDS",
    "PROJECT5_LLM_PROVIDER_FAILURE_TOTAL_INCREASE_5M",
    "PROJECT5_LOW_SCORE_RETRIEVAL_TOTAL_INCREASE_5M",
    "PROJECT5_RAG_EVAL_REGRESSION_TOTAL_INCREASE_1H",
    "AlertObservationSnapshot",
    "build_alert_observation_snapshot",
    "build_index_age_observation_snapshot",
    "AlertComparison",
    "AlertEvaluationRun",
    "AlertEvent",
    "AlertEventWriter",
    "AlertRule",
    "AlertRuleEvaluation",
    "AlertSeverity",
    "AlertStatus",
    "AlertType",
    "InMemoryAlertEventWriter",
    "JsonlAlertEventWriter",
    "alert_rules_by_id",
    "build_default_alert_rules",
    "default_alert_rules_by_id",
    "evaluate_alert_rules",
    "evaluate_and_write_alerts",
    "triggered_alert_events",
]
