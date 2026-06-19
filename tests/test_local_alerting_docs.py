"""Documentation truth checks for the local alerting layer."""

from __future__ import annotations

from pathlib import Path

DOC_PATH = Path("docs/local_alerting.md")
RETRIEVAL_DESIGN_PATH = Path("docs/retrieval_design.md")


def test_local_alerting_doc_exists() -> None:
    assert DOC_PATH.exists()


def test_local_alerting_doc_names_implemented_components() -> None:
    text = DOC_PATH.read_text()

    assert "AlertEvent" in text
    assert "InMemoryAlertEventWriter" in text
    assert "JsonlAlertEventWriter" in text
    assert "AlertRule" in text
    assert "AlertEvaluationRun" in text
    assert "evaluate_and_write_alerts" in text


def test_local_alerting_doc_covers_default_alert_types() -> None:
    text = DOC_PATH.read_text()

    for alert_type in (
        "stale_index",
        "empty_retrieval_spike",
        "low_score_retrieval_spike",
        "llm_provider_failure",
        "embedding_failure",
        "chunk_validation_failure",
        "eval_regression",
    ):
        assert alert_type in text


def test_local_alerting_doc_preserves_not_implemented_boundary() -> None:
    text = DOC_PATH.read_text()

    for planned_item in (
        "Prometheus scraping",
        "Prometheus alert rule files",
        "PostgreSQL alert-event persistence",
        "Slack notifications",
        "email notifications",
        "webhook delivery",
        "API endpoints for alert history",
    ):
        assert planned_item in text


def test_retrieval_design_mentions_local_alerting_without_external_delivery_claims() -> None:
    text = RETRIEVAL_DESIGN_PATH.read_text()

    assert "deterministic local alerting layer" in text
    assert "PostgreSQL alert persistence" in text
    assert "Slack/email/webhook delivery remain planned work" in text


def test_local_alerting_doc_describes_evaluate_alerts_script() -> None:
    text = DOC_PATH.read_text()

    assert "scripts/evaluate_alerts.py" in text
    assert "--dry-run" in text
    assert "data/generated/vector_index/manifest.json" in text
    assert "data/generated/alerts/alert_events.jsonl" in text
    assert "JsonlAlertEventWriter" in text


def test_local_alerting_doc_keeps_evaluate_alerts_local_only() -> None:
    text = DOC_PATH.read_text()

    assert "does not scrape Prometheus" in text
    assert "write PostgreSQL" in text
    assert "call Slack/email" in text
    assert "send webhooks" in text
    assert "API alert-history endpoint" in text


def test_operations_runbook_documents_local_alert_evaluation() -> None:
    text = Path("docs/operations_runbook.md").read_text()

    assert "## Local alert evaluation" in text
    assert "python scripts/evaluate_alerts.py --dry-run" in text
    assert "data/generated/alerts/alert_events.jsonl" in text
    assert "must not be staged or committed" in text
    assert "no PostgreSQL alert persistence" in text
    assert "no Slack/email/webhook delivery" in text
