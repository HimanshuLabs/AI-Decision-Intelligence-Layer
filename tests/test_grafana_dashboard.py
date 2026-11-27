"""Tests for the local Grafana dashboard definition."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

DASHBOARD_PATH = Path("monitoring/grafana/dashboards/project5-api-observability.json")

IMPLEMENTED_PROJECT5_METRICS = {
    "project5_retrieval_requests_total",
    "project5_answer_requests_total",
    "project5_retrieval_latency_seconds_bucket",
    "project5_answer_generation_latency_seconds_bucket",
    "project5_empty_retrieval_total",
    "project5_insufficient_evidence_total",
    "project5_llm_provider_selected_total",
    "project5_llm_provider_failure_total",
    "project5_llm_provider_calls_total",
    "project5_index_document_count",
}

PLANNED_METRICS_NOT_IMPLEMENTED = {
    "project5_index_freshness_seconds",
    "project5_vector_index_size",
    "project5_vector_index_documents",
    "project5_fallback_total",
    "project5_llm_fallback_total",
}


def load_dashboard() -> dict[str, Any]:
    return json.loads(DASHBOARD_PATH.read_text())


def collect_targets(value: Any) -> list[str]:
    if isinstance(value, dict):
        expressions: list[str] = []
        if isinstance(value.get("expr"), str):
            expressions.append(value["expr"])
        for child in value.values():
            expressions.extend(collect_targets(child))
        return expressions

    if isinstance(value, list):
        expressions: list[str] = []
        for child in value:
            expressions.extend(collect_targets(child))
        return expressions

    return []


def test_project5_grafana_dashboard_json_exists_and_is_valid() -> None:
    dashboard = load_dashboard()

    assert dashboard["title"] == "AI-Decision-Intelligence-Layer API Observability"
    assert dashboard["uid"] == "project5-api-observability"
    assert dashboard["schemaVersion"] >= 39
    assert "local-first" in dashboard["tags"]
    assert len(dashboard["panels"]) >= 8


def test_project5_grafana_dashboard_uses_prometheus_datasource_variable() -> None:
    dashboard = load_dashboard()

    datasource_variables = [
        item
        for item in dashboard["templating"]["list"]
        if item["name"] == "DS_PROMETHEUS"
    ]

    assert datasource_variables
    assert datasource_variables[0]["type"] == "datasource"
    assert datasource_variables[0]["query"] == "prometheus"

    target_expressions = collect_targets(dashboard)
    assert target_expressions
    assert all("project5_" in expression for expression in target_expressions)


def test_project5_grafana_dashboard_only_uses_implemented_project_metrics() -> None:
    dashboard = load_dashboard()
    target_expressions = collect_targets(dashboard)
    used_metrics: set[str] = set()

    for expression in target_expressions:
        used_metrics.update(re.findall(r"project5_[a-zA-Z0-9_:]+", expression))

    assert IMPLEMENTED_PROJECT5_METRICS <= used_metrics
    assert used_metrics <= IMPLEMENTED_PROJECT5_METRICS
    assert not used_metrics.intersection(PLANNED_METRICS_NOT_IMPLEMENTED)


def test_project5_grafana_dashboard_has_required_panel_titles() -> None:
    dashboard = load_dashboard()
    titles = {panel["title"] for panel in dashboard["panels"]}

    assert {
        "Request volume",
        "Retrieval latency p95",
        "Answer generation latency p95",
        "Empty retrieval and insufficient evidence",
        "LLM provider usage and failures",
        "Local vector index document count",
        "Retrieval requests in selected range",
        "Answer requests in selected range",
        "What this dashboard shows",
    } <= titles


def test_project5_grafana_dashboard_explains_tracked_signals() -> None:
    dashboard = load_dashboard()
    guide_panel = next(
        panel for panel in dashboard["panels"] if panel["title"] == "What this dashboard shows"
    )
    content = guide_panel["options"]["content"]

    expected_phrases = (
        "live local behavior of the AI-Decision-Intelligence-Layer RAG API",
        "Request volume",
        "Retrieval latency p95",
        "Answer generation latency p95",
        "Empty retrieval and insufficient evidence",
        "LLM provider usage and failures",
        "Local vector index document count",
        "Selected range totals",
        "Zero values are expected",
        "does not represent cloud or production HA monitoring",
    )

    for phrase in expected_phrases:
        assert phrase in content

    assert "\\n" not in content
    assert "Does not claim live Grafana deployment" not in content
    assert "API must run with" not in content
