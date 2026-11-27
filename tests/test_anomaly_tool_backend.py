"""The anomaly tool names the backend this repository really reads anomalies from."""

from __future__ import annotations

from pathlib import Path

from project5_ai.routing import classify_query
from project5_ai.sources.project4_adapter import PROJECT4_READER_ROLE
from project5_ai.sources.project4_views import PROJECT4_INTEGRATION_SCHEMA, PROJECT4_VIEWS
from project5_ai.tools.anomaly_tool import execute_anomaly_search_tool

TOOL_SOURCE = (
    Path(__file__).resolve().parents[1] / "src" / "project5_ai" / "tools" / "anomaly_tool.py"
)


def test_the_anomaly_tool_backend_is_the_integration_views() -> None:
    payload = execute_anomaly_search_tool(classify_query("show anomalies detected by ML pipeline"))

    assert payload["requires_backend"] == "project4_integration_views"
    assert payload["status"] == "not_executed"
    assert PROJECT4_INTEGRATION_SCHEMA == "integration"
    assert {view.qualified_name for view in PROJECT4_VIEWS} == {
        "integration.model_metadata",
        "integration.prediction_outputs",
        "integration.drift_validation_rollback",
    }


def test_the_anomaly_tool_text_names_the_views_and_the_reader_role() -> None:
    text = TOOL_SOURCE.read_text(encoding="utf-8")

    assert "project4_anomaly_records" not in text
    assert "three integration\nviews as project5_reader" in text
    assert PROJECT4_READER_ROLE == "project5_reader"
