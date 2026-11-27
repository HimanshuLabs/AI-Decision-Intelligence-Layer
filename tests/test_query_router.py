"""Tests for controlled query routing models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from project5_ai.routing.models import (
    AllowedRoute,
    QueryRouteDecision,
    RouteStatus,
    RouteTraceStep,
)
from project5_ai.routing.router import classify_query, normalize_query
from project5_ai.tools import (
    execute_anomaly_search_tool,
    execute_metric_summary_tool,
    execute_sql_query_tool,
    execute_vector_search_tool,
)


def test_allowed_routes_are_explicit_and_constrained() -> None:
    assert {route.value for route in AllowedRoute} == {
        "sql_query",
        "vector_search",
        "anomaly_search",
        "metric_summary",
    }


def test_route_status_values_are_explicit() -> None:
    assert RouteStatus.ROUTED == "routed"
    assert RouteStatus.FALLBACK == "fallback"


def test_route_trace_step_serializes_rule_evaluation() -> None:
    trace_step = RouteTraceStep(
        rule_name="anomaly_keyword_rule",
        matched=True,
        reason="Query contains anomaly-specific wording.",
    )

    assert trace_step.to_dict() == {
        "rule_name": "anomaly_keyword_rule",
        "matched": True,
        "reason": "Query contains anomaly-specific wording.",
    }


def test_query_route_decision_serializes_selected_tool_and_trace() -> None:
    decision = QueryRouteDecision(
        query="show anomalies detected by ML pipeline",
        route=AllowedRoute.ANOMALY_SEARCH,
        status=RouteStatus.ROUTED,
        confidence=0.95,
        reason="Matched anomaly routing terms.",
        trace=(
            RouteTraceStep(
                rule_name="anomaly_keyword_rule",
                matched=True,
                reason="Found anomaly terms.",
            ),
        ),
        filters={"source_project": "project4", "domain_tag": "anomaly_detection"},
    )

    payload = decision.to_dict()

    assert payload == {
        "query": "show anomalies detected by ML pipeline",
        "route": "anomaly_search",
        "selected_tool": "anomaly_search",
        "status": "routed",
        "confidence": 0.95,
        "reason": "Matched anomaly routing terms.",
        "trace": [
            {
                "rule_name": "anomaly_keyword_rule",
                "matched": True,
                "reason": "Found anomaly terms.",
            }
        ],
        "filters": {
            "source_project": "project4",
            "domain_tag": "anomaly_detection",
        },
    }


def test_query_route_decision_exposes_selected_tool_name() -> None:
    decision = QueryRouteDecision(
        query="summarize retrieval latency metrics",
        route=AllowedRoute.METRIC_SUMMARY,
        status=RouteStatus.ROUTED,
        confidence=0.9,
        reason="Matched metric summary wording.",
    )

    assert decision.selected_tool == "metric_summary"


@pytest.mark.parametrize(
    ("field_name", "kwargs"),
    (
        (
            "query",
            {
                "query": "   ",
                "reason": "Fallback to vector search.",
            },
        ),
        (
            "reason",
            {
                "query": "find customer behavior patterns",
                "reason": "   ",
            },
        ),
    ),
)
def test_query_route_decision_rejects_empty_required_text(
    field_name: str,
    kwargs: dict[str, str],
) -> None:
    values = {
        "query": "find customer behavior patterns",
        "route": AllowedRoute.VECTOR_SEARCH,
        "status": RouteStatus.FALLBACK,
        "confidence": 0.4,
        "reason": "Fallback to vector search.",
    }
    values.update(kwargs)

    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        QueryRouteDecision(**values)


@pytest.mark.parametrize("confidence", (-0.1, 1.1))
def test_query_route_decision_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence must be between 0.0 and 1.0"):
        QueryRouteDecision(
            query="show revenue by campaign",
            route=AllowedRoute.SQL_QUERY,
            status=RouteStatus.ROUTED,
            confidence=confidence,
            reason="Matched structured analytics wording.",
        )


def test_route_trace_step_rejects_empty_rule_name() -> None:
    with pytest.raises(ValueError, match="rule_name must not be empty"):
        RouteTraceStep(
            rule_name="   ",
            matched=False,
            reason="Rule did not match.",
        )


def test_route_trace_step_rejects_empty_reason() -> None:
    with pytest.raises(ValueError, match="reason must not be empty"):
        RouteTraceStep(
            rule_name="sql_aggregate_rule",
            matched=False,
            reason="   ",
        )


def test_query_route_decision_is_immutable() -> None:
    decision = QueryRouteDecision(
        query="find similar customer behavior patterns",
        route=AllowedRoute.VECTOR_SEARCH,
        status=RouteStatus.FALLBACK,
        confidence=0.5,
        reason="No structured route matched.",
    )

    with pytest.raises(FrozenInstanceError):
        decision.reason = "changed"  # type: ignore[misc]

def test_normalize_query_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="query must not be empty"):
        normalize_query("   ")


def test_classify_query_routes_anomaly_queries_to_anomaly_search() -> None:
    decision = classify_query("show anomalies detected by ML pipeline")

    assert decision.route is AllowedRoute.ANOMALY_SEARCH
    assert decision.selected_tool == "anomaly_search"
    assert decision.status is RouteStatus.ROUTED
    assert decision.confidence == 0.95
    assert decision.filters == {
        "source_project": "project4",
    }
    assert decision.trace[0].rule_name == "anomaly_keyword_rule"
    assert decision.trace[0].matched is True


def test_classify_query_routes_metric_queries_to_metric_summary() -> None:
    decision = classify_query("summarize retrieval latency metrics p95")

    assert decision.route is AllowedRoute.METRIC_SUMMARY
    assert decision.selected_tool == "metric_summary"
    assert decision.status is RouteStatus.ROUTED
    assert decision.confidence == 0.9
    assert decision.filters == {}


def test_classify_query_routes_structured_analytics_to_sql_query() -> None:
    decision = classify_query("show total revenue by campaign")

    assert decision.route is AllowedRoute.SQL_QUERY
    assert decision.selected_tool == "sql_query"
    assert decision.status is RouteStatus.ROUTED
    assert decision.confidence == 0.85
    assert decision.filters == {}


def test_classify_query_falls_back_to_vector_search_for_semantic_queries() -> None:
    decision = classify_query("find similar customer behavior patterns")

    assert decision.route is AllowedRoute.VECTOR_SEARCH
    assert decision.selected_tool == "vector_search"
    assert decision.status is RouteStatus.FALLBACK
    assert decision.confidence == 0.5
    assert decision.trace[-1].rule_name == "vector_fallback_rule"
    assert decision.trace[-1].matched is True


def test_classify_query_preserves_original_query_text() -> None:
    query = "  Show ML-Pipeline-Anomaly-Detection rollback anomalies  "

    decision = classify_query(query)

    assert decision.query == query
    assert decision.to_dict()["query"] == query

def test_controlled_tool_stubs_return_non_executing_payloads() -> None:
    cases = (
        (
            classify_query("show anomalies detected by ML pipeline"),
            execute_anomaly_search_tool,
            "anomaly_search",
            "project4_integration_views",
        ),
        (
            classify_query("summarize retrieval latency metrics p95"),
            execute_metric_summary_tool,
            "metric_summary",
            "metrics_store_or_observability_backend",
        ),
        (
            classify_query("show total revenue by campaign"),
            execute_sql_query_tool,
            "sql_query",
            "postgresql_or_warehouse",
        ),
        (
            classify_query("find similar customer behavior patterns"),
            execute_vector_search_tool,
            "vector_search",
            "local_vector_store",
        ),
    )

    for decision, executor, expected_tool, expected_backend in cases:
        payload = executor(decision)

        assert payload["tool"] == expected_tool
        assert payload["status"] == "not_executed"
        assert payload["query"] == decision.query
        assert payload["route"] == decision.route.value
        assert payload["requires_backend"] == expected_backend
        assert payload["filters"] == dict(decision.filters)
        assert payload["trace"] == [step.to_dict() for step in decision.trace]


def test_controlled_tool_stubs_reject_wrong_route() -> None:
    anomaly_decision = classify_query("show anomalies detected by ML pipeline")

    with pytest.raises(ValueError, match="sql_query tool requires route sql_query"):
        execute_sql_query_tool(anomaly_decision)

    with pytest.raises(ValueError, match="vector_search tool requires route vector_search"):
        execute_vector_search_tool(anomaly_decision)

    with pytest.raises(ValueError, match="metric_summary tool requires route metric_summary"):
        execute_metric_summary_tool(anomaly_decision)


def test_anomaly_tool_preserves_project4_filters_from_router() -> None:
    decision = classify_query("show anomalies detected by ML pipeline")

    payload = execute_anomaly_search_tool(decision)

    assert payload["filters"] == {
        "source_project": "project4",
    }



def test_the_router_names_only_what_the_index_has() -> None:
    from project5_ai.sources.project4_views import PROJECT4_VIEWS

    index_projects = {"project1", "project4"}
    index_tags = {view.domain_tag for view in PROJECT4_VIEWS} | {"streaming_events"}
    questions = (
        "show anomalies detected by ML pipeline",
        "summarize retrieval latency metrics p95",
        "show total revenue by campaign",
        "find customer behavior patterns",
    )

    for question in questions:
        filters = classify_query(question).filters
        assert set(filters) <= {"source_project"}, question
        assert set(filters.values()) <= index_projects, question
    assert "anomaly_detection" not in index_tags
    assert "operations_metrics" not in index_tags


def test_the_word_query_alone_does_not_make_a_question_an_sql_question() -> None:
    decision = classify_query("explain this query result")

    assert decision.route is AllowedRoute.VECTOR_SEARCH
    assert classify_query("write an sql query for revenue").route is AllowedRoute.SQL_QUERY
