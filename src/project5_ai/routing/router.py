"""Rule-based query classifier for controlled Project 5 tool routing."""

from __future__ import annotations

import re
from collections.abc import Iterable

from project5_ai.routing.models import (
    AllowedRoute,
    QueryRouteDecision,
    RouteStatus,
    RouteTraceStep,
)

ANOMALY_TERMS = frozenset(
    {
        "anomaly",
        "anomalies",
        "anomaly score",
        "outlier",
        "outliers",
        "rollback",
        "ml pipeline",
        "model version",
        "isolation forest",
    }
)

METRIC_TERMS = frozenset(
    {
        "metric",
        "metrics",
        "latency",
        "p50",
        "p95",
        "p99",
        "throughput",
        "qps",
        "freshness",
        "index size",
        "dashboard",
        "prometheus",
        "grafana",
        "request count",
    }
)

SQL_TERMS = frozenset(
    {
        "sql",
        "query",
        "table",
        "warehouse",
        "mart",
        "fact",
        "dimension",
        "join",
        "group by",
        "sum",
        "count",
        "average",
        "avg",
        "total",
        "revenue",
        "sales",
        "orders",
        "customers",
        "campaign",
        "by campaign",
        "by date",
        "daily",
        "monthly",
    }
)


def normalize_query(query: str) -> str:
    """Return a lowercase, whitespace-normalized query string."""
    normalized = " ".join(query.lower().strip().split())
    if not normalized:
        raise ValueError("query must not be empty.")
    return normalized


def _term_matches(normalized_query: str, term: str) -> bool:
    if " " in term:
        return term in normalized_query
    return re.search(rf"\b{re.escape(term)}\b", normalized_query) is not None


def _matched_terms(normalized_query: str, terms: Iterable[str]) -> tuple[str, ...]:
    matches = sorted(term for term in terms if _term_matches(normalized_query, term))
    return tuple(matches)


def _trace_step(rule_name: str, matches: tuple[str, ...]) -> RouteTraceStep:
    if matches:
        return RouteTraceStep(
            rule_name=rule_name,
            matched=True,
            reason=f"Matched terms: {', '.join(matches)}.",
        )

    return RouteTraceStep(
        rule_name=rule_name,
        matched=False,
        reason="No routing terms matched.",
    )


def classify_query(query: str) -> QueryRouteDecision:
    """Classify a natural-language query into one controlled route.

    Routing order is intentionally deterministic:
    anomaly-specific routes first, then metric summaries, then structured SQL
    analytics, then vector search as the safe fallback.
    """
    normalized_query = normalize_query(query)

    anomaly_matches = _matched_terms(normalized_query, ANOMALY_TERMS)
    metric_matches = _matched_terms(normalized_query, METRIC_TERMS)
    sql_matches = _matched_terms(normalized_query, SQL_TERMS)

    trace = [
        _trace_step("anomaly_keyword_rule", anomaly_matches),
        _trace_step("metric_keyword_rule", metric_matches),
        _trace_step("sql_keyword_rule", sql_matches),
    ]

    if anomaly_matches:
        return QueryRouteDecision(
            query=query,
            route=AllowedRoute.ANOMALY_SEARCH,
            status=RouteStatus.ROUTED,
            confidence=0.95,
            reason=f"Matched anomaly routing terms: {', '.join(anomaly_matches)}.",
            trace=tuple(trace),
            filters={
                "source_project": "project4",
                "domain_tag": "anomaly_detection",
            },
        )

    if metric_matches:
        return QueryRouteDecision(
            query=query,
            route=AllowedRoute.METRIC_SUMMARY,
            status=RouteStatus.ROUTED,
            confidence=0.9,
            reason=f"Matched metric routing terms: {', '.join(metric_matches)}.",
            trace=tuple(trace),
            filters={
                "domain_tag": "operations_metrics",
            },
        )

    if sql_matches:
        return QueryRouteDecision(
            query=query,
            route=AllowedRoute.SQL_QUERY,
            status=RouteStatus.ROUTED,
            confidence=0.85,
            reason=f"Matched SQL/analytics routing terms: {', '.join(sql_matches)}.",
            trace=tuple(trace),
        )

    trace.append(
        RouteTraceStep(
            rule_name="vector_fallback_rule",
            matched=True,
            reason="No controlled structured route matched; using vector search fallback.",
        )
    )

    return QueryRouteDecision(
        query=query,
        route=AllowedRoute.VECTOR_SEARCH,
        status=RouteStatus.FALLBACK,
        confidence=0.5,
        reason="No anomaly, metric, or SQL route matched; using vector search fallback.",
        trace=tuple(trace),
    )
