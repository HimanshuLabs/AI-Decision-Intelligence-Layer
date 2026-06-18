"""Controlled metric summary tool boundary.

Checkpoint 18D defines the tool contract only. It does not query metrics stores.
"""

from __future__ import annotations

from typing import Any

from project5_ai.routing.models import AllowedRoute, QueryRouteDecision

EXPECTED_ROUTE = AllowedRoute.METRIC_SUMMARY
TOOL_NAME = EXPECTED_ROUTE.value
TOOL_STATUS = "not_executed"


def execute_metric_summary_tool(decision: QueryRouteDecision) -> dict[str, Any]:
    """Return a traceable non-executing metric-summary tool payload."""
    _validate_route(decision)
    return {
        "tool": TOOL_NAME,
        "status": TOOL_STATUS,
        "query": decision.query,
        "route": decision.route.value,
        "reason": "Metric summary execution is not implemented in this checkpoint.",
        "requires_backend": "metrics_store_or_observability_backend",
        "filters": dict(decision.filters),
        "trace": [step.to_dict() for step in decision.trace],
    }


def _validate_route(decision: QueryRouteDecision) -> None:
    if decision.route is not EXPECTED_ROUTE:
        raise ValueError(
            f"{TOOL_NAME} tool requires route {EXPECTED_ROUTE.value}; "
            f"got {decision.route.value}."
        )
