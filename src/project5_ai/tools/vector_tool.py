"""Controlled vector search tool boundary.

Checkpoint 18D defines the tool contract only. It does not execute retrieval.
"""

from __future__ import annotations

from typing import Any

from project5_ai.routing.models import AllowedRoute, QueryRouteDecision

EXPECTED_ROUTE = AllowedRoute.VECTOR_SEARCH
TOOL_NAME = EXPECTED_ROUTE.value
TOOL_STATUS = "not_executed"


def execute_vector_search_tool(decision: QueryRouteDecision) -> dict[str, Any]:
    """Return a traceable non-executing vector-search tool payload."""
    _validate_route(decision)
    return {
        "tool": TOOL_NAME,
        "status": TOOL_STATUS,
        "query": decision.query,
        "route": decision.route.value,
        "reason": "Vector search execution is not implemented in this checkpoint.",
        "requires_backend": "local_vector_store",
        "filters": dict(decision.filters),
        "trace": [step.to_dict() for step in decision.trace],
    }


def _validate_route(decision: QueryRouteDecision) -> None:
    if decision.route is not EXPECTED_ROUTE:
        raise ValueError(
            f"{TOOL_NAME} tool requires route {EXPECTED_ROUTE.value}; "
            f"got {decision.route.value}."
        )
