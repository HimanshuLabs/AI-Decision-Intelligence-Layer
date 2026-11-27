"""Query routing models.

The router is deliberately constrained. It can choose only approved AI-Decision-Intelligence-Layer
decision-intelligence paths; it is not an open-ended tool agent.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class AllowedRoute(StrEnum):
    """Allowed decision-intelligence execution routes."""

    SQL_QUERY = "sql_query"
    VECTOR_SEARCH = "vector_search"
    ANOMALY_SEARCH = "anomaly_search"
    METRIC_SUMMARY = "metric_summary"


class RouteStatus(StrEnum):
    """Status values for a routing decision."""

    ROUTED = "routed"
    FALLBACK = "fallback"


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _validate_confidence(value: float) -> float:
    if not 0.0 <= value <= 1.0:
        raise ValueError("confidence must be between 0.0 and 1.0.")
    return value


@dataclass(frozen=True, slots=True)
class RouteTraceStep:
    """One deterministic rule evaluation recorded by the router."""

    rule_name: str
    matched: bool
    reason: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "rule_name", _require_non_empty(self.rule_name, "rule_name"))
        object.__setattr__(self, "reason", _require_non_empty(self.reason, "reason"))

    def to_dict(self) -> dict[str, Any]:
        """Return the trace step as a JSON-serializable dictionary."""
        return {
            "rule_name": self.rule_name,
            "matched": self.matched,
            "reason": self.reason,
        }


@dataclass(frozen=True, slots=True)
class QueryRouteDecision:
    """Deterministic routing decision for one user query."""

    query: str
    route: AllowedRoute
    status: RouteStatus
    confidence: float
    reason: str
    trace: tuple[RouteTraceStep, ...] = field(default_factory=tuple)
    filters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.query.strip():
            raise ValueError("query must not be empty.")
        object.__setattr__(self, "reason", _require_non_empty(self.reason, "reason"))
        object.__setattr__(self, "confidence", _validate_confidence(self.confidence))
        object.__setattr__(self, "trace", tuple(self.trace))
        object.__setattr__(self, "filters", dict(self.filters))

    @property
    def selected_tool(self) -> str:
        """Return the concrete tool name selected by this route."""
        return self.route.value

    def to_dict(self) -> dict[str, Any]:
        """Return the routing decision as a JSON-serializable dictionary."""
        return {
            "query": self.query,
            "route": self.route.value,
            "selected_tool": self.selected_tool,
            "status": self.status.value,
            "confidence": self.confidence,
            "reason": self.reason,
            "trace": [step.to_dict() for step in self.trace],
            "filters": dict(self.filters),
        }
