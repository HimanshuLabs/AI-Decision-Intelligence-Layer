"""Server-side relevance gate for answer generation.

A retrieved result is usable evidence for an answer only when its final score
is a positive, finite number and its query term coverage reaches the floor.
The coverage is computed by the search script from corpus statistics; see
project5_ai.retrieval.coverage. A result without a coverage value is never
usable.

The gate applies to POST /answer only. A request cannot lower it or switch it
off. It does not change ranking.

What the gate still lets through: a question whose distinctive words happen to
be in a record, whatever the question is about, and a question made only of
words that are in nearly every record. The grounding validator is the second
line of defence.

What the gate wrongly refuses: an on-topic question that uses words the
records do not use (a synonym, another inflection than a plural), because its
distinctive words are then missing from every record.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from project5_ai.api.schemas import RetrievedDocument, RetrieveResponse

BELOW_RELEVANCE_FLOOR_REASON = "below_relevance_floor"
DEFAULT_MIN_QUERY_TERM_COVERAGE = 0.4


def has_usable_score(document: RetrievedDocument) -> bool:
    """Return whether the final score of a result is a positive, finite number."""
    score = document.rerank_score if document.rerank_score is not None else document.score
    return math.isfinite(score) and score > 0


@dataclass(frozen=True, slots=True)
class RelevanceGate:
    """Settings of the relevance gate.

    The floor must be greater than 0 and at most 1, so the gate can be made
    stricter or looser but never switched off.
    """

    min_query_term_coverage: float = DEFAULT_MIN_QUERY_TERM_COVERAGE

    def __post_init__(self) -> None:
        value = self.min_query_term_coverage
        valid_type = isinstance(value, int | float) and not isinstance(value, bool)
        if not valid_type or not math.isfinite(value) or not 0.0 < value <= 1.0:
            raise ValueError("min_query_term_coverage must be greater than 0 and at most 1.")

    def is_usable(self, document: RetrievedDocument) -> bool:
        """Return whether the coverage of a result reaches the floor."""
        coverage = document.query_term_coverage
        return coverage is not None and coverage >= self.min_query_term_coverage


DEFAULT_RELEVANCE_GATE = RelevanceGate()


@dataclass(frozen=True, slots=True)
class GateSummary:
    """What the gate did with the retrieved results of one request."""

    retrieved: int
    usable: int
    dropped_below_floor: int
    dropped_non_positive_score: int

    @property
    def nothing_usable(self) -> bool:
        """Return whether results were retrieved and none of them is usable."""
        return self.retrieved > 0 and self.usable == 0

    def to_metadata(self) -> dict[str, int]:
        """Return the counts for answer metadata. They carry no text."""
        return {
            "retrieved": self.retrieved,
            "usable": self.usable,
            "dropped_below_floor": self.dropped_below_floor,
            "dropped_non_positive_score": self.dropped_non_positive_score,
        }


def apply_relevance_gate(
    *,
    response: RetrieveResponse,
    gate: RelevanceGate = DEFAULT_RELEVANCE_GATE,
) -> tuple[RetrieveResponse, GateSummary]:
    """Keep the results that are usable evidence, in their retrieved order.

    A result with a non-positive or non-finite final score is dropped first,
    whatever its coverage. The returned response holds only the kept results,
    so a citation label [n] assigned afterwards always points at result n of
    that response.
    """
    usable: list[RetrievedDocument] = []
    below_floor = 0
    non_positive = 0

    for document in response.results:
        if not has_usable_score(document):
            non_positive += 1
        elif not gate.is_usable(document):
            below_floor += 1
        else:
            usable.append(document)

    summary = GateSummary(
        retrieved=len(response.results),
        usable=len(usable),
        dropped_below_floor=below_floor,
        dropped_non_positive_score=non_positive,
    )

    debug_trace = response.debug_trace
    if debug_trace is not None:
        debug_trace.details["relevance_gate"] = summary.to_metadata()

    gated_response = RetrieveResponse(
        status="ok" if usable else "empty",
        query=response.query,
        request_id=response.request_id,
        trace_id=response.trace_id,
        total_results=len(usable),
        results=usable,
        debug_trace=debug_trace,
    )
    return gated_response, summary
