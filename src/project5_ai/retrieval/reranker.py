"""Deterministic local reranking for retrieval candidates.

The reranker is intentionally local and heuristic-first. Cross-encoder or LLM
reranking can be added later behind a provider boundary, but tests must not
require paid APIs or cloud services.

What the rerank score is. With the reranker on, the score of a result is the
rerank score, from 0 to 1. It is relative to the other results of the same
search and is not an absolute measure of relevance: a search for something the
index does not hold still has a best result. The best result of a search always
scores at least 0.647 (0.55 of 0.85), because its retrieval score relative to
the best one is 1; so a min_score below 0.647 never removes it, whatever the
question. Whether a record may be used for an answer is decided by the
relevance gate of POST /answer, not by min_score.

With the reranker off, the score is the raw score of the search mode, and the
three modes have three different scales. Measured on 2026-11-18 over the top five
results of the labelled on-topic questions, on an earlier and smaller index: a fused rank score
in hybrid mode, 0.015 to 0.033; a cosine similarity in vector mode, 0.09 to
0.63; a keyword score with no upper bound in keyword mode, 0.0005 to 22.6.

With the default weights the score uses neither the clock nor a fixed order of
sources.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import isfinite
from typing import Any


class RerankValidationError(ValueError):
    """Raised when reranking input or configuration is invalid."""


_TOKEN_PATTERN = re.compile(r"[a-z0-9_]+")
_ROUTE_METADATA_FIELDS = frozenset(
    {
        "source_project",
        "source_system",
        "source_entity",
        "source_record_id",
        "domain_tag",
        "pipeline_run_id",
        "security_classification",
    }
)

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "by",
        "for",
        "from",
        "in",
        "is",
        "of",
        "on",
        "or",
        "show",
        "the",
        "to",
        "was",
        "what",
        "why",
        "with",
    }
)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise RerankValidationError(f"{field_name} must not be empty.")
    return normalized


def _require_finite_score(value: float, field_name: str) -> float:
    score = float(value)
    if not isfinite(score):
        raise RerankValidationError(f"{field_name} must be finite.")
    return score


def _require_probability(value: float, field_name: str) -> float:
    score = _require_finite_score(value, field_name)
    if score < 0.0 or score > 1.0:
        raise RerankValidationError(f"{field_name} must be between 0 and 1.")
    return score


def _require_timezone_aware(value: datetime, field_name: str) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise RerankValidationError(f"{field_name} must be timezone-aware.")
    return value


def _clamp_probability(value: float) -> float:
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return value


def tokenize_rerank_text(value: str) -> tuple[str, ...]:
    """Tokenize text for deterministic keyword-overlap reranking."""
    tokens = _TOKEN_PATTERN.findall(value.lower())
    return tuple(token for token in tokens if token not in _STOPWORDS)


def keyword_overlap_score(query: str, text: str) -> tuple[float, tuple[str, ...]]:
    """Return query-token coverage and matched keywords."""
    query_tokens = set(tokenize_rerank_text(query))
    if not query_tokens:
        return 0.0, ()

    text_tokens = set(tokenize_rerank_text(text))
    matched = tuple(sorted(query_tokens & text_tokens))
    return len(matched) / len(query_tokens), matched


def _metadata_text(metadata: Mapping[str, Any]) -> str:
    values: list[str] = []
    for key, value in metadata.items():
        key_text = str(key)
        if key_text not in _ROUTE_METADATA_FIELDS:
            continue

        values.append(key_text)
        values.append(str(value))

    return " ".join(values).lower()


def _parse_timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str):
        normalized = value.strip()
        if not normalized:
            return None
        if normalized.endswith("Z"):
            normalized = f"{normalized[:-1]}+00:00"
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    else:
        return None

    if parsed.tzinfo is None or parsed.utcoffset() is None:
        return None

    return parsed.astimezone(UTC)


@dataclass(frozen=True, slots=True)
class RerankCandidate:
    """Candidate document returned by vector, keyword, or hybrid retrieval."""

    document_id: str
    text: str
    score: float
    metadata: Mapping[str, Any] = field(default_factory=dict)
    original_rank: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "score", _require_finite_score(self.score, "score"))
        object.__setattr__(self, "metadata", dict(self.metadata))

        if self.original_rank is not None and self.original_rank <= 0:
            raise RerankValidationError("original_rank must be positive.")


@dataclass(frozen=True, slots=True)
class RerankWeights:
    """Weights used by the heuristic reranking formula.

    Freshness and source priority have no weight by default. Freshness is the
    age of a record measured against the clock, so the same search would rank
    differently on another day. Source priority is a fixed order of sources,
    which says nothing about a question. Both can still be given a weight by
    whoever builds a configuration by hand.
    """

    similarity: float = 0.55
    keyword_overlap: float = 0.20
    freshness: float = 0.0
    route_match: float = 0.10
    source_priority: float = 0.0

    def __post_init__(self) -> None:
        weights = (
            self.similarity,
            self.keyword_overlap,
            self.freshness,
            self.route_match,
            self.source_priority,
        )
        if any(not isfinite(float(weight)) or float(weight) < 0.0 for weight in weights):
            raise RerankValidationError("rerank weights must be finite and non-negative.")

        if sum(float(weight) for weight in weights) <= 0.0:
            raise RerankValidationError("at least one rerank weight must be positive.")

    def normalized(self) -> RerankWeights:
        """Return weights normalized to sum to 1."""
        total = (
            self.similarity
            + self.keyword_overlap
            + self.freshness
            + self.route_match
            + self.source_priority
        )
        return RerankWeights(
            similarity=self.similarity / total,
            keyword_overlap=self.keyword_overlap / total,
            freshness=self.freshness / total,
            route_match=self.route_match / total,
            source_priority=self.source_priority / total,
        )

    def to_dict(self) -> dict[str, float]:
        """Return weights as a JSON-serializable dictionary."""
        return {
            "similarity": self.similarity,
            "keyword_overlap": self.keyword_overlap,
            "freshness": self.freshness,
            "route_match": self.route_match,
            "source_priority": self.source_priority,
        }


@dataclass(frozen=True, slots=True)
class RerankingConfig:
    """Configuration for deterministic heuristic reranking."""

    weights: RerankWeights = field(default_factory=RerankWeights)
    freshness_window_days: float = 30.0
    source_priorities: Mapping[str, float] = field(
        default_factory=lambda: {
            "project4": 1.0,
            "project3": 0.9,
            "project2": 0.8,
            "project1": 0.7,
        }
    )
    default_source_priority: float = 0.5

    def __post_init__(self) -> None:
        if not isfinite(float(self.freshness_window_days)) or self.freshness_window_days <= 0:
            raise RerankValidationError("freshness_window_days must be positive.")

        object.__setattr__(
            self,
            "default_source_priority",
            _require_probability(
                self.default_source_priority,
                "default_source_priority",
            ),
        )

        normalized_priorities: dict[str, float] = {}
        for source, priority in self.source_priorities.items():
            source_key = _require_non_empty(str(source), "source_priority key").lower()
            normalized_priorities[source_key] = _require_probability(
                priority,
                f"source_priority[{source}]",
            )

        object.__setattr__(self, "source_priorities", normalized_priorities)


@dataclass(frozen=True, slots=True)
class RerankingExplanation:
    """Human-readable scoring explanation for a reranked candidate."""

    similarity_score: float
    keyword_overlap_score: float
    freshness_score: float
    route_match_score: float
    source_priority_score: float
    matched_keywords: tuple[str, ...]
    weights: Mapping[str, float]

    def to_dict(self) -> dict[str, Any]:
        """Return the explanation as a JSON-serializable dictionary."""
        return {
            "similarity_score": self.similarity_score,
            "keyword_overlap_score": self.keyword_overlap_score,
            "freshness_score": self.freshness_score,
            "route_match_score": self.route_match_score,
            "source_priority_score": self.source_priority_score,
            "matched_keywords": list(self.matched_keywords),
            "weights": dict(self.weights),
        }


@dataclass(frozen=True, slots=True)
class RerankedResult:
    """Candidate plus final rerank score and explanation."""

    candidate: RerankCandidate
    original_score: float
    rerank_score: float
    rerank_rank: int
    explanation: RerankingExplanation

    def to_dict(self) -> dict[str, Any]:
        """Return result as a JSON-serializable dictionary."""
        return {
            "document_id": self.candidate.document_id,
            "text": self.candidate.text,
            "metadata": dict(self.candidate.metadata),
            "original_score": self.original_score,
            "rerank_score": self.rerank_score,
            "rerank_rank": self.rerank_rank,
            "explanation": self.explanation.to_dict(),
        }


def metadata_freshness_score(
    metadata: Mapping[str, Any],
    *,
    now: datetime,
    freshness_window_days: float,
) -> float:
    """Score event/ingestion timestamp freshness within the configured window."""
    _require_timezone_aware(now, "now")

    timestamp = _parse_timestamp(metadata.get("event_timestamp"))
    if timestamp is None:
        timestamp = _parse_timestamp(metadata.get("ingestion_timestamp"))

    if timestamp is None:
        return 0.0

    age_seconds = max(0.0, (now.astimezone(UTC) - timestamp).total_seconds())
    age_days = age_seconds / 86_400
    return _clamp_probability(1.0 - (age_days / freshness_window_days))


def route_match_score(route: str | None, candidate: RerankCandidate) -> float:
    """Score whether candidate metadata looks aligned with the selected route."""
    if route is None:
        return 0.0

    route_key = str(route).strip().lower()
    if not route_key:
        return 0.0

    haystack = f"{candidate.text.lower()} {_metadata_text(candidate.metadata)}"
    route_hints = {
        "anomaly_search": ("anomaly", "anomalies", "drift", "model", "project4", "ml"),
        "metric_summary": ("metric", "metrics", "latency", "p95", "grafana", "prometheus"),
        "sql_query": ("warehouse", "fact", "dim", "mart", "order", "revenue", "campaign"),
        "vector_search": ("document", "chunk", "similar", "semantic", "behavior", "pattern"),
    }

    hints = route_hints.get(route_key, ())
    if not hints:
        return 0.0

    matches = sum(1 for hint in hints if hint in haystack)
    return _clamp_probability(matches / 2.0)


def source_priority_score(
    metadata: Mapping[str, Any],
    *,
    config: RerankingConfig,
) -> float:
    """Score source priority from source_project metadata."""
    source_project = str(metadata.get("source_project", "")).strip().lower()
    if not source_project:
        return config.default_source_priority

    return config.source_priorities.get(source_project, config.default_source_priority)


def relative_similarity(score: float, best_score: float) -> float:
    """Return a retrieval score as a share of the best score in the same list, 0 to 1.

    The three search modes score on different scales: a fused rank score is at
    most about 0.03, a cosine similarity is between -1 and 1, and a keyword
    score has no upper bound. Divided by the best score of its own list, each
    of them says the same thing: how close this candidate is to the best one.
    A list whose best score is not positive carries no such information, and
    every candidate gets 0.
    """
    if best_score <= 0.0:
        return 0.0
    return _clamp_probability(score / best_score)


class HeuristicReranker:
    """Deterministic local reranker for retrieval candidates.

    The rerank score of a candidate is a weighted sum of three parts, each from
    0 to 1: its retrieval score relative to the best candidate, the share of
    the question's words it contains, and whether it fits the route of the
    question. The route comes from the words of the question. With the default
    weights the score does not depend on the clock or on which source a record
    comes from.
    """

    def __init__(self, config: RerankingConfig | None = None) -> None:
        self.config = config or RerankingConfig()

    def rerank(
        self,
        *,
        query: str,
        candidates: Sequence[RerankCandidate],
        route: str | None = None,
        top_k: int | None = None,
        now: datetime | None = None,
    ) -> list[RerankedResult]:
        """Return candidates sorted by deterministic heuristic rerank score."""
        query_text = _require_non_empty(query, "query")

        if top_k is not None and top_k <= 0:
            raise RerankValidationError("top_k must be positive.")

        weights = self.config.weights.normalized()

        # The clock is read only when freshness has a weight, which by default
        # it has not. A time that the caller gives is still checked.
        if now is not None:
            _require_timezone_aware(now, "now")
        effective_now = now
        if weights.freshness > 0.0 and effective_now is None:
            effective_now = datetime.now(UTC)

        scored_results: list[RerankedResult] = []
        best_score = max((candidate.score for candidate in candidates), default=0.0)

        for candidate in candidates:
            similarity = relative_similarity(candidate.score, best_score)
            keyword_score, matched_keywords = keyword_overlap_score(
                query_text,
                candidate.text,
            )
            # A part with no weight is not computed. For freshness that also
            # keeps the clock out of the result.
            freshness = (
                metadata_freshness_score(
                    candidate.metadata,
                    now=effective_now,
                    freshness_window_days=self.config.freshness_window_days,
                )
                if weights.freshness > 0.0
                else 0.0
            )
            route_score = route_match_score(route, candidate)
            priority = (
                source_priority_score(candidate.metadata, config=self.config)
                if weights.source_priority > 0.0
                else 0.0
            )

            rerank_score = (
                (weights.similarity * similarity)
                + (weights.keyword_overlap * keyword_score)
                + (weights.freshness * freshness)
                + (weights.route_match * route_score)
                + (weights.source_priority * priority)
            )

            explanation = RerankingExplanation(
                similarity_score=similarity,
                keyword_overlap_score=keyword_score,
                freshness_score=freshness,
                route_match_score=route_score,
                source_priority_score=priority,
                matched_keywords=matched_keywords,
                weights=weights.to_dict(),
            )

            scored_results.append(
                RerankedResult(
                    candidate=candidate,
                    original_score=candidate.score,
                    rerank_score=rerank_score,
                    rerank_rank=0,
                    explanation=explanation,
                )
            )

        scored_results.sort(
            key=lambda result: (
                -result.rerank_score,
                -result.original_score,
                -result.explanation.keyword_overlap_score,
                -result.explanation.source_priority_score,
                result.candidate.document_id,
            )
        )

        limit = top_k or len(scored_results)
        return [
            RerankedResult(
                candidate=result.candidate,
                original_score=result.original_score,
                rerank_score=result.rerank_score,
                rerank_rank=index,
                explanation=result.explanation,
            )
            for index, result in enumerate(scored_results[:limit], start=1)
        ]


def rerank_candidates(
    *,
    query: str,
    candidates: Sequence[RerankCandidate],
    route: str | None = None,
    top_k: int | None = None,
    now: datetime | None = None,
    config: RerankingConfig | None = None,
) -> list[RerankedResult]:
    """Convenience wrapper around the deterministic heuristic reranker."""
    return HeuristicReranker(config=config).rerank(
        query=query,
        candidates=candidates,
        route=route,
        top_k=top_k,
        now=now,
    )
