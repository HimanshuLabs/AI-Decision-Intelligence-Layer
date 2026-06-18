"""Hybrid keyword + vector retrieval rank fusion.

This module fuses sparse keyword candidates with dense vector candidates.
It does not embed queries, read indexes, or call an LLM. It only merges already
retrieved candidates into one traceable ranking.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class HybridSearchValidationError(ValueError):
    """Raised when hybrid retrieval inputs are invalid."""


class RetrievalChannel(StrEnum):
    """Supported retrieval channels for hybrid fusion."""

    VECTOR = "vector"
    KEYWORD = "keyword"


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise HybridSearchValidationError(f"{field_name} must not be empty.")
    return normalized


def _require_positive_int(value: int, field_name: str) -> int:
    if value <= 0:
        raise HybridSearchValidationError(f"{field_name} must be greater than zero.")
    return value


def _require_non_negative_float(value: float, field_name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized):
        raise HybridSearchValidationError(f"{field_name} must be finite.")
    if normalized < 0:
        raise HybridSearchValidationError(f"{field_name} must not be negative.")
    return normalized


def _require_finite_score(value: float, field_name: str) -> float:
    normalized = float(value)
    if not math.isfinite(normalized):
        raise HybridSearchValidationError(f"{field_name} must be finite.")
    return normalized


def _normalize_mapping(value: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    try:
        return dict(value)
    except Exception as exc:
        raise HybridSearchValidationError(f"{field_name} must be a mapping.") from exc


def _normalize_channel(value: RetrievalChannel | str) -> RetrievalChannel:
    if isinstance(value, RetrievalChannel):
        return value

    normalized = value.strip().lower()
    try:
        return RetrievalChannel(normalized)
    except ValueError as exc:
        allowed = ", ".join(channel.value for channel in RetrievalChannel)
        raise HybridSearchValidationError(
            f"channel must be one of: {allowed}."
        ) from exc


@dataclass(frozen=True, slots=True)
class HybridFusionConfig:
    """Configuration for hybrid rank fusion."""

    top_k: int = 10
    rrf_k: int = 60
    vector_weight: float = 1.0
    keyword_weight: float = 1.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "top_k", _require_positive_int(self.top_k, "top_k"))
        object.__setattr__(self, "rrf_k", _require_positive_int(self.rrf_k, "rrf_k"))
        object.__setattr__(
            self,
            "vector_weight",
            _require_non_negative_float(self.vector_weight, "vector_weight"),
        )
        object.__setattr__(
            self,
            "keyword_weight",
            _require_non_negative_float(self.keyword_weight, "keyword_weight"),
        )

        if self.vector_weight == 0 and self.keyword_weight == 0:
            raise HybridSearchValidationError(
                "at least one retrieval channel weight must be greater than zero."
            )

    def weight_for_channel(self, channel: RetrievalChannel) -> float:
        """Return configured fusion weight for a retrieval channel."""
        if channel is RetrievalChannel.VECTOR:
            return self.vector_weight
        if channel is RetrievalChannel.KEYWORD:
            return self.keyword_weight
        raise HybridSearchValidationError(f"unsupported retrieval channel: {channel}")


@dataclass(frozen=True, slots=True)
class HybridSearchCandidate:
    """Candidate returned by one retrieval channel before fusion."""

    document_id: str
    score: float
    text: str
    metadata: Mapping[str, Any]
    rank: int
    channel: RetrievalChannel | str
    score_details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "score", _require_finite_score(self.score, "score"))
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "rank", _require_positive_int(self.rank, "rank"))
        object.__setattr__(self, "channel", _normalize_channel(self.channel))
        object.__setattr__(
            self,
            "metadata",
            _normalize_mapping(self.metadata, "metadata"),
        )
        object.__setattr__(
            self,
            "score_details",
            _normalize_mapping(self.score_details, "score_details"),
        )


@dataclass(frozen=True, slots=True)
class HybridSearchResult:
    """Single fused hybrid search result."""

    document_id: str
    fused_score: float
    text: str
    metadata: Mapping[str, Any]
    rank: int
    matched_channels: Sequence[RetrievalChannel]
    vector_score: float | None = None
    keyword_score: float | None = None
    vector_rank: int | None = None
    keyword_rank: int | None = None
    score_details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(
            self,
            "fused_score",
            _require_non_negative_float(self.fused_score, "fused_score"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "rank", _require_positive_int(self.rank, "rank"))
        object.__setattr__(
            self,
            "metadata",
            _normalize_mapping(self.metadata, "metadata"),
        )
        object.__setattr__(
            self,
            "score_details",
            _normalize_mapping(self.score_details, "score_details"),
        )

        channels = tuple(self.matched_channels)
        if not channels:
            raise HybridSearchValidationError("matched_channels must not be empty.")

        normalized_channels = tuple(_normalize_channel(channel) for channel in channels)
        object.__setattr__(self, "matched_channels", normalized_channels)

        if self.vector_score is not None:
            object.__setattr__(
                self,
                "vector_score",
                _require_finite_score(self.vector_score, "vector_score"),
            )
        if self.keyword_score is not None:
            object.__setattr__(
                self,
                "keyword_score",
                _require_finite_score(self.keyword_score, "keyword_score"),
            )
        if self.vector_rank is not None:
            object.__setattr__(
                self,
                "vector_rank",
                _require_positive_int(self.vector_rank, "vector_rank"),
            )
        if self.keyword_rank is not None:
            object.__setattr__(
                self,
                "keyword_rank",
                _require_positive_int(self.keyword_rank, "keyword_rank"),
            )

    def to_dict(self) -> dict[str, Any]:
        """Return fused result as a JSON-serializable dictionary."""
        return {
            "document_id": self.document_id,
            "rank": self.rank,
            "fused_score": self.fused_score,
            "text": self.text,
            "metadata": dict(self.metadata),
            "matched_channels": [channel.value for channel in self.matched_channels],
            "vector_score": self.vector_score,
            "keyword_score": self.keyword_score,
            "vector_rank": self.vector_rank,
            "keyword_rank": self.keyword_rank,
            "score_details": dict(self.score_details),
        }


def reciprocal_rank_fusion_score(
    *,
    rank: int,
    rrf_k: int,
    weight: float,
) -> float:
    """Return weighted reciprocal-rank-fusion contribution."""
    _require_positive_int(rank, "rank")
    _require_positive_int(rrf_k, "rrf_k")
    _require_non_negative_float(weight, "weight")
    return weight / (rrf_k + rank)


def fuse_hybrid_results(
    *,
    vector_candidates: Sequence[HybridSearchCandidate],
    keyword_candidates: Sequence[HybridSearchCandidate],
    config: HybridFusionConfig | None = None,
) -> list[HybridSearchResult]:
    """Fuse vector and keyword candidates with reciprocal-rank fusion."""
    fusion_config = config or HybridFusionConfig()
    candidates = [
        *_require_channel_candidates(
            vector_candidates,
            expected_channel=RetrievalChannel.VECTOR,
        ),
        *_require_channel_candidates(
            keyword_candidates,
            expected_channel=RetrievalChannel.KEYWORD,
        ),
    ]

    accumulators: dict[str, dict[str, Any]] = {}

    for candidate in candidates:
        weight = fusion_config.weight_for_channel(candidate.channel)
        if weight == 0:
            continue

        contribution = reciprocal_rank_fusion_score(
            rank=candidate.rank,
            rrf_k=fusion_config.rrf_k,
            weight=weight,
        )
        state = accumulators.setdefault(
            candidate.document_id,
            {
                "document_id": candidate.document_id,
                "fused_score": 0.0,
                "text": candidate.text,
                "metadata": dict(candidate.metadata),
                "best_rank": candidate.rank,
                "matched_channels": set(),
                "scores": {},
                "ranks": {},
                "score_details": {},
            },
        )

        if candidate.rank < state["best_rank"]:
            state["text"] = candidate.text
            state["metadata"] = dict(candidate.metadata)
            state["best_rank"] = candidate.rank

        state["fused_score"] += contribution
        state["matched_channels"].add(candidate.channel)
        state["scores"][candidate.channel.value] = candidate.score
        state["ranks"][candidate.channel.value] = candidate.rank
        state["score_details"][candidate.channel.value] = {
            "raw_score": candidate.score,
            "rank": candidate.rank,
            "rrf_contribution": round(contribution, 12),
            **dict(candidate.score_details),
        }

    ranked_states = sorted(
        accumulators.values(),
        key=lambda state: (
            -float(state["fused_score"]),
            int(state["best_rank"]),
            str(state["document_id"]),
        ),
    )[: fusion_config.top_k]

    results: list[HybridSearchResult] = []
    for rank, state in enumerate(ranked_states, start=1):
        scores = state["scores"]
        ranks = state["ranks"]
        matched_channels = tuple(
            sorted(
                state["matched_channels"],
                key=lambda channel: channel.value,
            )
        )

        results.append(
            HybridSearchResult(
                document_id=str(state["document_id"]),
                fused_score=round(float(state["fused_score"]), 12),
                text=str(state["text"]),
                metadata=state["metadata"],
                rank=rank,
                matched_channels=matched_channels,
                vector_score=scores.get(RetrievalChannel.VECTOR.value),
                keyword_score=scores.get(RetrievalChannel.KEYWORD.value),
                vector_rank=ranks.get(RetrievalChannel.VECTOR.value),
                keyword_rank=ranks.get(RetrievalChannel.KEYWORD.value),
                score_details=state["score_details"],
            )
        )

    return results


def _require_channel_candidates(
    candidates: Sequence[HybridSearchCandidate],
    *,
    expected_channel: RetrievalChannel,
) -> tuple[HybridSearchCandidate, ...]:
    validated: list[HybridSearchCandidate] = []

    for candidate in candidates:
        if candidate.channel is not expected_channel:
            raise HybridSearchValidationError(
                f"{expected_channel.value}_candidates must only contain "
                f"{expected_channel.value} channel candidates."
            )
        validated.append(candidate)

    return tuple(validated)
