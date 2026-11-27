"""Tests for public reranker exports."""

from __future__ import annotations

from datetime import UTC, datetime

from project5_ai.retrieval import (
    HeuristicReranker,
    RerankCandidate,
    RerankingConfig,
    rerank_candidates,
)


def test_reranker_is_exported_from_retrieval_package() -> None:
    candidate = RerankCandidate(
        document_id="candidate_001",
        text="ML-Pipeline-Anomaly-Detection anomaly evidence for revenue change.",
        score=0.7,
        metadata={
            "source_project": "project4",
            "event_timestamp": "2026-06-18T09:00:00+00:00",
        },
    )

    results = rerank_candidates(
        query="revenue anomaly",
        candidates=[candidate],
        route="anomaly_search",
        now=datetime(2026, 6, 18, 10, 0, tzinfo=UTC),
    )

    assert isinstance(HeuristicReranker(config=RerankingConfig()), HeuristicReranker)
    assert results[0].candidate.document_id == "candidate_001"
    assert results[0].rerank_rank == 1
    assert results[0].explanation.route_match_score == 1.0
