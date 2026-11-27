"""Tests for deterministic heuristic retrieval reranking."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import UTC, datetime, timedelta
from math import nan

import pytest

from project5_ai.retrieval.reranker import (
    HeuristicReranker,
    RerankCandidate,
    RerankingConfig,
    RerankValidationError,
    RerankWeights,
    keyword_overlap_score,
    metadata_freshness_score,
    relative_similarity,
    rerank_candidates,
    route_match_score,
    source_priority_score,
    tokenize_rerank_text,
)

NOW = datetime(2026, 6, 18, 10, 0, tzinfo=UTC)


def build_candidate(
    *,
    document_id: str,
    text: str,
    score: float,
    source_project: str,
    domain_tag: str,
    event_timestamp: datetime,
    source_entity: str = "retrieval_records",
) -> RerankCandidate:
    return RerankCandidate(
        document_id=document_id,
        text=text,
        score=score,
        metadata={
            "source_project": source_project,
            "source_system": "local_test",
            "source_entity": source_entity,
            "source_record_id": document_id,
            "domain_tag": domain_tag,
            "schema_version": "schema_v001",
            "event_timestamp": event_timestamp.isoformat(),
            "ingestion_timestamp": event_timestamp.isoformat(),
        },
    )


def test_tokenize_rerank_text_removes_stopwords_and_preserves_ids() -> None:
    assert tokenize_rerank_text("Show revenue for SKU_001 in Project4") == (
        "revenue",
        "sku_001",
        "project4",
    )


def test_keyword_overlap_score_returns_query_coverage_and_matches() -> None:
    score, matched = keyword_overlap_score(
        "revenue anomaly campaign change",
        "ML-Pipeline-Anomaly-Detection anomaly detector found revenue change after campaign shift.",
    )

    assert score == 1.0
    assert matched == ("anomaly", "campaign", "change", "revenue")


def test_heuristic_reranker_promotes_route_and_keyword_match() -> None:
    anomaly_candidate = build_candidate(
        document_id="project4_anomaly_001",
        text=(
            "ML-Pipeline-Anomaly-Detection anomaly detector flagged revenue change after campaign "
            "rollout."
        ),
        score=0.62,
        source_project="project4",
        domain_tag="anomaly_detection",
        source_entity="model_anomalies",
        event_timestamp=NOW - timedelta(days=1),
    )
    generic_candidate = build_candidate(
        document_id="project2_campaign_001",
        text="Batch-Lakehouse-Marketing-Analytics campaign table contains historical budget rows.",
        score=0.90,
        source_project="project2",
        domain_tag="marketing",
        source_entity="campaign_mart",
        event_timestamp=NOW - timedelta(days=20),
    )

    results = rerank_candidates(
        query="revenue anomaly caused by campaign change",
        candidates=[generic_candidate, anomaly_candidate],
        route="anomaly_search",
        now=NOW,
    )

    assert [result.candidate.document_id for result in results] == [
        "project4_anomaly_001",
        "project2_campaign_001",
    ]
    assert results[0].rerank_rank == 1
    assert results[0].original_score == 0.62
    assert results[0].rerank_score > results[1].rerank_score
    assert results[0].explanation.keyword_overlap_score > 0.0
    assert results[0].explanation.route_match_score == 1.0
    assert results[0].explanation.source_priority_score == 0.0
    assert results[0].explanation.freshness_score == 0.0
    assert "anomaly" in results[0].explanation.matched_keywords


def test_heuristic_reranker_returns_top_k_with_explanation_payloads() -> None:
    first = build_candidate(
        document_id="project1_event_001",
        text="Real-time-personalization-pipeline streaming event showed product_view for sku_001.",
        score=0.70,
        source_project="project1",
        domain_tag="streaming_events",
        source_entity="user_events",
        event_timestamp=NOW,
    )
    second = build_candidate(
        document_id="project4_metric_001",
        text="ML-Pipeline-Anomaly-Detection latency metric showed p95 model inference increase.",
        score=0.69,
        source_project="project4",
        domain_tag="model_metrics",
        source_entity="latency_metrics",
        event_timestamp=NOW,
    )

    results = HeuristicReranker().rerank(
        query="latency metric p95",
        candidates=[first, second],
        route="metric_summary",
        top_k=1,
        now=NOW,
    )

    assert len(results) == 1
    payload = results[0].to_dict()

    assert payload["document_id"] == "project4_metric_001"
    assert payload["rerank_rank"] == 1
    assert payload["original_score"] == 0.69
    assert payload["rerank_score"] == results[0].rerank_score
    assert payload["explanation"]["route_match_score"] == 1.0
    assert payload["explanation"]["matched_keywords"] == ["latency", "metric", "p95"]


def equal_candidates_from_two_sources() -> list[RerankCandidate]:
    return [
        build_candidate(
            document_id="project1_same",
            text="same evidence text revenue anomaly",
            score=0.80,
            source_project="project1",
            domain_tag="events",
            event_timestamp=NOW,
        ),
        build_candidate(
            document_id="project4_same",
            text="same evidence text revenue anomaly",
            score=0.80,
            source_project="project4",
            domain_tag="anomalies",
            event_timestamp=NOW - timedelta(days=29),
        ),
    ]


def test_the_source_and_the_age_of_a_record_do_not_decide_between_equal_candidates() -> None:
    results = rerank_candidates(
        query="revenue anomaly",
        candidates=equal_candidates_from_two_sources(),
        route=None,
        now=NOW,
    )
    a_year_later = rerank_candidates(
        query="revenue anomaly",
        candidates=equal_candidates_from_two_sources(),
        route=None,
        now=NOW + timedelta(days=365),
    )

    assert RerankWeights() == RerankWeights(
        similarity=0.55,
        keyword_overlap=0.20,
        freshness=0.0,
        route_match=0.10,
        source_priority=0.0,
    )
    assert results[0].rerank_score == results[1].rerank_score
    assert [result.candidate.document_id for result in results] == [
        "project1_same",
        "project4_same",
    ]
    assert [result.explanation.source_priority_score for result in results] == [0.0, 0.0]
    assert [result.explanation.freshness_score for result in results] == [0.0, 0.0]
    assert [result.to_dict() for result in results] == [
        result.to_dict() for result in a_year_later
    ]


def test_source_priority_still_works_for_a_configuration_that_gives_it_a_weight() -> None:
    results = rerank_candidates(
        query="revenue anomaly",
        candidates=equal_candidates_from_two_sources(),
        route=None,
        now=NOW,
        config=RerankingConfig(weights=RerankWeights(source_priority=0.05)),
    )

    assert results[0].candidate.document_id == "project4_same"
    assert results[0].explanation.source_priority_score == 1.0
    assert results[1].explanation.source_priority_score == 0.7


@pytest.mark.parametrize(
    ("scores", "expected"),
    (
        ((0.0328, 0.0164, 0.0161), (1.0, 0.5, 0.490854)),
        ((0.60, 0.30, -0.20), (1.0, 0.5, 0.0)),
        ((22.5, 4.5, 0.9), (1.0, 0.2, 0.04)),
        ((0.0, -0.4), (0.0, 0.0)),
    ),
)
def test_the_retrieval_score_counts_as_a_share_of_the_best_one_on_every_scale(
    scores: tuple[float, ...],
    expected: tuple[float, ...],
) -> None:
    best = max(scores)

    assert tuple(round(relative_similarity(score, best), 6) for score in scores) == expected


def test_candidates_that_differ_only_in_retrieval_rank_keep_their_retrieval_order() -> None:
    fused_scores = (0.032787, 0.016393, 0.016129, 0.015873, 0.015625)
    candidates = [
        build_candidate(
            document_id=f"record_{position}",
            text="same evidence text revenue anomaly",
            score=score,
            source_project="project4" if position % 2 else "project1",
            domain_tag="any",
            event_timestamp=NOW - timedelta(days=position),
        )
        for position, score in enumerate(fused_scores, start=1)
    ]

    results = rerank_candidates(
        query="revenue anomaly",
        candidates=list(reversed(candidates)),
        route=None,
        now=NOW,
    )

    assert [result.candidate.document_id for result in results] == [
        "record_1",
        "record_2",
        "record_3",
        "record_4",
        "record_5",
    ]
    assert results[0].explanation.similarity_score == 1.0
    assert results[1].explanation.similarity_score == pytest.approx(0.5, abs=1e-4)


def test_metadata_freshness_score_uses_event_timestamp_window() -> None:
    fresh_metadata = {"event_timestamp": (NOW - timedelta(days=3)).isoformat()}
    stale_metadata = {"event_timestamp": (NOW - timedelta(days=40)).isoformat()}
    invalid_metadata = {"event_timestamp": "not-a-timestamp"}

    assert metadata_freshness_score(
        fresh_metadata,
        now=NOW,
        freshness_window_days=30,
    ) == pytest.approx(0.9)
    assert metadata_freshness_score(
        stale_metadata,
        now=NOW,
        freshness_window_days=30,
    ) == 0.0
    assert metadata_freshness_score(
        invalid_metadata,
        now=NOW,
        freshness_window_days=30,
    ) == 0.0


def test_source_priority_uses_default_for_unknown_source() -> None:
    config = RerankingConfig(default_source_priority=0.25)

    assert source_priority_score({"source_project": "project4"}, config=config) == 1.0
    assert source_priority_score({"source_project": "unknown"}, config=config) == 0.25
    assert source_priority_score({}, config=config) == 0.25


def test_reranker_returns_empty_list_when_candidates_are_empty() -> None:
    assert rerank_candidates(query="revenue anomaly", candidates=[], now=NOW) == []


def test_rerank_candidate_is_immutable() -> None:
    candidate = build_candidate(
        document_id="immutable_candidate",
        text="immutable evidence text",
        score=0.5,
        source_project="project1",
        domain_tag="events",
        event_timestamp=NOW,
    )

    with pytest.raises(FrozenInstanceError):
        candidate.text = "changed"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("field_name", "value"),
    (
        ("document_id", " "),
        ("text", " "),
    ),
)
def test_rerank_candidate_rejects_empty_required_fields(
    field_name: str,
    value: str,
) -> None:
    kwargs = {
        "document_id": "candidate_001",
        "text": "valid text",
        "score": 0.5,
    }
    kwargs[field_name] = value

    with pytest.raises(RerankValidationError, match=f"{field_name} must not be empty"):
        RerankCandidate(**kwargs)


def test_rerank_candidate_rejects_non_finite_score() -> None:
    with pytest.raises(RerankValidationError, match="score must be finite"):
        RerankCandidate(
            document_id="candidate_001",
            text="valid text",
            score=nan,
        )


def test_rerank_candidate_rejects_non_positive_original_rank() -> None:
    with pytest.raises(RerankValidationError, match="original_rank must be positive"):
        RerankCandidate(
            document_id="candidate_001",
            text="valid text",
            score=0.5,
            original_rank=0,
        )


def test_reranker_rejects_invalid_query_top_k_and_now() -> None:
    candidate = build_candidate(
        document_id="candidate_001",
        text="valid evidence text",
        score=0.5,
        source_project="project1",
        domain_tag="events",
        event_timestamp=NOW,
    )

    reranker = HeuristicReranker()

    with pytest.raises(RerankValidationError, match="query must not be empty"):
        reranker.rerank(query=" ", candidates=[candidate], now=NOW)

    with pytest.raises(RerankValidationError, match="top_k must be positive"):
        reranker.rerank(query="valid", candidates=[candidate], top_k=0, now=NOW)

    with pytest.raises(RerankValidationError, match="now must be timezone-aware"):
        reranker.rerank(
            query="valid",
            candidates=[candidate],
            now=datetime(2026, 6, 18, 10, 0),
        )


def test_reranking_config_rejects_invalid_weights_and_priorities() -> None:
    with pytest.raises(RerankValidationError, match="at least one rerank weight"):
        RerankWeights(
            similarity=0.0,
            keyword_overlap=0.0,
            freshness=0.0,
            route_match=0.0,
            source_priority=0.0,
        )

    with pytest.raises(RerankValidationError, match="freshness_window_days"):
        RerankingConfig(freshness_window_days=0)

    with pytest.raises(RerankValidationError, match="source_priority"):
        RerankingConfig(source_priorities={"project4": 1.5})


def test_route_match_ignores_generic_embedding_metadata_noise() -> None:
    candidate = RerankCandidate(
        document_id="project1_event_with_embedding_metadata",
        text="Real-time-personalization-pipeline streaming event for product sku_001.",
        score=0.8,
        metadata={
            "source_project": "project1",
            "source_entity": "events_sample",
            "domain_tag": "streaming_events",
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
        },
    )

    assert route_match_score("anomaly_search", candidate) == 0.0
