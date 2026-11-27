"""Tests for local keyword and hybrid retrieval components."""

from __future__ import annotations

import pytest

from project5_ai.retrieval.hybrid import (
    HybridFusionConfig,
    HybridSearchCandidate,
    HybridSearchValidationError,
    RetrievalChannel,
    fuse_hybrid_results,
    reciprocal_rank_fusion_score,
)
from project5_ai.retrieval.keyword import (
    KeywordSearchDocument,
    KeywordSearchRequest,
    KeywordSearchValidationError,
    LocalKeywordIndex,
    tokenize_keyword_text,
)


def build_keyword_index() -> LocalKeywordIndex:
    return LocalKeywordIndex(
        documents=[
            KeywordSearchDocument(
                document_id="chunk_project1_evt_sample_001",
                text=(
                    "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
                    "events_sample. User user_001 performed event product_view "
                    "for product sku_001."
                ),
                metadata={
                    "source_project": "project1",
                    "source_entity": "events_sample",
                    "source_record_id": "evt_sample_001",
                    "domain_tag": "streaming_events",
                },
            ),
            KeywordSearchDocument(
                document_id="chunk_project1_evt_sample_002",
                text=(
                    "Real-time-personalization-pipeline streaming event record evt_sample_002 from "
                    "events_sample. User user_002 performed event add_to_cart "
                    "for product sku_009."
                ),
                metadata={
                    "source_project": "project1",
                    "source_entity": "events_sample",
                    "source_record_id": "evt_sample_002",
                    "domain_tag": "streaming_events",
                },
            ),
            KeywordSearchDocument(
                document_id="chunk_project4_model_v002_rollback",
                text=(
                    "ML-Pipeline-Anomaly-Detection anomaly detection model version v002 triggered "
                    "rollback validation after drift monitoring. Active model "
                    "version v002 remained production safe."
                ),
                metadata={
                    "source_project": "project4",
                    "source_entity": "model_registry",
                    "source_record_id": "model_v002",
                    "domain_tag": "ml_anomaly_detection",
                },
            ),
        ]
    )


def test_keyword_tokenizer_preserves_operational_ids() -> None:
    tokens = tokenize_keyword_text(
        "Project1.files.events_sample evt_sample_001 sku_001 model:v002"
    )

    assert "project1.files.events_sample" in tokens
    assert "evt_sample_001" in tokens
    assert "sku_001" in tokens
    assert "model:v002" in tokens


def test_keyword_search_ranks_exact_record_id_first() -> None:
    index = build_keyword_index()

    results = index.search(
        KeywordSearchRequest(
            query="find evt_sample_001 product_view",
            top_k=3,
        )
    )

    assert results
    assert results[0].document_id == "chunk_project1_evt_sample_001"
    assert results[0].rank == 1
    assert "evt_sample_001" in results[0].matched_terms
    assert results[0].term_frequencies["evt_sample_001"] == 1
    assert results[0].score > 0


def test_keyword_search_catches_model_version_and_rollback_terms() -> None:
    index = build_keyword_index()

    results = index.search(
        KeywordSearchRequest(
            query="model version v002 anomaly rollback",
            top_k=3,
        )
    )

    assert results
    assert results[0].document_id == "chunk_project4_model_v002_rollback"
    assert results[0].metadata["source_project"] == "project4"
    assert {"model", "version", "v002", "rollback"}.issubset(
        set(results[0].matched_terms)
    )


def test_keyword_search_respects_metadata_filters() -> None:
    index = build_keyword_index()

    results = index.search(
        KeywordSearchRequest(
            query="events_sample evt_sample_001 v002 rollback",
            top_k=5,
            filters={"source_project": "project4"},
        )
    )

    assert len(results) == 1
    assert results[0].document_id == "chunk_project4_model_v002_rollback"
    assert results[0].metadata["source_project"] == "project4"


def test_keyword_search_returns_empty_when_no_terms_match() -> None:
    index = build_keyword_index()

    results = index.search(
        KeywordSearchRequest(
            query="nonexistent_customer_999 unknown_metric",
            top_k=5,
        )
    )

    assert results == []


def test_empty_keyword_index_returns_no_results() -> None:
    index = LocalKeywordIndex(documents=[])

    results = index.search(KeywordSearchRequest(query="evt_sample_001", top_k=5))

    assert results == []
    assert index.document_count == 0
    assert index.average_document_length == 0.0


@pytest.mark.parametrize(
    ("field_name", "kwargs"),
    (
        ("document_id", {"document_id": "   "}),
        ("text", {"text": "   "}),
    ),
)
def test_keyword_document_rejects_empty_required_fields(
    field_name: str,
    kwargs: dict[str, str],
) -> None:
    values = {
        "document_id": "chunk_001",
        "text": "valid text",
        "metadata": {},
    }
    values.update(kwargs)

    with pytest.raises(
        KeywordSearchValidationError,
        match=f"{field_name} must not be empty",
    ):
        KeywordSearchDocument(**values)


def test_keyword_request_rejects_empty_query() -> None:
    with pytest.raises(KeywordSearchValidationError, match="query must not be empty"):
        KeywordSearchRequest(query="   ")


def test_keyword_request_rejects_non_positive_top_k() -> None:
    with pytest.raises(
        KeywordSearchValidationError,
        match="top_k must be greater than zero",
    ):
        KeywordSearchRequest(query="evt_sample_001", top_k=0)


def test_keyword_index_rejects_invalid_bm25_parameters() -> None:
    with pytest.raises(KeywordSearchValidationError, match="k1 must be greater than zero"):
        LocalKeywordIndex(documents=[], k1=0)

    with pytest.raises(KeywordSearchValidationError, match="b must be between 0 and 1"):
        LocalKeywordIndex(documents=[], b=1.5)


def vector_candidate(
    document_id: str,
    *,
    rank: int,
    score: float,
    text: str = "vector text",
    metadata: dict[str, str] | None = None,
) -> HybridSearchCandidate:
    return HybridSearchCandidate(
        document_id=document_id,
        score=score,
        text=text,
        metadata=metadata or {"source_project": "project1"},
        rank=rank,
        channel=RetrievalChannel.VECTOR,
    )


def keyword_candidate(
    document_id: str,
    *,
    rank: int,
    score: float,
    text: str = "keyword text",
    metadata: dict[str, str] | None = None,
) -> HybridSearchCandidate:
    return HybridSearchCandidate(
        document_id=document_id,
        score=score,
        text=text,
        metadata=metadata or {"source_project": "project1"},
        rank=rank,
        channel=RetrievalChannel.KEYWORD,
        score_details={"matched_terms": ["rollback"]},
    )


def test_reciprocal_rank_fusion_score_uses_rank_k_and_weight() -> None:
    score = reciprocal_rank_fusion_score(rank=1, rrf_k=60, weight=2.0)

    assert score == pytest.approx(2.0 / 61.0)


def test_hybrid_fusion_boosts_document_found_by_both_channels() -> None:
    results = fuse_hybrid_results(
        vector_candidates=[
            vector_candidate(
                "doc_semantic_only",
                rank=1,
                score=0.91,
                text="semantic-only evidence",
            ),
            vector_candidate(
                "doc_both",
                rank=2,
                score=0.82,
                text="vector evidence",
            ),
        ],
        keyword_candidates=[
            keyword_candidate(
                "doc_both",
                rank=1,
                score=4.2,
                text="keyword evidence",
            ),
            keyword_candidate(
                "doc_keyword_only",
                rank=2,
                score=3.1,
                text="keyword-only evidence",
            ),
        ],
        config=HybridFusionConfig(top_k=3, rrf_k=60),
    )

    assert [result.document_id for result in results] == [
        "doc_both",
        "doc_semantic_only",
        "doc_keyword_only",
    ]
    assert results[0].rank == 1
    assert results[0].vector_score == 0.82
    assert results[0].keyword_score == 4.2
    assert results[0].vector_rank == 2
    assert results[0].keyword_rank == 1
    assert set(results[0].matched_channels) == {
        RetrievalChannel.VECTOR,
        RetrievalChannel.KEYWORD,
    }
    assert "vector" in results[0].score_details
    assert "keyword" in results[0].score_details


def test_hybrid_fusion_respects_top_k() -> None:
    results = fuse_hybrid_results(
        vector_candidates=[
            vector_candidate("doc_a", rank=1, score=0.9),
            vector_candidate("doc_b", rank=2, score=0.8),
        ],
        keyword_candidates=[
            keyword_candidate("doc_c", rank=1, score=3.0),
        ],
        config=HybridFusionConfig(top_k=2),
    )

    assert len(results) == 2


def test_hybrid_fusion_can_weight_keyword_channel_higher() -> None:
    results = fuse_hybrid_results(
        vector_candidates=[
            vector_candidate("doc_vector", rank=1, score=0.95),
        ],
        keyword_candidates=[
            keyword_candidate("doc_keyword", rank=2, score=8.0),
        ],
        config=HybridFusionConfig(
            top_k=2,
            rrf_k=60,
            vector_weight=1.0,
            keyword_weight=5.0,
        ),
    )

    assert results[0].document_id == "doc_keyword"
    assert results[0].matched_channels == (RetrievalChannel.KEYWORD,)


def test_hybrid_fusion_returns_traceable_serialized_result() -> None:
    results = fuse_hybrid_results(
        vector_candidates=[
            vector_candidate("doc_both", rank=1, score=0.75),
        ],
        keyword_candidates=[
            keyword_candidate("doc_both", rank=1, score=6.0),
        ],
        config=HybridFusionConfig(top_k=1),
    )

    payload = results[0].to_dict()

    assert payload["document_id"] == "doc_both"
    assert payload["rank"] == 1
    assert payload["matched_channels"] == ["keyword", "vector"]
    assert payload["vector_score"] == 0.75
    assert payload["keyword_score"] == 6.0
    assert payload["vector_rank"] == 1
    assert payload["keyword_rank"] == 1
    assert payload["score_details"]["keyword"]["matched_terms"] == ["rollback"]


def test_hybrid_fusion_rejects_candidates_in_wrong_channel_argument() -> None:
    with pytest.raises(
        HybridSearchValidationError,
        match="vector_candidates must only contain vector channel candidates",
    ):
        fuse_hybrid_results(
            vector_candidates=[
                keyword_candidate("doc_wrong", rank=1, score=2.0),
            ],
            keyword_candidates=[],
        )


def test_hybrid_candidate_rejects_invalid_channel() -> None:
    with pytest.raises(HybridSearchValidationError, match="channel must be one of"):
        HybridSearchCandidate(
            document_id="doc_bad",
            score=1.0,
            text="valid text",
            metadata={},
            rank=1,
            channel="unknown",
        )


def test_hybrid_config_rejects_zero_channel_weights() -> None:
    with pytest.raises(
        HybridSearchValidationError,
        match="at least one retrieval channel weight",
    ):
        HybridFusionConfig(vector_weight=0.0, keyword_weight=0.0)
