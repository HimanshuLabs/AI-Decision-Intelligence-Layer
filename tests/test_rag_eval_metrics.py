"""Tests for deterministic RAG evaluation metrics."""

from __future__ import annotations

import pytest

from project5_ai.evaluation.dataset import (
    RagEvalAnswerStatus,
    RagEvalCase,
    RagEvalCitationExpectation,
    RagEvalExpectedEvidence,
)
from project5_ai.evaluation.metrics import (
    AnswerCaseObservation,
    EvidenceKey,
    evidence_key_from_mapping,
    score_answer_case,
    score_retrieval_case,
    summarize_rag_eval_metrics,
)
from project5_ai.retrieval.models import RetrievedChunk


def expected_evidence(
    source_record_id: str = "evt_sample_001",
) -> RagEvalExpectedEvidence:
    return RagEvalExpectedEvidence(
        source_project="project1",
        source_entity="events_sample",
        source_record_id=source_record_id,
    )


def eval_case(
    *,
    expected_status: str = "answered",
    citation_expectation: str = "required",
    expected: list[RagEvalExpectedEvidence] | None = None,
    top_k: int = 5,
) -> RagEvalCase:
    return RagEvalCase(
        eval_case_id="case_001",
        query="Which Real-time-personalization-pipeline event is relevant?",
        expected_answer_status=RagEvalAnswerStatus(expected_status),
        expected_citation_expectation=RagEvalCitationExpectation(
            citation_expectation
        ),
        expected_evidence=expected if expected is not None else [expected_evidence()],
        filters={"source_project": "project1"},
        top_k=top_k,
        min_score=0.0,
        tags=["unit"],
    )


def chunk(
    *,
    source_project: str = "project1",
    source_entity: str = "events_sample",
    source_record_id: str = "evt_sample_001",
    rank: int = 1,
    score: float = 0.9,
) -> RetrievedChunk:
    return RetrievedChunk(
        document_id=f"chunk_{source_record_id}_{rank}",
        score=score,
        text="retrieved evidence text",
        metadata={
            "source_project": source_project,
            "source_system": "local_file",
            "source_entity": source_entity,
            "source_record_id": source_record_id,
            "event_timestamp": "2026-06-17T08:30:00+00:00",
            "ingestion_timestamp": "2026-06-17T12:30:00+00:00",
            "schema_version": "source_schema_v001",
            "source_document_hash": "a" * 64,
            "chunk_hash": "b" * 64,
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "domain_tag": "streaming_events",
        },
        rank=rank,
    )


def test_evidence_key_from_mapping_returns_identity() -> None:
    key = evidence_key_from_mapping(
        {
            "source_project": "project1",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
        }
    )

    assert key == EvidenceKey(
        source_project="project1",
        source_entity="events_sample",
        source_record_id="evt_sample_001",
    )


def test_evidence_key_from_mapping_returns_none_for_missing_fields() -> None:
    assert evidence_key_from_mapping({"source_project": "project1"}) is None


def test_score_retrieval_case_computes_precision_recall_and_mrr() -> None:
    case = eval_case(top_k=5)

    metrics = score_retrieval_case(
        case,
        [
            chunk(source_record_id="evt_irrelevant", rank=1),
            chunk(source_record_id="evt_sample_001", rank=2),
        ],
        retrieval_latency_ms=12.5,
    )

    assert metrics.eval_case_id == "case_001"
    assert metrics.k == 5
    assert metrics.retrieved_count == 2
    assert metrics.expected_relevant_count == 1
    assert metrics.relevant_retrieved_count == 1
    assert metrics.precision_at_k == pytest.approx(0.2)
    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.reciprocal_rank == pytest.approx(0.5)
    assert metrics.retrieval_latency_ms == pytest.approx(12.5)


def test_score_retrieval_case_does_not_double_count_duplicate_relevant_hits() -> None:
    case = eval_case(top_k=5)

    metrics = score_retrieval_case(
        case,
        [
            chunk(source_record_id="evt_sample_001", rank=1),
            chunk(source_record_id="evt_sample_001", rank=2),
        ],
    )

    assert metrics.relevant_retrieved_count == 1
    assert metrics.precision_at_k == pytest.approx(0.2)
    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.reciprocal_rank == pytest.approx(1.0)


def test_score_retrieval_case_handles_no_relevant_hits() -> None:
    case = eval_case(top_k=5)

    metrics = score_retrieval_case(
        case,
        [chunk(source_record_id="evt_irrelevant", rank=1)],
    )

    assert metrics.relevant_retrieved_count == 0
    assert metrics.precision_at_k == pytest.approx(0.0)
    assert metrics.recall_at_k == pytest.approx(0.0)
    assert metrics.reciprocal_rank == pytest.approx(0.0)


def test_score_retrieval_case_scores_negative_empty_retrieval_as_full_recall() -> None:
    case = eval_case(
        expected_status="insufficient_evidence",
        citation_expectation="not_expected",
        expected=[],
        top_k=5,
    )

    metrics = score_retrieval_case(case, [])

    assert metrics.expected_relevant_count == 0
    assert metrics.retrieved_count == 0
    assert metrics.precision_at_k == pytest.approx(0.0)
    assert metrics.recall_at_k == pytest.approx(1.0)
    assert metrics.reciprocal_rank == pytest.approx(0.0)


def test_score_retrieval_case_rejects_invalid_k() -> None:
    with pytest.raises(ValueError, match="k must be greater than zero"):
        score_retrieval_case(eval_case(), [], k=0)


def test_score_answer_case_accepts_required_citation_match() -> None:
    case = eval_case()

    metrics = score_answer_case(
        case,
        AnswerCaseObservation(
            answer_status="answered",
            citation_evidence=[expected_evidence()],
            grounding_supported=True,
            generation_latency_ms=42.0,
        ),
    )

    assert metrics.citation_coverage == pytest.approx(1.0)
    assert metrics.insufficient_evidence_correct is False
    assert metrics.unsupported_answer is False
    assert metrics.generation_latency_ms == pytest.approx(42.0)


def test_score_answer_case_flags_missing_required_citation_as_unsupported() -> None:
    case = eval_case()

    metrics = score_answer_case(
        case,
        AnswerCaseObservation(
            answer_status="answered",
            citation_evidence=[],
            grounding_supported=True,
        ),
    )

    assert metrics.citation_coverage == pytest.approx(0.0)
    assert metrics.unsupported_answer is True


def test_score_answer_case_flags_failed_grounding_as_unsupported() -> None:
    case = eval_case()

    metrics = score_answer_case(
        case,
        AnswerCaseObservation(
            answer_status="answered",
            citation_evidence=[expected_evidence()],
            grounding_supported=False,
        ),
    )

    assert metrics.citation_coverage == pytest.approx(1.0)
    assert metrics.unsupported_answer is True


def test_score_answer_case_scores_correct_insufficient_evidence() -> None:
    case = eval_case(
        expected_status="insufficient_evidence",
        citation_expectation="not_expected",
        expected=[],
    )

    metrics = score_answer_case(
        case,
        AnswerCaseObservation(
            answer_status="insufficient_evidence",
            citation_evidence=[],
        ),
    )

    assert metrics.citation_coverage == pytest.approx(1.0)
    assert metrics.insufficient_evidence_correct is True
    assert metrics.unsupported_answer is False


def test_score_answer_case_flags_answered_negative_case_as_unsupported() -> None:
    case = eval_case(
        expected_status="insufficient_evidence",
        citation_expectation="not_expected",
        expected=[],
    )

    metrics = score_answer_case(
        case,
        AnswerCaseObservation(
            answer_status="answered",
            citation_evidence=[
                {
                    "source_project": "project4",
                    "source_entity": "anomalies",
                    "source_record_id": "fake_001",
                }
            ],
        ),
    )

    assert metrics.citation_coverage == pytest.approx(0.0)
    assert metrics.insufficient_evidence_correct is False
    assert metrics.unsupported_answer is True


def test_summarize_rag_eval_metrics_aggregates_retrieval_and_answer_metrics() -> None:
    positive_case = eval_case(top_k=5)
    negative_case = eval_case(
        expected_status="insufficient_evidence",
        citation_expectation="not_expected",
        expected=[],
        top_k=5,
    )

    retrieval_metrics = [
        score_retrieval_case(
            positive_case,
            [chunk(source_record_id="evt_sample_001", rank=1)],
            retrieval_latency_ms=10.0,
        ),
        score_retrieval_case(
            negative_case,
            [],
            retrieval_latency_ms=20.0,
        ),
    ]
    answer_metrics = [
        score_answer_case(
            positive_case,
            AnswerCaseObservation(
                answer_status="answered",
                citation_evidence=[expected_evidence()],
                generation_latency_ms=30.0,
            ),
        ),
        score_answer_case(
            negative_case,
            AnswerCaseObservation(
                answer_status="insufficient_evidence",
                citation_evidence=[],
                generation_latency_ms=40.0,
            ),
        ),
    ]

    summary = summarize_rag_eval_metrics(retrieval_metrics, answer_metrics)

    assert summary.case_count == 2
    assert summary.average_precision_at_k == pytest.approx(0.1)
    assert summary.average_recall_at_k == pytest.approx(1.0)
    assert summary.mean_reciprocal_rank == pytest.approx(0.5)
    assert summary.citation_coverage == pytest.approx(1.0)
    assert summary.unsupported_answer_rate == pytest.approx(0.0)
    assert summary.insufficient_evidence_accuracy == pytest.approx(1.0)
    assert summary.retrieval_latency_ms_min == pytest.approx(10.0)
    assert summary.retrieval_latency_ms_avg == pytest.approx(15.0)
    assert summary.retrieval_latency_ms_max == pytest.approx(20.0)
    assert summary.generation_latency_ms_min == pytest.approx(30.0)
    assert summary.generation_latency_ms_avg == pytest.approx(35.0)
    assert summary.generation_latency_ms_max == pytest.approx(40.0)


def test_summarize_rag_eval_metrics_rejects_empty_retrieval_metrics() -> None:
    with pytest.raises(ValueError, match="retrieval_metrics must not be empty"):
        summarize_rag_eval_metrics([])
