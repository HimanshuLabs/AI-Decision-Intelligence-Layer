"""Deterministic local metrics for RAG evaluation.

The metrics in this module score retrieval and grounded-answer behavior using
local evaluation cases. They do not call Ollama, paid APIs, vector services, or
external systems.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from statistics import mean
from typing import Any

from project5_ai.evaluation.dataset import (
    RagEvalAnswerStatus,
    RagEvalCase,
    RagEvalCitationExpectation,
    RagEvalExpectedEvidence,
)


@dataclass(frozen=True, slots=True)
class EvidenceKey:
    """Stable evidence identity used for retrieval and citation scoring."""

    source_project: str
    source_entity: str
    source_record_id: str


@dataclass(frozen=True, slots=True)
class RetrievalCaseMetrics:
    """Retrieval metrics for one RAG evaluation case."""

    eval_case_id: str
    k: int
    retrieved_count: int
    expected_relevant_count: int
    relevant_retrieved_count: int
    precision_at_k: float
    recall_at_k: float
    reciprocal_rank: float
    retrieval_latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class AnswerCaseObservation:
    """Observed answer behavior for one RAG evaluation case."""

    answer_status: str
    citation_evidence: Sequence[RagEvalExpectedEvidence | Mapping[str, str]] = ()
    grounding_supported: bool | None = None
    generation_latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class AnswerCaseMetrics:
    """Answer-quality metrics for one RAG evaluation case."""

    eval_case_id: str
    expected_answer_status: str
    observed_answer_status: str
    citation_coverage: float
    insufficient_evidence_correct: bool
    unsupported_answer: bool
    generation_latency_ms: float | None = None


@dataclass(frozen=True, slots=True)
class RagEvalMetricsSummary:
    """Aggregate deterministic RAG evaluation metrics."""

    case_count: int
    average_precision_at_k: float
    average_recall_at_k: float
    mean_reciprocal_rank: float
    citation_coverage: float
    unsupported_answer_rate: float
    insufficient_evidence_accuracy: float
    retrieval_latency_ms_min: float | None = None
    retrieval_latency_ms_avg: float | None = None
    retrieval_latency_ms_max: float | None = None
    generation_latency_ms_min: float | None = None
    generation_latency_ms_avg: float | None = None
    generation_latency_ms_max: float | None = None


def evidence_key_from_expected(evidence: RagEvalExpectedEvidence) -> EvidenceKey:
    """Return a stable evidence key from expected evidence."""

    return EvidenceKey(
        source_project=evidence.source_project,
        source_entity=evidence.source_entity,
        source_record_id=evidence.source_record_id,
    )


def evidence_key_from_mapping(metadata: Mapping[str, Any]) -> EvidenceKey | None:
    """Return a stable evidence key from metadata if all required fields exist."""

    source_project = metadata.get("source_project")
    source_entity = metadata.get("source_entity")
    source_record_id = metadata.get("source_record_id")

    if not source_project or not source_entity or not source_record_id:
        return None

    return EvidenceKey(
        source_project=str(source_project),
        source_entity=str(source_entity),
        source_record_id=str(source_record_id),
    )


def _ranked_chunks(chunks: Sequence[Any]) -> list[Any]:
    return sorted(
        chunks,
        key=lambda chunk: int(getattr(chunk, "rank", 0) or 0),
    )


def _chunk_evidence_key(chunk: Any) -> EvidenceKey | None:
    metadata = getattr(chunk, "metadata", None)
    if not isinstance(metadata, Mapping):
        return None
    return evidence_key_from_mapping(metadata)


def _expected_keys(eval_case: RagEvalCase) -> set[EvidenceKey]:
    return {
        evidence_key_from_expected(evidence)
        for evidence in eval_case.expected_evidence
    }


def score_retrieval_case(
    eval_case: RagEvalCase,
    retrieved_chunks: Sequence[Any],
    *,
    k: int | None = None,
    retrieval_latency_ms: float | None = None,
) -> RetrievalCaseMetrics:
    """Score retrieval output for one eval case."""

    cutoff = eval_case.top_k if k is None else k
    if cutoff <= 0:
        raise ValueError("k must be greater than zero.")

    expected = _expected_keys(eval_case)
    ranked = _ranked_chunks(retrieved_chunks)
    top_chunks = ranked[:cutoff]

    seen_relevant: set[EvidenceKey] = set()
    first_relevant_rank: int | None = None

    for position, chunk in enumerate(top_chunks, start=1):
        key = _chunk_evidence_key(chunk)
        if key is None or key not in expected:
            continue

        seen_relevant.add(key)
        if first_relevant_rank is None:
            first_relevant_rank = position

    if expected:
        recall = len(seen_relevant) / len(expected)
    else:
        recall = 1.0 if not top_chunks else 0.0

    reciprocal_rank = (
        1.0 / first_relevant_rank
        if first_relevant_rank is not None
        else 0.0
    )

    return RetrievalCaseMetrics(
        eval_case_id=eval_case.eval_case_id,
        k=cutoff,
        retrieved_count=len(top_chunks),
        expected_relevant_count=len(expected),
        relevant_retrieved_count=len(seen_relevant),
        precision_at_k=len(seen_relevant) / cutoff,
        recall_at_k=recall,
        reciprocal_rank=reciprocal_rank,
        retrieval_latency_ms=retrieval_latency_ms,
    )


def _citation_key(
    citation: RagEvalExpectedEvidence | Mapping[str, str],
) -> EvidenceKey | None:
    if isinstance(citation, RagEvalExpectedEvidence):
        return evidence_key_from_expected(citation)

    return evidence_key_from_mapping(citation)


def _citation_coverage(
    eval_case: RagEvalCase,
    observation: AnswerCaseObservation,
) -> float:
    expected = _expected_keys(eval_case)
    citation_keys = {
        key
        for citation in observation.citation_evidence
        if (key := _citation_key(citation)) is not None
    }

    if eval_case.expected_citation_expectation == RagEvalCitationExpectation.NOT_EXPECTED:
        return 1.0 if not citation_keys else 0.0

    if not expected:
        return 1.0 if not citation_keys else 0.0

    return len(expected & citation_keys) / len(expected)


def score_answer_case(
    eval_case: RagEvalCase,
    observation: AnswerCaseObservation,
) -> AnswerCaseMetrics:
    """Score answer behavior for one eval case."""

    observed_status = observation.answer_status
    expected_status = eval_case.expected_answer_status.value
    coverage = _citation_coverage(eval_case, observation)

    insufficient_correct = (
        eval_case.expected_answer_status
        == RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE
        and observed_status == RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE.value
    )

    unsupported = False

    if observation.grounding_supported is False:
        unsupported = True

    if (
        eval_case.expected_answer_status
        == RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE
        and observed_status == RagEvalAnswerStatus.ANSWERED.value
    ):
        unsupported = True

    if (
        eval_case.expected_citation_expectation
        == RagEvalCitationExpectation.REQUIRED
        and observed_status == RagEvalAnswerStatus.ANSWERED.value
        and coverage < 1.0
    ):
        unsupported = True

    if (
        eval_case.expected_citation_expectation
        == RagEvalCitationExpectation.NOT_EXPECTED
        and coverage < 1.0
    ):
        unsupported = True

    return AnswerCaseMetrics(
        eval_case_id=eval_case.eval_case_id,
        expected_answer_status=expected_status,
        observed_answer_status=observed_status,
        citation_coverage=coverage,
        insufficient_evidence_correct=insufficient_correct,
        unsupported_answer=unsupported,
        generation_latency_ms=observation.generation_latency_ms,
    )


def summarize_rag_eval_metrics(
    retrieval_metrics: Sequence[RetrievalCaseMetrics],
    answer_metrics: Sequence[AnswerCaseMetrics] = (),
) -> RagEvalMetricsSummary:
    """Aggregate retrieval and answer metrics across eval cases."""

    if not retrieval_metrics:
        raise ValueError("retrieval_metrics must not be empty.")

    retrieval_latencies = [
        item.retrieval_latency_ms
        for item in retrieval_metrics
        if item.retrieval_latency_ms is not None
    ]

    generation_latencies = [
        item.generation_latency_ms
        for item in answer_metrics
        if item.generation_latency_ms is not None
    ]

    insufficient_cases = [
        item
        for item in answer_metrics
        if item.expected_answer_status
        == RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE.value
    ]

    insufficient_accuracy = (
        mean(
            1.0 if item.insufficient_evidence_correct else 0.0
            for item in insufficient_cases
        )
        if insufficient_cases
        else 0.0
    )

    citation_coverage = (
        mean(item.citation_coverage for item in answer_metrics)
        if answer_metrics
        else 0.0
    )

    unsupported_rate = (
        mean(1.0 if item.unsupported_answer else 0.0 for item in answer_metrics)
        if answer_metrics
        else 0.0
    )

    return RagEvalMetricsSummary(
        case_count=len(retrieval_metrics),
        average_precision_at_k=mean(
            item.precision_at_k for item in retrieval_metrics
        ),
        average_recall_at_k=mean(item.recall_at_k for item in retrieval_metrics),
        mean_reciprocal_rank=mean(
            item.reciprocal_rank for item in retrieval_metrics
        ),
        citation_coverage=citation_coverage,
        unsupported_answer_rate=unsupported_rate,
        insufficient_evidence_accuracy=insufficient_accuracy,
        retrieval_latency_ms_min=(
            min(retrieval_latencies) if retrieval_latencies else None
        ),
        retrieval_latency_ms_avg=(
            mean(retrieval_latencies) if retrieval_latencies else None
        ),
        retrieval_latency_ms_max=(
            max(retrieval_latencies) if retrieval_latencies else None
        ),
        generation_latency_ms_min=(
            min(generation_latencies) if generation_latencies else None
        ),
        generation_latency_ms_avg=(
            mean(generation_latencies) if generation_latencies else None
        ),
        generation_latency_ms_max=(
            max(generation_latencies) if generation_latencies else None
        ),
    )
