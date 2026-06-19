"""RAG evaluation dataset and metrics contracts."""

from project5_ai.evaluation.dataset import (
    RagEvalAnswerStatus,
    RagEvalCase,
    RagEvalCitationExpectation,
    RagEvalExpectedEvidence,
    load_rag_eval_cases,
)
from project5_ai.evaluation.metrics import (
    AnswerCaseMetrics,
    AnswerCaseObservation,
    EvidenceKey,
    RagEvalMetricsSummary,
    RetrievalCaseMetrics,
    evidence_key_from_expected,
    evidence_key_from_mapping,
    score_answer_case,
    score_retrieval_case,
    summarize_rag_eval_metrics,
)

__all__ = [
    "AnswerCaseMetrics",
    "AnswerCaseObservation",
    "EvidenceKey",
    "RagEvalAnswerStatus",
    "RagEvalCase",
    "RagEvalCitationExpectation",
    "RagEvalExpectedEvidence",
    "RagEvalMetricsSummary",
    "RetrievalCaseMetrics",
    "evidence_key_from_expected",
    "evidence_key_from_mapping",
    "load_rag_eval_cases",
    "score_answer_case",
    "score_retrieval_case",
    "summarize_rag_eval_metrics",
]
