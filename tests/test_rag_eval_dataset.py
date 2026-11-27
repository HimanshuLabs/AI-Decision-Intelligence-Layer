"""Tests for deterministic local RAG evaluation dataset contracts."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from project5_ai.evaluation import (
    RagEvalAnswerStatus,
    RagEvalCase,
    RagEvalCitationExpectation,
    RagEvalExpectedEvidence,
    load_rag_eval_cases,
)

DATASET_PATH = Path("evaluation/datasets/rag_eval_cases.jsonl")


def test_eval_status_values_are_explicit() -> None:
    assert RagEvalAnswerStatus.ANSWERED == "answered"
    assert RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE == "insufficient_evidence"
    assert RagEvalCitationExpectation.REQUIRED == "required"
    assert RagEvalCitationExpectation.NOT_EXPECTED == "not_expected"


def test_load_rag_eval_dataset_fixture_returns_deterministic_cases() -> None:
    cases = load_rag_eval_cases(DATASET_PATH)

    assert [case.eval_case_id for case in cases] == [
        "project1_streaming_product_view_evt_sample_001",
        "project1_streaming_add_to_cart_evt_sample_002",
        "project4_anomaly_insufficient_evidence",
    ]


def test_answered_eval_cases_define_expected_project1_evidence() -> None:
    cases = load_rag_eval_cases(DATASET_PATH)
    answered_cases = [
        case
        for case in cases
        if case.expected_answer_status is RagEvalAnswerStatus.ANSWERED
    ]

    assert len(answered_cases) == 2
    assert {
        case.expected_evidence[0].source_record_id
        for case in answered_cases
    } == {"evt_sample_001", "evt_sample_002"}

    for case in answered_cases:
        expected = case.expected_evidence[0]
        assert expected.source_project == "project1"
        assert expected.source_entity == "events_sample"
        assert case.expected_citation_expectation is RagEvalCitationExpectation.REQUIRED
        assert case.filters == {
            "source_project": "project1",
            "source_entity": "events_sample",
        }
        assert case.top_k == 5
        assert case.min_score == 0.0


def test_dataset_includes_explicit_insufficient_evidence_case() -> None:
    cases = load_rag_eval_cases(DATASET_PATH)

    insufficient_case = next(
        case
        for case in cases
        if case.eval_case_id == "project4_anomaly_insufficient_evidence"
    )

    assert (
        insufficient_case.expected_answer_status
        is RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE
    )
    assert (
        insufficient_case.expected_citation_expectation
        is RagEvalCitationExpectation.NOT_EXPECTED
    )
    assert insufficient_case.expected_evidence == ()
    assert insufficient_case.filters == {"source_project": "project4"}


def test_eval_case_serializes_to_json_compatible_payload() -> None:
    case = RagEvalCase(
        eval_case_id="case_001",
        query="Find evt_sample_001.",
        expected_answer_status=RagEvalAnswerStatus.ANSWERED,
        expected_citation_expectation=RagEvalCitationExpectation.REQUIRED,
        expected_evidence=(
            RagEvalExpectedEvidence(
                source_project="project1",
                source_entity="events_sample",
                source_record_id="evt_sample_001",
            ),
        ),
        filters={"source_project": "project1"},
        tags=("unit", "local"),
    )

    payload = case.to_dict()

    assert payload["eval_case_id"] == "case_001"
    assert payload["expected_answer_status"] == "answered"
    assert payload["expected_citation_expectation"] == "required"
    assert payload["expected_evidence"] == [
        {
            "source_project": "project1",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
        },
    ]
    assert payload["filters"] == {"source_project": "project1"}
    assert payload["tags"] == ["unit", "local"]


@pytest.mark.parametrize(
    ("field_name", "payload"),
    (
        (
            "eval_case_id",
            {
                "eval_case_id": " ",
                "query": "Find a record.",
                "expected_answer_status": "answered",
                "expected_citation_expectation": "required",
                "expected_evidence": [
                    {
                        "source_project": "project1",
                        "source_entity": "events_sample",
                        "source_record_id": "evt_sample_001",
                    },
                ],
            },
        ),
        (
            "query",
            {
                "eval_case_id": "case_001",
                "query": " ",
                "expected_answer_status": "answered",
                "expected_citation_expectation": "required",
                "expected_evidence": [
                    {
                        "source_project": "project1",
                        "source_entity": "events_sample",
                        "source_record_id": "evt_sample_001",
                    },
                ],
            },
        ),
    ),
)
def test_eval_case_rejects_empty_required_fields(
    field_name: str,
    payload: dict[str, object],
) -> None:
    with pytest.raises(ValueError, match=f"{field_name} must not be empty"):
        RagEvalCase.from_dict(payload)


def test_answered_eval_case_requires_expected_evidence() -> None:
    with pytest.raises(ValueError, match="answered eval cases"):
        RagEvalCase(
            eval_case_id="case_without_evidence",
            query="Find a record.",
            expected_answer_status=RagEvalAnswerStatus.ANSWERED,
            expected_citation_expectation=RagEvalCitationExpectation.REQUIRED,
        )


def test_insufficient_evidence_case_rejects_expected_evidence() -> None:
    with pytest.raises(ValueError, match="must not define expected_evidence"):
        RagEvalCase(
            eval_case_id="bad_insufficient_case",
            query="Find ML-Pipeline-Anomaly-Detection anomaly.",
            expected_answer_status=RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE,
            expected_citation_expectation=RagEvalCitationExpectation.NOT_EXPECTED,
            expected_evidence=(
                RagEvalExpectedEvidence(
                    source_project="project4",
                    source_entity="anomalies",
                    source_record_id="anomaly_001",
                ),
            ),
        )


def test_insufficient_evidence_case_cannot_require_citations() -> None:
    with pytest.raises(ValueError, match="must not require citations"):
        RagEvalCase(
            eval_case_id="bad_citation_case",
            query="Find ML-Pipeline-Anomaly-Detection anomaly.",
            expected_answer_status=RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE,
            expected_citation_expectation=RagEvalCitationExpectation.REQUIRED,
        )


@pytest.mark.parametrize("top_k", (0, -1))
def test_eval_case_rejects_invalid_top_k(top_k: int) -> None:
    with pytest.raises(ValueError, match="top_k must be greater than zero"):
        RagEvalCase(
            eval_case_id="bad_top_k",
            query="Find a record.",
            expected_answer_status=RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE,
            expected_citation_expectation=RagEvalCitationExpectation.NOT_EXPECTED,
            top_k=top_k,
        )


@pytest.mark.parametrize("min_score", (-0.1, 1.1))
def test_eval_case_rejects_invalid_min_score(min_score: float) -> None:
    with pytest.raises(ValueError, match="min_score must be between 0 and 1"):
        RagEvalCase(
            eval_case_id="bad_min_score",
            query="Find a record.",
            expected_answer_status=RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE,
            expected_citation_expectation=RagEvalCitationExpectation.NOT_EXPECTED,
            min_score=min_score,
        )


def test_loader_rejects_duplicate_eval_case_ids(tmp_path: Path) -> None:
    case = RagEvalCase(
        eval_case_id="duplicate_case",
        query="Find a record.",
        expected_answer_status=RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE,
        expected_citation_expectation=RagEvalCitationExpectation.NOT_EXPECTED,
    )
    dataset_path = tmp_path / "cases.jsonl"
    payload = json.dumps(case.to_dict(), sort_keys=True)
    dataset_path.write_text(f"{payload}\n{payload}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Duplicate eval_case_id"):
        load_rag_eval_cases(dataset_path)
