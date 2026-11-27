"""Tests for deterministic grounded answer validation."""

from __future__ import annotations

import pytest

from project5_ai.llm import (
    AnswerGroundingValidationError,
    RetrievedEvidenceForPrompt,
    extract_citation_labels,
    validate_generated_answer,
    validate_generated_answer_is_grounded,
)


def build_evidence(
    *,
    citation: str = "[1]",
    document_id: str = "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
    text: str = (
        "Real-time-personalization-pipeline streaming event record evt_sample_001 for sku_001."
    ),
) -> RetrievedEvidenceForPrompt:
    return RetrievedEvidenceForPrompt(
        document_id=document_id,
        text=text,
        citation=citation,
        score=0.95,
        metadata={
            "source_project": "project1",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "streaming_events",
        },
    )


def test_extract_citation_labels_preserves_order_and_deduplicates() -> None:
    assert extract_citation_labels("According to [2] and [1], then [2] again.") == (
        "[2]",
        "[1]",
    )


def test_validate_generated_answer_accepts_cited_supported_answer() -> None:
    result = validate_generated_answer(
        answer="According to [1], Real-time-personalization-pipeline recorded evt_sample_001 for "
            "sku_001.",
        evidence=(build_evidence(),),
    )

    assert result.is_supported is True
    assert result.citations_in_answer == ("[1]",)
    assert result.available_citations == ("[1]",)
    assert "evt_sample_001" in result.matched_evidence_markers
    assert result.unsupported_reasons == ()


def test_validate_generated_answer_rejects_missing_citation() -> None:
    result = validate_generated_answer(
        answer="Real-time-personalization-pipeline recorded evt_sample_001 for sku_001.",
        evidence=(build_evidence(),),
    )

    assert result.is_supported is False
    assert result.unsupported_reasons == ("missing_citation",)


def test_validate_generated_answer_rejects_unknown_citation() -> None:
    result = validate_generated_answer(
        answer="According to [2], Real-time-personalization-pipeline recorded evt_sample_001 for "
            "sku_001.",
        evidence=(build_evidence(),),
    )

    assert result.is_supported is False
    assert "unknown_citation:[2]" in result.unsupported_reasons


def test_validate_generated_answer_rejects_cited_but_unsupported_claim() -> None:
    result = validate_generated_answer(
        answer="According to [1], the platform was deployed to a managed cloud service.",
        evidence=(build_evidence(),),
    )

    assert result.is_supported is False
    assert result.unsupported_reasons == ("no_specific_support:[1]",)


def test_validate_generated_answer_accepts_insufficient_evidence_without_context() -> None:
    result = validate_generated_answer(
        answer="Insufficient evidence: retrieval returned no usable context for this question.",
        evidence=(),
    )

    assert result.is_supported is True
    assert result.available_citations == ()
    assert result.unsupported_reasons == ()


def test_validate_generated_answer_is_grounded_raises_for_unsupported_output() -> None:
    with pytest.raises(AnswerGroundingValidationError, match="no_specific_support"):
        validate_generated_answer_is_grounded(
            answer="According to [1], the answer is unsupported by retrieved context.",
            evidence=(build_evidence(),),
        )
