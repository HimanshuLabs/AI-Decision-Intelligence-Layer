"""Deterministic validation for grounded LLM answers.

This module is a post-generation guardrail. Prompt instructions reduce risk,
but they do not prove that provider output is grounded. The validator checks
that a generated answer cites retrieved evidence and references at least one
stable marker from that evidence before the answer is accepted as grounded.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from project5_ai.llm.base import LlmValidationError
from project5_ai.llm.prompts import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    RetrievedEvidenceForPrompt,
)

CITATION_LABEL_PATTERN = re.compile(r"\[\d+\]")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_:-]+")

_STOP_WORDS = frozenset(
    {
        "about",
        "according",
        "answer",
        "based",
        "because",
        "context",
        "data",
        "event",
        "evidence",
        "from",
        "into",
        "only",
        "project",
        "record",
        "retrieved",
        "shows",
        "source",
        "that",
        "this",
        "using",
        "with",
    }
)


class AnswerGroundingValidationError(RuntimeError):
    """Raised when provider output fails deterministic grounding checks."""


@dataclass(frozen=True, slots=True)
class AnswerGroundingValidationResult:
    """Deterministic grounding validation result."""

    is_supported: bool
    citations_in_answer: Sequence[str]
    available_citations: Sequence[str]
    matched_evidence_markers: Sequence[str]
    unsupported_reasons: Sequence[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "citations_in_answer", tuple(self.citations_in_answer))
        object.__setattr__(self, "available_citations", tuple(self.available_citations))
        object.__setattr__(
            self,
            "matched_evidence_markers",
            tuple(self.matched_evidence_markers),
        )
        object.__setattr__(self, "unsupported_reasons", tuple(self.unsupported_reasons))

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable validation metadata."""
        return {
            "is_supported": self.is_supported,
            "citations_in_answer": list(self.citations_in_answer),
            "available_citations": list(self.available_citations),
            "matched_evidence_markers": list(self.matched_evidence_markers),
            "unsupported_reasons": list(self.unsupported_reasons),
        }


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise LlmValidationError(f"{field_name} must not be empty.")
    return normalized


def _unique_in_order(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    unique: list[str] = []

    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)

    return tuple(unique)


def extract_citation_labels(answer: str) -> tuple[str, ...]:
    """Extract citation labels such as [1] from answer text."""
    answer_text = _require_non_empty(answer, "answer")
    return _unique_in_order(CITATION_LABEL_PATTERN.findall(answer_text))


def _is_signal_token(token: str) -> bool:
    normalized = token.casefold().strip(".,;:()[]{}")
    if len(normalized) < 4 or normalized in _STOP_WORDS:
        return False

    return (
        "_" in normalized
        or ":" in normalized
        or "-" in normalized
        or any(character.isdigit() for character in normalized)
        or len(normalized) >= 8
    )


def _candidate_metadata_markers(metadata: Mapping[str, Any]) -> tuple[str, ...]:
    markers: list[str] = []

    for key in (
        "document_id",
        "source_record_id",
        "source_entity",
        "source_table",
        "source_project",
        "domain_tag",
        "chunk_hash",
    ):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            markers.append(value.strip())

    return tuple(markers)


def evidence_support_markers(evidence: RetrievedEvidenceForPrompt) -> tuple[str, ...]:
    """Return stable non-citation markers that can support an answer."""
    markers: list[str] = [evidence.document_id]
    markers.extend(_candidate_metadata_markers(evidence.metadata))

    for token in TOKEN_PATTERN.findall(evidence.text):
        if _is_signal_token(token):
            markers.append(token)

    normalized: list[str] = []
    for marker in markers:
        cleaned = marker.strip()
        if cleaned and not CITATION_LABEL_PATTERN.fullmatch(cleaned):
            normalized.append(cleaned)

    return tuple(sorted(_unique_in_order(normalized), key=str.casefold))


def _answer_contains_marker(answer: str, marker: str) -> bool:
    return marker.casefold() in answer.casefold()


def _matched_evidence_markers(
    *,
    answer: str,
    evidence_records: Sequence[RetrievedEvidenceForPrompt],
) -> tuple[str, ...]:
    matches: list[str] = []

    for evidence in evidence_records:
        for marker in evidence_support_markers(evidence):
            if _answer_contains_marker(answer=answer, marker=marker):
                matches.append(marker)

    return tuple(sorted(_unique_in_order(matches), key=str.casefold))


def validate_generated_answer(
    *,
    answer: str,
    evidence: Sequence[RetrievedEvidenceForPrompt],
    insufficient_evidence_message: str = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
) -> AnswerGroundingValidationResult:
    """Validate that generated answer text is grounded in retrieved evidence."""
    answer_text = _require_non_empty(answer, "answer")
    evidence_records = tuple(evidence)
    citations_in_answer = extract_citation_labels(answer_text)

    if not evidence_records:
        has_insufficient_evidence_message = (
            insufficient_evidence_message.casefold() in answer_text.casefold()
            or "insufficient evidence" in answer_text.casefold()
        )
        reasons = () if has_insufficient_evidence_message else (
            "missing_insufficient_evidence_message",
        )
        return AnswerGroundingValidationResult(
            is_supported=has_insufficient_evidence_message,
            citations_in_answer=citations_in_answer,
            available_citations=(),
            matched_evidence_markers=(),
            unsupported_reasons=reasons,
        )

    available_citations = tuple(evidence_record.citation for evidence_record in evidence_records)
    unknown_citations = tuple(
        citation for citation in citations_in_answer if citation not in available_citations
    )
    matched_markers = _matched_evidence_markers(
        answer=answer_text,
        evidence_records=evidence_records,
    )

    reasons: list[str] = []

    if not citations_in_answer:
        reasons.append("missing_citation")

    if unknown_citations:
        reasons.append("unknown_citation:" + ",".join(unknown_citations))

    if not matched_markers:
        reasons.append("no_evidence_marker_matched")

    return AnswerGroundingValidationResult(
        is_supported=not reasons,
        citations_in_answer=citations_in_answer,
        available_citations=available_citations,
        matched_evidence_markers=matched_markers,
        unsupported_reasons=tuple(reasons),
    )


def validate_generated_answer_is_grounded(
    *,
    answer: str,
    evidence: Sequence[RetrievedEvidenceForPrompt],
    insufficient_evidence_message: str = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
) -> AnswerGroundingValidationResult:
    """Return validation metadata or raise when answer output is unsupported."""
    result = validate_generated_answer(
        answer=answer,
        evidence=evidence,
        insufficient_evidence_message=insufficient_evidence_message,
    )

    if not result.is_supported:
        reasons = ", ".join(result.unsupported_reasons)
        raise AnswerGroundingValidationError(reasons)

    return result
