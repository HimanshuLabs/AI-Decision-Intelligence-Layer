"""Deterministic local RAG evaluation dataset contracts.

The evaluation dataset is intentionally small and local-first. It defines
expected retrieval and answer behavior over committed sample cases without
requiring Ollama, paid APIs, cloud services, or generated vector artifacts.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class RagEvalAnswerStatus(StrEnum):
    """Expected answer status for a RAG evaluation case."""

    ANSWERED = "answered"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class RagEvalCitationExpectation(StrEnum):
    """Expected citation behavior for a RAG evaluation case."""

    REQUIRED = "required"
    NOT_EXPECTED = "not_expected"


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty.")
    return normalized


def _normalize_string_mapping(
    value: Mapping[str, Any],
    field_name: str,
) -> dict[str, str]:
    normalized: dict[str, str] = {}
    for key, raw_value in value.items():
        normalized_key = _require_non_empty(str(key), f"{field_name} key")
        normalized_value = _require_non_empty(str(raw_value), f"{field_name} value")
        normalized[normalized_key] = normalized_value
    return normalized


def _normalize_string_tuple(values: tuple[str, ...], field_name: str) -> tuple[str, ...]:
    return tuple(_require_non_empty(value, field_name) for value in values)


@dataclass(frozen=True, slots=True)
class RagEvalExpectedEvidence:
    """Expected source-level evidence for one RAG evaluation case."""

    source_project: str
    source_entity: str
    source_record_id: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "source_project",
            _require_non_empty(self.source_project, "source_project"),
        )
        object.__setattr__(
            self,
            "source_entity",
            _require_non_empty(self.source_entity, "source_entity"),
        )
        object.__setattr__(
            self,
            "source_record_id",
            _require_non_empty(self.source_record_id, "source_record_id"),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RagEvalExpectedEvidence:
        """Build expected evidence from a JSON-compatible payload."""
        return cls(
            source_project=str(payload["source_project"]),
            source_entity=str(payload["source_entity"]),
            source_record_id=str(payload["source_record_id"]),
        )

    def to_dict(self) -> dict[str, str]:
        """Serialize expected evidence to a JSON-compatible payload."""
        return {
            "source_project": self.source_project,
            "source_entity": self.source_entity,
            "source_record_id": self.source_record_id,
        }


@dataclass(frozen=True, slots=True)
class RagEvalCase:
    """One deterministic RAG evaluation case."""

    eval_case_id: str
    query: str
    expected_answer_status: RagEvalAnswerStatus
    expected_citation_expectation: RagEvalCitationExpectation
    expected_evidence: tuple[RagEvalExpectedEvidence, ...] = field(default_factory=tuple)
    filters: Mapping[str, str] = field(default_factory=dict)
    top_k: int = 5
    min_score: float | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "eval_case_id",
            _require_non_empty(self.eval_case_id, "eval_case_id"),
        )
        object.__setattr__(self, "query", _require_non_empty(self.query, "query"))
        object.__setattr__(
            self,
            "expected_answer_status",
            RagEvalAnswerStatus(self.expected_answer_status),
        )
        object.__setattr__(
            self,
            "expected_citation_expectation",
            RagEvalCitationExpectation(self.expected_citation_expectation),
        )
        object.__setattr__(self, "expected_evidence", tuple(self.expected_evidence))
        object.__setattr__(self, "filters", _normalize_string_mapping(self.filters, "filters"))
        object.__setattr__(self, "tags", _normalize_string_tuple(self.tags, "tags"))

        if self.top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        if self.min_score is not None and not 0 <= self.min_score <= 1:
            raise ValueError("min_score must be between 0 and 1 when provided.")

        if self.expected_answer_status is RagEvalAnswerStatus.INSUFFICIENT_EVIDENCE:
            if self.expected_evidence:
                raise ValueError(
                    "insufficient-evidence eval cases must not define expected_evidence.",
                )
            if self.expected_citation_expectation is not RagEvalCitationExpectation.NOT_EXPECTED:
                raise ValueError(
                    "insufficient-evidence eval cases must not require citations.",
                )

        if (
            self.expected_answer_status is RagEvalAnswerStatus.ANSWERED
            and not self.expected_evidence
        ):
            raise ValueError("answered eval cases must define expected_evidence.")

        if (
            self.expected_citation_expectation is RagEvalCitationExpectation.REQUIRED
            and not self.expected_evidence
        ):
            raise ValueError("citation-required eval cases must define expected_evidence.")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RagEvalCase:
        """Build an evaluation case from a JSON-compatible payload."""
        evidence = tuple(
            RagEvalExpectedEvidence.from_dict(item)
            for item in payload.get("expected_evidence", [])
        )
        return cls(
            eval_case_id=str(payload["eval_case_id"]),
            query=str(payload["query"]),
            expected_answer_status=RagEvalAnswerStatus(
                str(payload["expected_answer_status"]),
            ),
            expected_citation_expectation=RagEvalCitationExpectation(
                str(payload["expected_citation_expectation"]),
            ),
            expected_evidence=evidence,
            filters=payload.get("filters", {}),
            top_k=int(payload.get("top_k", 5)),
            min_score=(
                float(payload["min_score"])
                if payload.get("min_score") is not None
                else None
            ),
            tags=tuple(str(tag) for tag in payload.get("tags", [])),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the evaluation case to a JSON-compatible payload."""
        return {
            "eval_case_id": self.eval_case_id,
            "query": self.query,
            "expected_answer_status": self.expected_answer_status.value,
            "expected_citation_expectation": self.expected_citation_expectation.value,
            "expected_evidence": [
                evidence.to_dict()
                for evidence in self.expected_evidence
            ],
            "filters": dict(self.filters),
            "top_k": self.top_k,
            "min_score": self.min_score,
            "tags": list(self.tags),
        }


def load_rag_eval_cases(path: Path | str) -> list[RagEvalCase]:
    """Load deterministic RAG evaluation cases from a JSONL file."""
    dataset_path = Path(path)
    cases: list[RagEvalCase] = []
    seen_case_ids: set[str] = set()

    with dataset_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                message = f"Invalid JSON in {dataset_path} at line {line_number}."
                raise ValueError(message) from exc

            case = RagEvalCase.from_dict(payload)
            if case.eval_case_id in seen_case_ids:
                raise ValueError(f"Duplicate eval_case_id: {case.eval_case_id}")

            seen_case_ids.add(case.eval_case_id)
            cases.append(case)

    if not cases:
        raise ValueError(f"No RAG eval cases found in {dataset_path}.")

    return cases
