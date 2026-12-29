"""Grounded answer-generation service.

This module connects retrieval output to the provider-neutral LLM layer.

It does not retrieve documents, expose HTTP endpoints, or require a live LLM in
tests. The service accepts an already-built RetrieveResponse, builds a grounded
prompt from retrieved evidence, and calls an injected LlmProvider.

Retrieval remains the source of truth. If retrieval returns no evidence, the
service returns the configured insufficient-evidence message without calling an
LLM provider.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from project5_ai.api.schemas import RetrievedDocument, RetrieveResponse
from project5_ai.llm.answer_validation import (
    OUTCOME_INSUFFICIENT_EVIDENCE,
    OUTCOME_SUPPORTED,
    validate_generated_answer,
)
from project5_ai.llm.base import (
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderError,
    LlmProviderUnavailableError,
    LlmValidationError,
)
from project5_ai.llm.prompts import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    DEFAULT_PROMPT_TEMPLATE_NAME,
    PromptTemplate,
    RetrievedEvidenceForPrompt,
    build_grounded_prompt,
    load_prompt_template,
)

DEFAULT_ANSWER_PROMPT_CONFIG_PATH = Path("config/prompts.yaml")
WITHHELD_ANSWER_MESSAGE = (
    "The generated answer was withheld because it could not be verified against the "
    "cited evidence."
)
PROVIDER_DECLINED_REASON = "provider_declined"
GROUNDING_REJECTED_REASON = "grounding_rejected"
EMPTY_RETRIEVAL_REASON = "empty_retrieval"
PROMPT_REJECTED_REASON = "prompt_rejected"
EVIDENCE_TOO_LARGE_REASON = "evidence_exceeds_prompt_limit"


@runtime_checkable
class EvidenceAnswerProvider(Protocol):
    """A provider that answers from the evidence records and the question, not a prompt.

    The prompt is still built, so the same records are kept and cited, and the
    answer is checked by the grounding validator like any other.
    """

    def generate_from_evidence(
        self,
        request: LlmGenerationRequest,
        *,
        question: str,
        evidence: Sequence[RetrievedEvidenceForPrompt],
    ) -> LlmGenerationResult:
        """Return the answer to the question from the evidence records."""
        ...


class GroundedAnswerStatus(StrEnum):
    """Status values for answer generation."""

    OK = "ok"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"
    ERROR = "error"


class GroundedAnswerServiceError(RuntimeError):
    """Raised when grounded answer generation cannot complete safely."""

    def __init__(
        self,
        message: str = "",
        *,
        reason: str = "generation_failed",
        provider_called: bool = False,
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.provider_called = provider_called


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise LlmValidationError(f"{field_name} must not be empty.")
    return normalized


def _normalize_optional_string(value: str | None) -> str | None:
    if value is None:
        return None

    normalized = value.strip()
    return normalized or None


def _validate_evidence_count(value: int) -> int:
    if isinstance(value, bool) or value < 0:
        raise LlmValidationError("evidence_count must be a non-negative integer.")
    return value


@dataclass(frozen=True, slots=True)
class GroundedAnswerResult:
    """Result returned by the grounded answer service."""

    request_id: str
    trace_id: str
    query: str
    status: GroundedAnswerStatus
    answer: str
    evidence_count: int
    citations: Sequence[str] = field(default_factory=tuple)
    provider_name: str | None = None
    model_name: str | None = None
    model_version: str | None = None
    prompt_version: str | None = None
    finish_reason: str | None = None
    usage: Mapping[str, int] = field(default_factory=dict)
    generation_latency_ms: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    available_citations: Sequence[str] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _require_non_empty(self.request_id, "request_id"))
        object.__setattr__(self, "trace_id", _require_non_empty(self.trace_id, "trace_id"))
        object.__setattr__(self, "query", _require_non_empty(self.query, "query"))
        object.__setattr__(self, "status", GroundedAnswerStatus(self.status))
        object.__setattr__(self, "answer", _require_non_empty(self.answer, "answer"))
        object.__setattr__(
            self,
            "evidence_count",
            _validate_evidence_count(self.evidence_count),
        )

        citations = tuple(_require_non_empty(citation, "citation") for citation in self.citations)
        object.__setattr__(self, "citations", citations)
        object.__setattr__(
            self,
            "available_citations",
            tuple(
                _require_non_empty(citation, "citation")
                for citation in self.available_citations
            ),
        )

        for field_name in (
            "provider_name",
            "model_name",
            "model_version",
            "prompt_version",
            "finish_reason",
        ):
            value = getattr(self, field_name)
            object.__setattr__(
                self,
                field_name,
                _normalize_optional_string(value),
            )

        if self.generation_latency_ms is not None and self.generation_latency_ms < 0:
            raise LlmValidationError(
                "generation_latency_ms must be non-negative when provided."
            )

        object.__setattr__(self, "usage", dict(self.usage))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def has_answer(self) -> bool:
        """Return whether this result contains a generated answer."""
        return self.status is GroundedAnswerStatus.OK

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable result payload."""
        return {
            "request_id": self.request_id,
            "trace_id": self.trace_id,
            "query": self.query,
            "status": self.status.value,
            "answer": self.answer,
            "evidence_count": self.evidence_count,
            "citations": list(self.citations),
            "available_citations": list(self.available_citations),
            "provider_name": self.provider_name,
            "model_name": self.model_name,
            "model_version": self.model_version,
            "prompt_version": self.prompt_version,
            "finish_reason": self.finish_reason,
            "usage": dict(self.usage),
            "generation_latency_ms": self.generation_latency_ms,
            "metadata": dict(self.metadata),
        }


def citation_label(index: int) -> str:
    """Return stable prompt citation label for one retrieved evidence record."""
    if isinstance(index, bool) or index <= 0:
        raise LlmValidationError("citation index must be a positive integer.")

    return f"[{index}]"


def _metadata_from_document(document: RetrievedDocument) -> dict[str, Any]:
    """Return prompt metadata with citation and source lineage."""
    metadata = dict(document.metadata)
    citation = document.citation

    citation_fields = {
        "source_project": citation.source_project,
        "source_system": citation.source_system,
        "source_entity": citation.source_entity,
        "source_record_id": citation.source_record_id,
        "chunk_hash": citation.chunk_hash,
        "event_timestamp": (
            citation.event_timestamp.isoformat()
            if citation.event_timestamp is not None
            else None
        ),
    }

    for key, value in citation_fields.items():
        if value is not None and key not in metadata:
            metadata[key] = value

    metadata["document_id"] = document.document_id
    metadata["score"] = document.score

    if document.rerank_score is not None:
        metadata["rerank_score"] = document.rerank_score

    if document.rerank_explanation is not None:
        metadata["rerank_explanation"] = document.rerank_explanation

    return metadata


def retrieved_document_to_prompt_evidence(
    *,
    document: RetrievedDocument,
    index: int,
) -> RetrievedEvidenceForPrompt:
    """Convert one retrieved API document into prompt evidence."""
    score = document.rerank_score if document.rerank_score is not None else document.score

    return RetrievedEvidenceForPrompt(
        document_id=document.document_id,
        text=document.text,
        citation=citation_label(index),
        score=score,
        metadata=_metadata_from_document(document),
    )


def build_prompt_evidence(
    results: Sequence[RetrievedDocument],
) -> tuple[RetrievedEvidenceForPrompt, ...]:
    """Convert retrieved documents into ordered grounded prompt evidence."""
    return tuple(
        retrieved_document_to_prompt_evidence(document=document, index=index)
        for index, document in enumerate(results, start=1)
    )


def build_insufficient_evidence_answer(
    *,
    retrieval_response: RetrieveResponse,
    prompt_template: PromptTemplate,
    reason: str = EMPTY_RETRIEVAL_REASON,
    evidence_dropped_for_size: int | None = None,
) -> GroundedAnswerResult:
    """Return deterministic insufficient-evidence result without provider call."""
    size_metadata = (
        {}
        if evidence_dropped_for_size is None
        else {"evidence_dropped_for_size": evidence_dropped_for_size}
    )
    return GroundedAnswerResult(
        request_id=retrieval_response.request_id,
        trace_id=retrieval_response.trace_id,
        query=retrieval_response.query,
        status=GroundedAnswerStatus.INSUFFICIENT_EVIDENCE,
        answer=prompt_template.insufficient_evidence_message,
        evidence_count=0,
        citations=(),
        prompt_version=prompt_template.version,
        metadata={
            "retrieval_status": retrieval_response.status,
            "retrieval_total_results": retrieval_response.total_results,
            "provider_called": False,
            "reason": reason,
            **size_metadata,
        },
    )


def build_generated_answer_result(
    *,
    retrieval_response: RetrieveResponse,
    generation_result: LlmGenerationResult,
    evidence: Sequence[RetrievedEvidenceForPrompt],
    grounding_validation: Mapping[str, Any],
    insufficient_evidence_message: str = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    evidence_dropped_for_size: int = 0,
) -> GroundedAnswerResult:
    """Build the answer service result from provider output and its validation.

    Supported output is returned with the labels it used. When the provider
    declined, the fixed insufficient-evidence message is returned. Any other
    output is withheld: the result carries a fixed sentence and reason codes,
    never the provider text.
    """
    validation = dict(grounding_validation)
    available_citations = tuple(record.citation for record in evidence)
    outcome = validation.get("outcome")
    metadata: dict[str, Any] = {
        "retrieval_status": retrieval_response.status,
        "retrieval_total_results": retrieval_response.total_results,
        "llm_metadata": dict(generation_result.metadata),
        "evidence_document_ids": [record.document_id for record in evidence],
        "grounding_validation": validation,
        "evidence_dropped_for_size": evidence_dropped_for_size,
    }
    citations: tuple[str, ...] = ()

    if outcome == OUTCOME_SUPPORTED and validation.get("is_supported") is True:
        status = GroundedAnswerStatus.OK
        answer = generation_result.content
        citations = tuple(
            label
            for label in validation.get("citations_in_answer", ())
            if label in available_citations
        )
    elif outcome == OUTCOME_INSUFFICIENT_EVIDENCE:
        status = GroundedAnswerStatus.INSUFFICIENT_EVIDENCE
        answer = insufficient_evidence_message
        metadata.update(provider_called=True, reason=PROVIDER_DECLINED_REASON)
    else:
        status = GroundedAnswerStatus.ERROR
        answer = WITHHELD_ANSWER_MESSAGE
        metadata.update(provider_called=True, reason=GROUNDING_REJECTED_REASON)

    return GroundedAnswerResult(
        request_id=retrieval_response.request_id,
        trace_id=retrieval_response.trace_id,
        query=retrieval_response.query,
        status=status,
        answer=answer,
        evidence_count=len(evidence),
        citations=citations,
        available_citations=available_citations,
        provider_name=generation_result.provider_name,
        model_name=generation_result.model_name,
        model_version=generation_result.model_version,
        prompt_version=generation_result.prompt_version,
        finish_reason=generation_result.finish_reason.value,
        usage=generation_result.usage.to_dict(),
        generation_latency_ms=generation_result.latency_ms,
        metadata=metadata,
    )


def generate_grounded_answer(
    *,
    retrieval_response: RetrieveResponse,
    provider: LlmProvider,
    prompt_template: PromptTemplate | None = None,
    prompt_config_path: Path = DEFAULT_ANSWER_PROMPT_CONFIG_PATH,
    prompt_template_name: str = DEFAULT_PROMPT_TEMPLATE_NAME,
    insufficient_evidence_reason: str = EMPTY_RETRIEVAL_REASON,
) -> GroundedAnswerResult:
    """Generate a grounded answer from retrieved evidence.

    Empty retrieval never calls the provider. Non-empty retrieval builds a
    grounded prompt and calls the injected provider. Provider output that
    cannot be verified against the evidence it cites is withheld, not raised.
    Evidence or a prompt that the prompt model rejects is a service error, never
    an unhandled one. Evidence that does not fit the prompt is dropped as whole
    blocks from the end; only the blocks in the prompt are checked and offered
    as citations, and when not even the first block fits the provider is not
    called.
    """
    active_template = prompt_template or load_prompt_template(
        prompt_config_path,
        template_name=prompt_template_name,
    )

    try:
        evidence = build_prompt_evidence(retrieval_response.results)
    except LlmValidationError as exc:
        raise GroundedAnswerServiceError(
            f"Prompt evidence was rejected: {exc}",
            reason=PROMPT_REJECTED_REASON,
        ) from exc

    if not evidence:
        return build_insufficient_evidence_answer(
            retrieval_response=retrieval_response,
            prompt_template=active_template,
            reason=insufficient_evidence_reason,
        )

    try:
        provider_available = provider.is_available()
    except LlmProviderError as exc:
        raise GroundedAnswerServiceError(
            f"LLM provider availability check failed: {provider.provider_key}",
            reason="provider_unavailable",
        ) from exc

    if not provider_available:
        raise GroundedAnswerServiceError(
            f"LLM provider is unavailable: {provider.provider_key}",
            reason="provider_unavailable",
        )

    try:
        prompt = build_grounded_prompt(
            template=active_template,
            request_id=retrieval_response.request_id,
            question=retrieval_response.query,
            evidence=evidence,
            trace_id=retrieval_response.trace_id,
        )
        generation_request = prompt.to_generation_request()
    except LlmValidationError as exc:
        raise GroundedAnswerServiceError(
            f"Prompt could not be built: {exc}",
            reason=PROMPT_REJECTED_REASON,
        ) from exc

    evidence = evidence[: prompt.evidence_count]
    dropped_for_size = int(prompt.metadata.get("evidence_dropped_for_size", 0))

    if not evidence:
        return build_insufficient_evidence_answer(
            retrieval_response=retrieval_response,
            prompt_template=active_template,
            reason=EVIDENCE_TOO_LARGE_REASON,
            evidence_dropped_for_size=dropped_for_size,
        )

    try:
        if isinstance(provider, EvidenceAnswerProvider):
            # A provider that answers from the records themselves, not the prompt.
            generation_result = provider.generate_from_evidence(
                generation_request,
                question=retrieval_response.query,
                evidence=evidence,
            )
        else:
            generation_result = provider.generate(generation_request)
    except LlmProviderError as exc:
        # The cause goes to the server log only; the client gets a fixed sentence.
        raise GroundedAnswerServiceError(
            f"LLM generation failed: {provider.provider_key}: {exc}",
            reason=(
                "provider_unavailable"
                if isinstance(exc, LlmProviderUnavailableError)
                else "generation_failed"
            ),
            provider_called=True,
        ) from exc

    grounding_validation = validate_generated_answer(
        answer=generation_result.content,
        evidence=evidence,
        insufficient_evidence_message=active_template.insufficient_evidence_message,
    )

    return build_generated_answer_result(
        retrieval_response=retrieval_response,
        generation_result=generation_result,
        evidence=evidence,
        grounding_validation=grounding_validation.to_metadata(),
        evidence_dropped_for_size=dropped_for_size,
        insufficient_evidence_message=active_template.insufficient_evidence_message,
    )
