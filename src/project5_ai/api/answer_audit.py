"""Structured audit payload helpers for grounded answer responses.

Audit events must make answer behavior replayable without logging answer text,
retrieved evidence text, prompts, secrets, or bulky provider payloads.

The counts of one answer, from the search to the prompt:

- relevance_gate.retrieved: results the search returned.
- relevance_gate.usable: results the relevance gate kept.
- retrieval_total_results: results left after the gate and min_score, which is
  what the prompt builder was offered.
- evidence_dropped_for_size: offered results that did not fit the prompt.
- total_results and evidence_count: results in the prompt and in the response.

So a record whose retrieval_status is "empty" still shows whether the search
found nothing, the gate refused everything, or nothing fitted the prompt.

The query and the two IDs come from the client. The query is kept whole,
because the record exists so that an answer can be replayed, and request
validation already limits it to 2,000 characters; query_length gives its
length. The two IDs are cut to the same limit as in the failure log. The
failure log itself cuts the query.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.errors import LOG_ID_LIMIT, capped_text
from project5_ai.api.schemas import AnswerRequest, AnswerResponse

ANSWER_AUDIT_SUCCESS_EVENT = "answer.completed"
ANSWER_AUDIT_FAILURE_EVENT = "answer.failed"
ANSWER_AUDIT_WITHHELD_EVENT = "answer.withheld"
WITHHELD_ANSWER_STATUS = "error"
RELEVANCE_GATE_COUNT_KEYS = (
    "retrieved",
    "usable",
    "dropped_below_floor",
    "dropped_non_positive_score",
)


def _client_text_fields(*, request_id: str, trace_id: str, query: str) -> dict[str, Any]:
    """Return the client-supplied texts of a record: the IDs cut, the query whole."""
    return {
        "request_id": capped_text(request_id, LOG_ID_LIMIT),
        "trace_id": capped_text(trace_id, LOG_ID_LIMIT),
        "query": query,
        "query_length": len(query),
    }


def _relevance_gate_counts(answer_metadata: Mapping[str, Any]) -> dict[str, int] | None:
    """Return the four counts of the relevance gate, or None when it did not run."""
    gate = answer_metadata.get("relevance_gate")
    if not isinstance(gate, Mapping):
        return None
    return {
        key: gate[key]
        for key in RELEVANCE_GATE_COUNT_KEYS
        if isinstance(gate.get(key), int) and not isinstance(gate.get(key), bool)
    }


def _optional_count(value: object) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return None


def _safe_metadata_mapping(value: object) -> dict[str, Any]:
    """Return a shallow dict for mapping metadata."""
    if isinstance(value, Mapping):
        return dict(value)
    return {}


def _grounding_validation_summary(answer_metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Return safe grounding validation metadata for audit logs."""
    validation = _safe_metadata_mapping(answer_metadata.get("grounding_validation"))

    return {
        "is_supported": validation.get("is_supported"),
        "citations_in_answer": list(validation.get("citations_in_answer", [])),
        "available_citations": list(validation.get("available_citations", [])),
        "matched_evidence_marker_count": len(
            list(validation.get("matched_evidence_markers", []))
        ),
        "unsupported_reasons": list(validation.get("unsupported_reasons", [])),
    }


def is_withheld_answer(response: AnswerResponse) -> bool:
    """Return whether the generated answer was withheld by grounding validation."""
    return response.answer_status == WITHHELD_ANSWER_STATUS


def withheld_reason_codes(response: AnswerResponse) -> list[str]:
    """Return the reason codes of a withheld answer. They never carry answer text."""
    validation = _safe_metadata_mapping(response.answer_metadata.get("grounding_validation"))
    return [str(reason) for reason in validation.get("unsupported_reasons", [])]


def answer_response_audit_payload(response: AnswerResponse) -> dict[str, Any]:
    """Build a structured audit payload for a completed answer response."""
    answer_metadata = dict(response.answer_metadata)
    evidence_document_ids = list(answer_metadata.get("evidence_document_ids", []))

    return {
        "event": (
            ANSWER_AUDIT_WITHHELD_EVENT
            if is_withheld_answer(response)
            else ANSWER_AUDIT_SUCCESS_EVENT
        ),
        **_client_text_fields(
            request_id=response.request_id,
            trace_id=response.trace_id,
            query=response.query,
        ),
        "retrieval_status": response.status,
        "answer_status": response.answer_status,
        "relevance_gate": _relevance_gate_counts(answer_metadata),
        "retrieval_total_results": _optional_count(answer_metadata.get("retrieval_total_results")),
        "evidence_dropped_for_size": _optional_count(
            answer_metadata.get("evidence_dropped_for_size")
        ),
        "total_results": response.total_results,
        "evidence_count": response.evidence_count,
        "citations": list(response.citations),
        "evidence_document_ids": evidence_document_ids,
        "provider_name": response.provider_name,
        "model_name": response.model_name,
        "model_version": response.model_version,
        "prompt_version": response.prompt_version,
        "finish_reason": response.finish_reason,
        "usage": dict(response.usage),
        "generation_latency_ms": response.generation_latency_ms,
        "provider_called": answer_metadata.get("provider_called"),
        "failure_reason": answer_metadata.get("reason"),
        "grounding_validation": _grounding_validation_summary(answer_metadata),
    }


def answer_failure_audit_payload(
    *,
    request: AnswerRequest,
    context: ApiRequestContext,
    error_code: str,
    error_reason: str,
    error_message: str,
) -> dict[str, Any]:
    """Build a structured audit payload for answer endpoint failures."""
    return {
        "event": ANSWER_AUDIT_FAILURE_EVENT,
        **_client_text_fields(
            request_id=context.request_id,
            trace_id=context.trace_id,
            query=request.query,
        ),
        "requested_provider": request.llm_provider,
        "include_evidence": request.include_evidence,
        "top_k": request.top_k,
        "mode": request.mode,
        "min_score": request.min_score,
        "error_code": error_code,
        "error_reason": error_reason,
        "error_message": error_message,
    }
