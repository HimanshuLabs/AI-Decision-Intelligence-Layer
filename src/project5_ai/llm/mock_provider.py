"""Deterministic local LLM provider for tests and offline development.

This provider does not call a model backend, network service, paid API, or local
model server. It returns a concise deterministic answer from structured evidence
references supplied by the grounded prompt builder. It never serializes prompt
messages into answer output.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from project5_ai.display_names import repository_name
from project5_ai.llm.base import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderUnavailableError,
    LlmTokenUsage,
)

MOCK_LLM_PROVIDER_NAME = "mock"
MOCK_LLM_MODEL_NAME = "mock-grounded-llm"
MOCK_LLM_MODEL_VERSION = "local-v001"
EVIDENCE_REFERENCES_METADATA_KEY = "evidence_references"


def estimate_token_count(text: str) -> int:
    """Return a deterministic lightweight token estimate."""
    return len(text.split())


def truncate_to_token_budget(text: str, max_tokens: int) -> tuple[str, bool]:
    """Truncate text to a simple word budget."""
    words = text.split()

    if len(words) <= max_tokens:
        return text, False

    return " ".join(words[:max_tokens]), True


def _optional_string(value: Any) -> str | None:
    """Return a stripped non-empty string, otherwise None."""
    if not isinstance(value, str):
        return None

    normalized = value.strip()
    return normalized or None


def _first_evidence_reference(
    metadata: Mapping[str, Any],
) -> dict[str, str] | None:
    """Return the first safe structured evidence reference, if available."""
    raw_references = metadata.get(EVIDENCE_REFERENCES_METADATA_KEY)

    if not isinstance(raw_references, list):
        return None

    for raw_reference in raw_references:
        if not isinstance(raw_reference, Mapping):
            continue

        citation = _optional_string(raw_reference.get("citation"))
        document_id = _optional_string(raw_reference.get("document_id"))
        source_record_id = _optional_string(raw_reference.get("source_record_id"))

        if citation is None or (document_id is None and source_record_id is None):
            continue

        reference = {
            "citation": citation,
            "document_id": document_id or "",
            "source_record_id": source_record_id or "",
        }

        for field_name in (
            "source_project",
            "source_system",
            "source_entity",
            "domain_tag",
        ):
            value = _optional_string(raw_reference.get(field_name))

            if value is not None:
                reference[field_name] = value

        return reference

    return None


def _build_mock_answer_content(
    evidence_reference: Mapping[str, str] | None,
) -> str:
    """Build a concise citation-valid deterministic mock answer."""
    if evidence_reference is None:
        return "Mock grounded answer: No structured evidence reference is available."

    citation = evidence_reference["citation"]
    source_record_id = evidence_reference.get("source_record_id")
    document_id = evidence_reference.get("document_id")
    source_project = evidence_reference.get("source_project")

    if source_record_id:
        evidence_target = f"source record {source_record_id}"
    else:
        evidence_target = f"document {document_id}"

    source_suffix = f" from {repository_name(source_project)}" if source_project else ""

    return (
        "Mock grounded answer: Highest-ranked evidence identifies "
        f"{evidence_target}{source_suffix}. {citation}"
    )


@dataclass(frozen=True, slots=True)
class MockLlmProvider(LlmProvider):
    """Deterministic provider used by tests and local no-cost development."""

    model: str = MOCK_LLM_MODEL_NAME
    version: str = MOCK_LLM_MODEL_VERSION
    available: bool = True

    @property
    def provider_name(self) -> str:
        """Return provider name."""
        return MOCK_LLM_PROVIDER_NAME

    @property
    def model_name(self) -> str:
        """Return mock model name."""
        return self.model

    @property
    def model_version(self) -> str:
        """Return mock model version."""
        return self.version

    def is_available(self) -> bool:
        """Return whether this mock provider is enabled."""
        return self.available

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        """Return a deterministic answer without serializing prompt messages."""
        if not self.available:
            raise LlmProviderUnavailableError("Mock LLM provider is not available.")

        started_at = perf_counter()
        evidence_reference = _first_evidence_reference(request.metadata)
        raw_content = _build_mock_answer_content(evidence_reference)

        content, was_truncated = truncate_to_token_budget(
            text=raw_content,
            max_tokens=request.max_output_tokens,
        )

        input_tokens = sum(
            estimate_token_count(message.content) for message in request.messages
        )
        output_tokens = estimate_token_count(content)
        finish_reason = LlmFinishReason.LENGTH if was_truncated else LlmFinishReason.STOP
        latency_ms = (perf_counter() - started_at) * 1000

        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=content,
            finish_reason=finish_reason,
            usage=LlmTokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            latency_ms=latency_ms,
            metadata={
                "mock": True,
                "message_count": len(request.messages),
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
                "truncated": was_truncated,
                "structured_evidence_reference_used": evidence_reference is not None,
            },
        )
