"""Grounded prompt templates for retrieval-first answer generation.

Prompt construction happens after retrieval. This module does not retrieve
context, call an LLM, or generate an answer. It only turns retrieved evidence
into provider-neutral LLM messages with strict grounding instructions.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from project5_ai.llm.base import (
    DEFAULT_LLM_MAX_OUTPUT_TOKENS,
    DEFAULT_LLM_TEMPERATURE,
    MAX_LLM_OUTPUT_TOKENS,
    MAX_LLM_TEMPERATURE,
    LlmGenerationRequest,
    LlmMessage,
    LlmRole,
    LlmValidationError,
)

DEFAULT_PROMPT_TEMPLATE_NAME = "grounded_answer"
DEFAULT_PROMPT_VERSION = "grounded_answer_v001"
DEFAULT_MAX_CONTEXT_CHARS = 8_000
DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence: retrieval returned no usable context for this question."
)


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise LlmValidationError(f"{field_name} must not be empty.")
    return normalized


def _validate_temperature(value: float) -> float:
    temperature = float(value)
    if not 0.0 <= temperature <= MAX_LLM_TEMPERATURE:
        raise LlmValidationError(
            f"temperature must be between 0.0 and {MAX_LLM_TEMPERATURE}."
        )
    return temperature


def _validate_max_output_tokens(value: int) -> int:
    if isinstance(value, bool) or value <= 0:
        raise LlmValidationError("max_output_tokens must be a positive integer.")
    if value > MAX_LLM_OUTPUT_TOKENS:
        raise LlmValidationError(
            f"max_output_tokens must be <= {MAX_LLM_OUTPUT_TOKENS}."
        )
    return value


def _validate_max_context_chars(value: int) -> int:
    if isinstance(value, bool) or value <= 0:
        raise LlmValidationError("max_context_chars must be a positive integer.")
    return value


@dataclass(frozen=True, slots=True)
class RetrievedEvidenceForPrompt:
    """One retrieved evidence record used to build a grounded prompt."""

    document_id: str
    text: str
    citation: str
    score: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "citation", _require_non_empty(self.citation, "citation"))

        if self.score is not None and self.score < 0:
            raise LlmValidationError("score must be non-negative when provided.")

        object.__setattr__(self, "metadata", dict(self.metadata))

    def to_context_block(self, index: int) -> str:
        """Return a deterministic context block for prompt injection."""
        score_text = "unknown" if self.score is None else f"{self.score:.6f}"
        metadata = dict(self.metadata)

        source_project = metadata.get("source_project", "unknown")
        source_entity = metadata.get("source_entity", metadata.get("source_table", "unknown"))
        source_record_id = metadata.get("source_record_id", "unknown")

        return (
            f"[{index}] document_id={self.document_id}\n"
            f"citation={self.citation}\n"
            f"score={score_text}\n"
            f"source_project={source_project}\n"
            f"source_entity={source_entity}\n"
            f"source_record_id={source_record_id}\n"
            f"text={self.text}"
        )


@dataclass(frozen=True, slots=True)
class PromptTemplate:
    """Versioned prompt template with cost and grounding controls."""

    name: str
    version: str
    system_template: str
    user_template: str
    temperature: float = DEFAULT_LLM_TEMPERATURE
    max_output_tokens: int = DEFAULT_LLM_MAX_OUTPUT_TOKENS
    max_context_chars: int = DEFAULT_MAX_CONTEXT_CHARS
    insufficient_evidence_message: str = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE

    def __post_init__(self) -> None:
        object.__setattr__(self, "name", _require_non_empty(self.name, "name"))
        object.__setattr__(self, "version", _require_non_empty(self.version, "version"))
        object.__setattr__(
            self,
            "system_template",
            _require_non_empty(self.system_template, "system_template"),
        )
        object.__setattr__(
            self,
            "user_template",
            _require_non_empty(self.user_template, "user_template"),
        )
        object.__setattr__(self, "temperature", _validate_temperature(self.temperature))
        object.__setattr__(
            self,
            "max_output_tokens",
            _validate_max_output_tokens(self.max_output_tokens),
        )
        object.__setattr__(
            self,
            "max_context_chars",
            _validate_max_context_chars(self.max_context_chars),
        )
        object.__setattr__(
            self,
            "insufficient_evidence_message",
            _require_non_empty(
                self.insufficient_evidence_message,
                "insufficient_evidence_message",
            ),
        )

    def build_context(self, evidence: Sequence[RetrievedEvidenceForPrompt]) -> str:
        """Build bounded context from retrieved evidence records."""
        evidence_records = tuple(evidence)

        if not evidence_records:
            return "NO_RETRIEVED_EVIDENCE"

        context = "\n\n".join(
            record.to_context_block(index=index)
            for index, record in enumerate(evidence_records, start=1)
        )

        if len(context) <= self.max_context_chars:
            return context

        truncation_notice = "\n\n[context_truncated=true]"
        limit = max(0, self.max_context_chars - len(truncation_notice))
        return context[:limit].rstrip() + truncation_notice

    def build_prompt(
        self,
        *,
        request_id: str,
        question: str,
        evidence: Sequence[RetrievedEvidenceForPrompt],
        trace_id: str | None = None,
    ) -> GroundedPrompt:
        """Build provider-neutral LLM messages from retrieved evidence."""
        question_text = _require_non_empty(question, "question")
        evidence_records = tuple(evidence)
        context = self.build_context(evidence_records)

        system_content = self.system_template.format(
            insufficient_evidence_message=self.insufficient_evidence_message,
        )
        user_content = self.user_template.format(
            question=question_text,
            context=context,
            evidence_count=len(evidence_records),
            insufficient_evidence_message=self.insufficient_evidence_message,
        )

        evidence_references: list[dict[str, str]] = []

        for record in evidence_records:
            reference = {
                "citation": record.citation,
                "document_id": record.document_id,
            }

            for metadata_key in (
                "source_project",
                "source_system",
                "source_entity",
                "source_record_id",
                "domain_tag",
            ):
                value = record.metadata.get(metadata_key)

                if isinstance(value, str) and value.strip():
                    reference[metadata_key] = value.strip()

            evidence_references.append(reference)

        metadata: dict[str, Any] = {
            "template_name": self.name,
            "prompt_version": self.version,
            "evidence_count": len(evidence_records),
            "has_evidence": bool(evidence_records),
            "max_context_chars": self.max_context_chars,
            "evidence_references": evidence_references,
        }

        if trace_id is not None:
            metadata["trace_id"] = _require_non_empty(trace_id, "trace_id")

        return GroundedPrompt(
            request_id=request_id,
            prompt_version=self.version,
            messages=(
                LlmMessage(role=LlmRole.SYSTEM, content=system_content),
                LlmMessage(role=LlmRole.USER, content=user_content),
            ),
            temperature=self.temperature,
            max_output_tokens=self.max_output_tokens,
            metadata=metadata,
        )


@dataclass(frozen=True, slots=True)
class GroundedPrompt:
    """Built prompt ready to pass into an LLM provider."""

    request_id: str
    prompt_version: str
    messages: Sequence[LlmMessage]
    temperature: float
    max_output_tokens: int
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "request_id", _require_non_empty(self.request_id, "request_id"))
        object.__setattr__(
            self,
            "prompt_version",
            _require_non_empty(self.prompt_version, "prompt_version"),
        )

        messages = tuple(self.messages)
        if not messages:
            raise LlmValidationError("messages must not be empty.")
        object.__setattr__(self, "messages", messages)
        object.__setattr__(self, "temperature", _validate_temperature(self.temperature))
        object.__setattr__(
            self,
            "max_output_tokens",
            _validate_max_output_tokens(self.max_output_tokens),
        )
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def evidence_count(self) -> int:
        """Return number of retrieved evidence records used in the prompt."""
        value = self.metadata.get("evidence_count", 0)
        return int(value)

    @property
    def has_evidence(self) -> bool:
        """Return whether this prompt contains retrieved evidence."""
        return bool(self.metadata.get("has_evidence", False))

    def to_generation_request(self) -> LlmGenerationRequest:
        """Convert this prompt to a provider-neutral generation request."""
        return LlmGenerationRequest(
            request_id=self.request_id,
            prompt_version=self.prompt_version,
            messages=self.messages,
            max_output_tokens=self.max_output_tokens,
            temperature=self.temperature,
            metadata=self.metadata,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable prompt payload."""
        return {
            "request_id": self.request_id,
            "prompt_version": self.prompt_version,
            "messages": [message.to_dict() for message in self.messages],
            "temperature": self.temperature,
            "max_output_tokens": self.max_output_tokens,
            "metadata": dict(self.metadata),
        }


def prompt_template_from_mapping(
    name: str,
    payload: Mapping[str, Any],
) -> PromptTemplate:
    """Build a PromptTemplate from a YAML mapping."""
    return PromptTemplate(
        name=name,
        version=str(payload.get("version", DEFAULT_PROMPT_VERSION)),
        system_template=str(payload["system_template"]),
        user_template=str(payload["user_template"]),
        temperature=float(payload.get("temperature", DEFAULT_LLM_TEMPERATURE)),
        max_output_tokens=int(
            payload.get("max_output_tokens", DEFAULT_LLM_MAX_OUTPUT_TOKENS)
        ),
        max_context_chars=int(payload.get("max_context_chars", DEFAULT_MAX_CONTEXT_CHARS)),
        insufficient_evidence_message=str(
            payload.get(
                "insufficient_evidence_message",
                DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
            )
        ),
    )


def load_prompt_template(
    path: Path,
    template_name: str = DEFAULT_PROMPT_TEMPLATE_NAME,
) -> PromptTemplate:
    """Load one prompt template from YAML."""
    if not path.exists():
        raise FileNotFoundError(path)

    payload = yaml.safe_load(path.read_text(encoding="utf-8"))

    if not isinstance(payload, dict):
        raise LlmValidationError("prompt config must be a mapping.")

    templates = payload.get("templates")
    if not isinstance(templates, dict):
        raise LlmValidationError("prompt config must contain a templates mapping.")

    template_payload = templates.get(template_name)
    if not isinstance(template_payload, dict):
        raise LlmValidationError(f"prompt template not found: {template_name}")

    return prompt_template_from_mapping(name=template_name, payload=template_payload)


def build_grounded_prompt(
    *,
    template: PromptTemplate,
    request_id: str,
    question: str,
    evidence: Sequence[RetrievedEvidenceForPrompt],
    trace_id: str | None = None,
) -> GroundedPrompt:
    """Build a grounded prompt using a versioned template."""
    return template.build_prompt(
        request_id=request_id,
        question=question,
        evidence=evidence,
        trace_id=trace_id,
    )
