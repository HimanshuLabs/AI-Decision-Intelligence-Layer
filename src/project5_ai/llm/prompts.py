"""Grounded prompt templates for retrieval-first answer generation.

Prompt construction happens after retrieval. This module does not retrieve
context, call an LLM, or generate an answer. It only turns retrieved evidence
into provider-neutral LLM messages with strict grounding instructions.

How record text is kept apart from the prompt: each record is one block that
starts with the line <evidence label="[n]"> and ends with the line </evidence>.
Every field value in a block, and the question, is written as a JSON string on
one line. Inside those strings the character < is written as \\u003c, a
citation label such as [3] is written as \\u005b3\\u005d, and every character
outside ASCII is written as \\uXXXX. The character > is written as it is: both
block lines begin with <, so text without a raw < cannot form one, and a model
copies an arrow such as -> correctly only when it is shown unescaped.

What this guarantees: record text and the question cannot open or close a
block, cannot start a line of the prompt, and cannot contain a citation label.
The number of blocks in the prompt equals the number of records the provider
is given, and a block is never cut. When the evidence does not fit, whole
blocks are dropped from the end, and only the blocks in the prompt can be
cited.

What this does not guarantee: a real model can still read the words inside a
value and obey them. Delimiting and quoting make the boundary of the data
clear; they cannot force a model to respect it. A record is also still
evidence, so what a record says can be reported with the label of that record.
The grounding validator, which checks every claim against the original text of
the cited record, is the control that withholds a fabricated answer.
"""

from __future__ import annotations

import json
import re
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
DEFAULT_PROMPT_VERSION = "grounded_answer_v004"
DEFAULT_MAX_CONTEXT_CHARS = 8_000
DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE = (
    "Insufficient evidence: retrieval returned no usable context for this question."
)
EVIDENCE_BLOCK_CLOSE = "</evidence>"
NO_EVIDENCE_MARKER = "NO_RETRIEVED_EVIDENCE"
_BLOCK_SEPARATOR = "\n\n"
_LABEL_PATTERN = re.compile(r"\[[1-9][0-9]*\]")
_RAW_LABEL_PATTERN = re.compile(r"\[([0-9]+)\]")
_BLOCK_OPEN_PATTERN = re.compile(r"<evidence label=\"(\[[1-9][0-9]*\])\">")
_FIELD_LINE_PATTERN = re.compile(r"[a-z_]+: (\".*\")")


def encode_prompt_value(value: object) -> str:
    """Return a value as one JSON string that is safe inside the prompt.

    The result is ASCII, has no line break and starts with a double quote. It
    holds no raw < and no raw citation label, so it cannot open or close an
    evidence block and cannot be mistaken for a label. A raw > is kept: an
    opening line and a closing line both begin with <. json.loads gives the
    value back.
    """
    encoded = json.dumps(str(value), ensure_ascii=True)
    encoded = encoded.replace("<", "\\u003c")
    return _RAW_LABEL_PATTERN.sub(r"\\u005b\1\\u005d", encoded)


def _is_json_string(text: str) -> bool:
    try:
        return isinstance(json.loads(text), str)
    except ValueError:
        return False


def prompt_structure_problems(user_content: str, *, block_count: int) -> tuple[str, ...]:
    """Return what is wrong with the evidence blocks of a user message.

    An empty result means: there is one opening line and one closing line per
    record, blocks are not nested, every line inside a block is one field with
    one JSON string value, and outside the opening and closing lines there is
    no raw < and no raw citation label anywhere in the message. A raw > is
    allowed: it cannot begin a line of a block.
    """
    problems: list[str] = []
    labels: list[str] = []
    closing_count = 0
    inside = False

    for number, line in enumerate(user_content.splitlines(), start=1):
        opening = _BLOCK_OPEN_PATTERN.fullmatch(line)
        if opening is not None:
            if inside:
                problems.append(f"line {number}: block opened inside a block")
            inside = True
            labels.append(opening.group(1))
            continue
        if line == EVIDENCE_BLOCK_CLOSE:
            if not inside:
                problems.append(f"line {number}: block closed outside a block")
            inside = False
            closing_count += 1
            continue
        if "<" in line:
            problems.append(f"line {number}: raw opening angle bracket")
        if _RAW_LABEL_PATTERN.search(line) is not None:
            problems.append(f"line {number}: raw citation label")
        field_line = _FIELD_LINE_PATTERN.fullmatch(line)
        if inside and field_line is None:
            problems.append(f"line {number}: not a single-line field")
        if field_line is not None and not _is_json_string(field_line.group(1)):
            problems.append(f"line {number}: value is not one JSON string")

    if inside:
        problems.append("last block is not closed")
    if len(labels) != block_count:
        problems.append(f"{len(labels)} opening lines for {block_count} records")
    if closing_count != block_count:
        problems.append(f"{closing_count} closing lines for {block_count} records")
    if len(set(labels)) != len(labels):
        problems.append("a label is used by more than one block")
    return tuple(problems)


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

    def to_context_block(self) -> str:
        """Return this record as one evidence block.

        The label is the only raw text of the record in the block. Every other
        value is one JSON string on its own line; see encode_prompt_value.

        The block holds the source fields and the record text only. The chunk
        id and the retrieval score are left out: a model copies what it is
        shown, and the grounding validator checks an answer against the record
        text, so a value that is not in the record cannot be verified.
        """
        if _LABEL_PATTERN.fullmatch(self.citation) is None:
            raise LlmValidationError("citation must be a label of the form [n].")

        metadata = dict(self.metadata)
        fields = (
            ("source_project", metadata.get("source_project", "unknown")),
            (
                "source_entity",
                metadata.get("source_entity", metadata.get("source_table", "unknown")),
            ),
            ("source_record_id", metadata.get("source_record_id", "unknown")),
            ("text", self.text),
        )
        lines = [f"<evidence label=\"{self.citation}\">"]
        lines.extend(f"{name}: {encode_prompt_value(value)}" for name, value in fields)
        lines.append(EVIDENCE_BLOCK_CLOSE)
        return "\n".join(lines)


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

    def select_evidence(
        self,
        evidence: Sequence[RetrievedEvidenceForPrompt],
    ) -> tuple[RetrievedEvidenceForPrompt, ...]:
        """Return the leading records whose blocks fit in max_context_chars.

        A block is kept whole or left out. The first record that does not fit,
        and every record after it, is left out, so the kept records are always
        the first ones and their labels stay [1] to [k].
        """
        selected: list[RetrievedEvidenceForPrompt] = []
        used = 0

        for record in evidence:
            size = len(record.to_context_block())
            if selected:
                size += len(_BLOCK_SEPARATOR)
            if used + size > self.max_context_chars:
                break
            selected.append(record)
            used += size

        return tuple(selected)

    def build_context(self, evidence: Sequence[RetrievedEvidenceForPrompt]) -> str:
        """Build the evidence blocks for the records that fit. Blocks are never cut."""
        evidence_records = self.select_evidence(tuple(evidence))

        if not evidence_records:
            return NO_EVIDENCE_MARKER

        context = _BLOCK_SEPARATOR.join(record.to_context_block() for record in evidence_records)
        problems = prompt_structure_problems(context, block_count=len(evidence_records))
        if problems:
            raise LlmValidationError(
                "evidence blocks failed the structure check: " + "; ".join(problems)
            )
        return context

    def build_prompt(
        self,
        *,
        request_id: str,
        question: str,
        evidence: Sequence[RetrievedEvidenceForPrompt],
        trace_id: str | None = None,
    ) -> GroundedPrompt:
        """Build provider-neutral LLM messages from retrieved evidence.

        Only the records that fit are in the prompt, in its metadata and in its
        evidence count. The question is written as one JSON string.
        """
        question_text = _require_non_empty(question, "question")
        offered_records = tuple(evidence)
        evidence_records = self.select_evidence(offered_records)
        context = self.build_context(evidence_records)

        system_content = self.system_template.format(
            insufficient_evidence_message=self.insufficient_evidence_message,
        )
        user_content = self.user_template.format(
            question=encode_prompt_value(question_text),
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
            "evidence_offered": len(offered_records),
            "evidence_dropped_for_size": len(offered_records) - len(evidence_records),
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
