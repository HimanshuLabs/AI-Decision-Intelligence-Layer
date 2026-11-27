"""Tests for grounded LLM prompt templates."""

from __future__ import annotations

from pathlib import Path

import pytest

from project5_ai.llm import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    DEFAULT_PROMPT_TEMPLATE_NAME,
    DEFAULT_PROMPT_VERSION,
    LlmGenerationRequest,
    LlmRole,
    LlmValidationError,
    PromptTemplate,
    RetrievedEvidenceForPrompt,
    build_grounded_prompt,
    load_prompt_template,
    prompt_template_from_mapping,
)

PROMPT_CONFIG_PATH = Path("config/prompts.yaml")


def build_template(**overrides) -> PromptTemplate:
    values = {
        "name": "grounded_answer",
        "version": "grounded_answer_v001",
        "temperature": 0.0,
        "max_output_tokens": 512,
        "max_context_chars": 8_000,
        "insufficient_evidence_message": DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
        "system_template": (
            "Use retrieved evidence only. "
            "If missing, say: {insufficient_evidence_message}"
        ),
        "user_template": (
            "Question: {question}\n"
            "Evidence count: {evidence_count}\n"
            "Evidence:\n{context}\n"
            "Fallback: {insufficient_evidence_message}"
        ),
    }
    values.update(overrides)
    return PromptTemplate(**values)


def build_evidence(**overrides) -> RetrievedEvidenceForPrompt:
    values = {
        "document_id": "chunk_project1_evt_sample_001",
        "text": "Real-time-personalization-pipeline streaming event evt_sample_001 viewed sku_001.",
        "citation": "[1]",
        "score": 0.91,
        "metadata": {
            "source_project": "project1",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
        },
    }
    values.update(overrides)
    return RetrievedEvidenceForPrompt(**values)


def test_prompt_template_defaults_are_grounded_and_low_temperature() -> None:
    template = build_template()

    assert template.name == "grounded_answer"
    assert template.version == "grounded_answer_v001"
    assert template.temperature == 0.0
    assert template.max_output_tokens == 512
    assert template.max_context_chars == 8_000
    assert "Insufficient evidence" in template.insufficient_evidence_message


@pytest.mark.parametrize(
    "field_name",
    (
        "name",
        "version",
        "system_template",
        "user_template",
        "insufficient_evidence_message",
    ),
)
def test_prompt_template_rejects_blank_required_fields(field_name: str) -> None:
    with pytest.raises(LlmValidationError, match=f"{field_name} must not be empty"):
        build_template(**{field_name: "   "})


@pytest.mark.parametrize("temperature", (-0.1, 1.1))
def test_prompt_template_rejects_invalid_temperature(temperature: float) -> None:
    with pytest.raises(LlmValidationError, match="temperature must be between"):
        build_template(temperature=temperature)


@pytest.mark.parametrize("max_output_tokens", (0, -1, 4097))
def test_prompt_template_rejects_invalid_max_output_tokens(
    max_output_tokens: int,
) -> None:
    with pytest.raises(LlmValidationError, match="max_output_tokens"):
        build_template(max_output_tokens=max_output_tokens)


def test_prompt_template_rejects_invalid_max_context_chars() -> None:
    with pytest.raises(LlmValidationError, match="max_context_chars"):
        build_template(max_context_chars=0)


def test_retrieved_evidence_context_block_preserves_lineage() -> None:
    evidence = build_evidence()

    block = evidence.to_context_block()

    assert block.splitlines() == [
        "<evidence label=\"[1]\">",
        "source_project: \"project1\"",
        "source_entity: \"events_sample\"",
        "source_record_id: \"evt_sample_001\"",
        "text: \"Real-time-personalization-pipeline streaming event evt_sample_001 viewed "
        "sku_001.\"",
        "</evidence>",
    ]


@pytest.mark.parametrize("field_name", ("document_id", "text", "citation"))
def test_retrieved_evidence_rejects_blank_required_fields(field_name: str) -> None:
    with pytest.raises(LlmValidationError, match=f"{field_name} must not be empty"):
        build_evidence(**{field_name: "   "})


def test_retrieved_evidence_rejects_negative_score() -> None:
    with pytest.raises(LlmValidationError, match="score must be non-negative"):
        build_evidence(score=-0.1)


def test_prompt_context_uses_no_retrieved_evidence_marker_when_empty() -> None:
    template = build_template()

    assert template.build_context(()) == "NO_RETRIEVED_EVIDENCE"


def test_prompt_context_truncates_to_context_guard() -> None:
    template = build_template(max_context_chars=80)
    evidence = build_evidence(text="word " * 100)

    context = template.build_context((evidence,))

    assert context == "NO_RETRIEVED_EVIDENCE"
    assert template.select_evidence((evidence,)) == ()


def test_build_grounded_prompt_with_evidence_creates_system_and_user_messages() -> None:
    template = build_template()
    evidence = (build_evidence(),)

    prompt = build_grounded_prompt(
        template=template,
        request_id="req_prompt_001",
        question="What happened in Real-time-personalization-pipeline?",
        evidence=evidence,
        trace_id="trace_prompt_001",
    )

    assert prompt.request_id == "req_prompt_001"
    assert prompt.prompt_version == "grounded_answer_v001"
    assert prompt.temperature == 0.0
    assert prompt.max_output_tokens == 512
    assert prompt.evidence_count == 1
    assert prompt.has_evidence is True
    assert prompt.metadata["trace_id"] == "trace_prompt_001"
    assert prompt.messages[0].role is LlmRole.SYSTEM
    assert prompt.messages[1].role is LlmRole.USER
    assert "Use retrieved evidence only" in prompt.messages[0].content
    assert "What happened in Real-time-personalization-pipeline?" in prompt.messages[1].content
    assert "evt_sample_001" in prompt.messages[1].content
    assert "Real-time-personalization-pipeline streaming event" in prompt.messages[1].content


def test_build_grounded_prompt_without_evidence_carries_insufficient_evidence_policy() -> None:
    template = build_template()

    prompt = build_grounded_prompt(
        template=template,
        request_id="req_prompt_empty",
        question="What caused ML-Pipeline-Anomaly-Detection drift?",
        evidence=(),
    )

    assert prompt.evidence_count == 0
    assert prompt.has_evidence is False
    assert "NO_RETRIEVED_EVIDENCE" in prompt.messages[1].content
    assert DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE in prompt.messages[0].content
    assert DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE in prompt.messages[1].content


def test_grounded_prompt_converts_to_generation_request() -> None:
    template = build_template()
    prompt = build_grounded_prompt(
        template=template,
        request_id="req_prompt_001",
        question="What happened?",
        evidence=(build_evidence(),),
    )

    request = prompt.to_generation_request()

    assert isinstance(request, LlmGenerationRequest)
    assert request.request_id == "req_prompt_001"
    assert request.prompt_version == "grounded_answer_v001"
    assert request.temperature == 0.0
    assert request.max_output_tokens == 512
    assert request.metadata["evidence_count"] == 1
    assert len(request.messages) == 2


def test_grounded_prompt_serializes_messages_and_metadata() -> None:
    template = build_template()
    prompt = build_grounded_prompt(
        template=template,
        request_id="req_prompt_001",
        question="What happened?",
        evidence=(build_evidence(),),
    )

    payload = prompt.to_dict()

    assert payload["request_id"] == "req_prompt_001"
    assert payload["prompt_version"] == "grounded_answer_v001"
    assert payload["temperature"] == 0.0
    assert payload["max_output_tokens"] == 512
    assert payload["metadata"]["evidence_count"] == 1
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"


def test_prompt_template_from_mapping_builds_template() -> None:
    template = prompt_template_from_mapping(
        name="grounded_answer",
        payload={
            "version": "grounded_answer_v002",
            "temperature": 0,
            "max_output_tokens": 256,
            "max_context_chars": 1000,
            "system_template": "System {insufficient_evidence_message}",
            "user_template": "User {question} {context} {evidence_count}",
        },
    )

    assert template.name == "grounded_answer"
    assert template.version == "grounded_answer_v002"
    assert template.temperature == 0.0
    assert template.max_output_tokens == 256
    assert template.max_context_chars == 1000


def test_load_prompt_template_from_project_config() -> None:
    template = load_prompt_template(PROMPT_CONFIG_PATH)

    assert template.name == DEFAULT_PROMPT_TEMPLATE_NAME
    assert template.version == DEFAULT_PROMPT_VERSION
    assert template.temperature == 0.0
    assert template.max_output_tokens == 512
    assert template.max_context_chars == 8_000
    assert "retrieved evidence" in template.system_template.lower()
    assert "{context}" in template.user_template


def test_loaded_project_prompt_builds_context_only_generation_request() -> None:
    template = load_prompt_template(PROMPT_CONFIG_PATH)

    prompt = build_grounded_prompt(
        template=template,
        request_id="req_loaded_prompt_001",
        question="Show Real-time-personalization-pipeline streaming events.",
        evidence=(build_evidence(),),
    )
    request = prompt.to_generation_request()

    assert request.temperature == 0.0
    assert request.max_output_tokens == 512
    assert request.prompt_version == "grounded_answer_v005"
    assert "Retrieval is the source of truth" in request.messages[0].content
    assert "Do not use outside knowledge" in request.messages[0].content
    assert (
        "Show Real-time-personalization-pipeline streaming events."
    ) in request.messages[1].content
    assert (
        "Real-time-personalization-pipeline streaming event evt_sample_001"
    ) in request.messages[1].content


def test_load_prompt_template_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_prompt_template(tmp_path / "missing.yaml")


def test_load_prompt_template_rejects_missing_template(tmp_path: Path) -> None:
    path = tmp_path / "prompts.yaml"
    path.write_text("templates: {}\n", encoding="utf-8")

    with pytest.raises(LlmValidationError, match="prompt template not found"):
        load_prompt_template(path, template_name="missing")
