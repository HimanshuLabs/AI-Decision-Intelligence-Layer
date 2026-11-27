"""Tests for the manual Ollama smoke script helpers.

These tests must not require a live Ollama runtime.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

from project5_ai.llm import OLLAMA_DEFAULT_BASE_URL, OLLAMA_PRIMARY_MODEL

SCRIPT_PATH = Path("scripts/smoke_ollama_llm.py")


def load_smoke_module() -> types.ModuleType:
    """Load the smoke script as a module without executing its CLI."""
    module_name = "smoke_ollama_llm_under_test"
    spec = importlib.util.spec_from_file_location(module_name, SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_parse_config_defaults_match_project_ollama_decision() -> None:
    smoke = load_smoke_module()

    config = smoke.parse_config(())

    assert config.base_url == OLLAMA_DEFAULT_BASE_URL
    assert config.model == OLLAMA_PRIMARY_MODEL
    assert config.prompt_config_path == Path("config/prompts.yaml")
    assert config.prompt_template_name == "grounded_answer"
    assert config.timeout_seconds == 120.0
    assert "Real-time-personalization-pipeline" in config.question
    assert "evt_sample_001" in config.evidence_text
    assert "sku_001" in config.evidence_text


def test_parse_config_accepts_overrides() -> None:
    smoke = load_smoke_module()

    config = smoke.parse_config(
        (
            "--base-url",
            "http://localhost:11434",
            "--model",
            "llama3.2:1b",
            "--timeout-seconds",
            "30",
        )
    )

    assert config.base_url == "http://localhost:11434"
    assert config.model == "llama3.2:1b"
    assert config.timeout_seconds == 30.0


def test_build_smoke_evidence_preserves_project_lineage() -> None:
    smoke = load_smoke_module()
    config = smoke.parse_config(())

    evidence = smoke.build_smoke_evidence(config)

    assert evidence.document_id == "smoke_project1_evt_sample_001"
    assert evidence.citation == "[1]"
    assert evidence.score == 0.99
    assert evidence.metadata["source_project"] == "project1"
    assert evidence.metadata["source_entity"] == "events_sample"
    assert evidence.metadata["source_record_id"] == "evt_sample_001"
    assert evidence.metadata["domain_tag"] == "real_time_personalization"


def test_build_smoke_prompt_uses_project_prompt_config() -> None:
    smoke = load_smoke_module()
    config = smoke.parse_config(())

    prompt = smoke.build_smoke_prompt(config)

    assert prompt.request_id == "manual_ollama_smoke_001"
    assert prompt.prompt_version == "grounded_answer_v004"
    assert prompt.temperature == 0.0
    assert prompt.max_output_tokens == 512
    assert prompt.evidence_count == 1
    assert prompt.has_evidence is True
    assert "Retrieval is the source of truth" in prompt.messages[0].content
    assert "evt_sample_001" in prompt.messages[1].content
    assert "sku_001" in prompt.messages[1].content


def test_evidence_markers_include_citation_record_id_and_text_tokens() -> None:
    smoke = load_smoke_module()
    config = smoke.parse_config(())
    evidence = (smoke.build_smoke_evidence(config),)

    markers = smoke.evidence_markers(evidence)

    assert "[1]" in markers
    assert "smoke_project1_evt_sample_001" in markers
    assert "evt_sample_001" in markers
    assert "smoke_user_001" in markers
    assert "sku_001" in markers


def test_response_uses_supplied_evidence_accepts_grounded_output() -> None:
    smoke = load_smoke_module()
    config = smoke.parse_config(())
    evidence = (smoke.build_smoke_evidence(config),)

    assert smoke.response_uses_supplied_evidence(
        content="According to [1], evt_sample_001 viewed sku_001.",
        evidence=evidence,
    )


def test_response_uses_supplied_evidence_rejects_ungrounded_output() -> None:
    smoke = load_smoke_module()
    config = smoke.parse_config(())
    evidence = (smoke.build_smoke_evidence(config),)

    assert not smoke.response_uses_supplied_evidence(
        content="The platform probably processed a user event.",
        evidence=evidence,
    )


def test_exit_codes_are_stable() -> None:
    smoke = load_smoke_module()

    assert smoke.EXIT_OK == 0
    assert smoke.EXIT_UNAVAILABLE == 2
    assert smoke.EXIT_GENERATION_FAILED == 3
    assert smoke.EXIT_GROUNDING_FAILED == 4
