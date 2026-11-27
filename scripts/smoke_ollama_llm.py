"""Manual live smoke test for the local Ollama LLM provider.

This script is intentionally not part of CI. It requires a running local Ollama
runtime and the configured model to be present locally.

Default AI-Decision-Intelligence-Layer LLM decision:
- provider: Ollama
- model: llama3.2:3b
- temperature: 0.0
- max output tokens: 512
- context source: retrieved chunks only
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from project5_ai.llm import (
    DEFAULT_PROMPT_TEMPLATE_NAME,
    OLLAMA_DEFAULT_BASE_URL,
    OLLAMA_PRIMARY_MODEL,
    OllamaProvider,
    RetrievedEvidenceForPrompt,
    build_grounded_prompt,
    load_prompt_template,
)
from project5_ai.llm.base import LlmProviderError, LlmProviderUnavailableError

DEFAULT_PROMPT_CONFIG_PATH = Path("config/prompts.yaml")
DEFAULT_SMOKE_QUESTION = (
    "What happened in the supplied Real-time-personalization-pipeline evidence?"
)
DEFAULT_SMOKE_DOCUMENT_ID = "smoke_project1_evt_sample_001"
DEFAULT_SMOKE_CITATION = "[1]"
DEFAULT_SMOKE_EVIDENCE_TEXT = (
    "Real-time-personalization-pipeline streaming event evt_sample_001 recorded that user "
    "smoke_user_001 "
    "viewed sku_001 in the real-time personalization pipeline."
)

EXIT_OK = 0
EXIT_UNAVAILABLE = 2
EXIT_GENERATION_FAILED = 3
EXIT_GROUNDING_FAILED = 4


@dataclass(frozen=True, slots=True)
class SmokeConfig:
    """Configuration for one manual Ollama smoke run."""

    base_url: str
    model: str
    prompt_config_path: Path
    prompt_template_name: str
    question: str
    evidence_text: str
    document_id: str
    citation: str
    timeout_seconds: float


def parse_config(argv: Sequence[str] | None = None) -> SmokeConfig:
    """Parse CLI arguments into a smoke-test config."""
    parser = argparse.ArgumentParser(
        description="Run a manual live smoke test against local Ollama."
    )
    parser.add_argument("--base-url", default=OLLAMA_DEFAULT_BASE_URL)
    parser.add_argument("--model", default=OLLAMA_PRIMARY_MODEL)
    parser.add_argument(
        "--prompt-config",
        type=Path,
        default=DEFAULT_PROMPT_CONFIG_PATH,
    )
    parser.add_argument(
        "--prompt-template",
        default=DEFAULT_PROMPT_TEMPLATE_NAME,
    )
    parser.add_argument("--question", default=DEFAULT_SMOKE_QUESTION)
    parser.add_argument("--evidence-text", default=DEFAULT_SMOKE_EVIDENCE_TEXT)
    parser.add_argument("--document-id", default=DEFAULT_SMOKE_DOCUMENT_ID)
    parser.add_argument("--citation", default=DEFAULT_SMOKE_CITATION)
    parser.add_argument("--timeout-seconds", type=float, default=120.0)

    args = parser.parse_args(argv)

    return SmokeConfig(
        base_url=args.base_url,
        model=args.model,
        prompt_config_path=args.prompt_config,
        prompt_template_name=args.prompt_template,
        question=args.question,
        evidence_text=args.evidence_text,
        document_id=args.document_id,
        citation=args.citation,
        timeout_seconds=args.timeout_seconds,
    )


def build_smoke_evidence(config: SmokeConfig) -> RetrievedEvidenceForPrompt:
    """Build deterministic retrieved evidence for a live provider smoke."""
    return RetrievedEvidenceForPrompt(
        document_id=config.document_id,
        citation=config.citation,
        text=config.evidence_text,
        score=0.99,
        metadata={
            "source_project": "project1",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "real_time_personalization",
        },
    )


def build_smoke_prompt(config: SmokeConfig):
    """Build a grounded prompt from the project prompt config."""
    template = load_prompt_template(
        config.prompt_config_path,
        template_name=config.prompt_template_name,
    )
    evidence = (build_smoke_evidence(config),)

    return build_grounded_prompt(
        template=template,
        request_id="manual_ollama_smoke_001",
        question=config.question,
        evidence=evidence,
        trace_id="manual_ollama_smoke_trace_001",
    )


def evidence_markers(evidence: Sequence[RetrievedEvidenceForPrompt]) -> tuple[str, ...]:
    """Return stable markers that prove a response used supplied evidence."""
    markers: set[str] = set()

    for record in evidence:
        markers.add(record.citation)
        markers.add(record.document_id)

        source_record_id = record.metadata.get("source_record_id")
        if isinstance(source_record_id, str) and source_record_id.strip():
            markers.add(source_record_id.strip())

        for raw_token in record.text.replace(".", " ").replace(",", " ").split():
            token = raw_token.strip()
            if "_" in token and len(token) >= 5:
                markers.add(token)

    return tuple(sorted(markers))


def response_uses_supplied_evidence(
    *,
    content: str,
    evidence: Sequence[RetrievedEvidenceForPrompt],
) -> bool:
    """Return whether model output references supplied evidence markers."""
    normalized_content = content.strip()

    if not normalized_content:
        return False

    return any(marker in normalized_content for marker in evidence_markers(evidence))


def run_live_smoke(config: SmokeConfig) -> int:
    """Run the live Ollama smoke and return a process exit code."""
    evidence = (build_smoke_evidence(config),)
    prompt = build_smoke_prompt(config)
    request = prompt.to_generation_request()

    provider = OllamaProvider(
        base_url=config.base_url,
        model=config.model,
        timeout_seconds=config.timeout_seconds,
    )

    print(f"ollama_base_url={provider.base_url}")
    print(f"ollama_model={provider.model_name}")
    print(f"prompt_version={request.prompt_version}")
    print(f"temperature={request.temperature}")
    print(f"max_output_tokens={request.max_output_tokens}")
    print(f"evidence_count={prompt.evidence_count}")

    if not provider.is_available():
        print(
            f"ollama_smoke=unavailable model={provider.model_name}",
            file=sys.stderr,
        )
        return EXIT_UNAVAILABLE

    try:
        result = provider.generate(request)
    except LlmProviderUnavailableError as exc:
        print(f"ollama_smoke=unavailable error={exc}", file=sys.stderr)
        return EXIT_UNAVAILABLE
    except LlmProviderError as exc:
        print(f"ollama_smoke=generation_failed error={exc}", file=sys.stderr)
        return EXIT_GENERATION_FAILED

    print("response_content_start")
    print(result.content)
    print("response_content_end")
    print(f"finish_reason={result.finish_reason.value}")
    print(f"usage_input_tokens={result.usage.input_tokens}")
    print(f"usage_output_tokens={result.usage.output_tokens}")
    print(f"usage_total_tokens={result.usage.total_tokens}")
    print(f"latency_ms={result.latency_ms}")

    if not response_uses_supplied_evidence(content=result.content, evidence=evidence):
        print(
            "ollama_smoke=grounding_failed response did not reference supplied evidence",
            file=sys.stderr,
        )
        return EXIT_GROUNDING_FAILED

    print("ollama_smoke=ok")
    return EXIT_OK


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    config = parse_config(argv)
    return run_live_smoke(config)


if __name__ == "__main__":
    raise SystemExit(main())
