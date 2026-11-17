"""API tests for grounded answers: used citations, withheld answers, provider declines.

The index is real: it is built from the committed sample through the stage
scripts, and searched through the real search script.
"""

from __future__ import annotations

import asyncio
import json
import logging
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.llm import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmTokenUsage,
)
from project5_ai.llm.answer_service import WITHHELD_ANSWER_MESSAGE

REPO_ROOT = Path(__file__).resolve().parents[1]
FAILURE_LOGGER_NAME = "project5_ai.api.failures"
AUDIT_LOGGER_NAME = "project5_ai.api.answer_audit"
HEADERS = {"X-Request-ID": "req_grounding", "X-Trace-ID": "trace_grounding"}
QUERY = "Which event shows user_001 viewed product sku_001?"
FABRICATED_ANSWER = "Event evt_sample_001 was a zzrefund of 0.4242 by Zanzibar [1]."
FABRICATED_FRAGMENTS = ("zzrefund", "0.4242", "Zanzibar")
WITHHELD_REASONS = ["unsupported_number:[1]", "unsupported_name:[1]"]


class FixedAnswerProvider(LlmProvider):
    """Provider that returns one fixed answer text."""

    def __init__(self, content: str) -> None:
        self.content = content

    @property
    def provider_name(self) -> str:
        return "fixed"

    @property
    def model_name(self) -> str:
        return "fixed-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    def is_available(self) -> bool:
        return True

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=self.content,
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=40, output_tokens=9),
            latency_ms=3.0,
            metadata={"fixed": True},
        )


def run_script(name: str, *arguments: str) -> None:
    result = subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (name, result.stderr)


@pytest.fixture(scope="module")
def real_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build a real index from the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("answer_grounding")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    run_script("extract_sources", "--mode", "sample", "--output", str(extract))
    run_script("generate_documents", "--input", str(extract), "--output", str(documents))
    run_script("validate_documents", "--input", str(documents), "--output", str(validated))
    run_script("chunk_documents", "--input", str(validated), "--output", str(chunks))
    run_script(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(index_dir),
        "--state-dir",
        str(root / "state"),
    )
    return index_dir


def app_with_fixed_answer(index_dir: Path, content: str) -> FastAPI:
    """Return the API with the real search path and a provider that says one thing."""

    def answer(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        return answer_with_local_index(
            request=request,
            context=context,
            index_path=index_dir,
            provider=FixedAnswerProvider(content),
        )

    return create_app(index_path=index_dir, answer_handler=answer)


async def _request(app: FastAPI, method: str, path: str, payload: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, json=payload, headers=HEADERS)


def call(app: FastAPI, method: str, path: str, payload: Any = None) -> httpx.Response:
    """Send one request to the app. An unhandled server error fails the test."""
    return asyncio.run(_request(app, method, path, payload))


def all_labels(payload: dict[str, Any]) -> list[str]:
    return [f"[{number}]" for number in range(1, payload["total_results"] + 1)]


def test_real_index_answer_lists_only_the_labels_it_used(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)

    response = call(create_app(index_path=real_index), "POST", "/answer", {"query": QUERY})
    payload = response.json()
    validation = payload["answer_metadata"]["grounding_validation"]

    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert payload["answer_status"] == "ok"
    assert payload["provider_name"] == "mock"
    assert payload["total_results"] >= 1
    assert payload["evidence_count"] == payload["total_results"]
    assert payload["citations"] == ["[1]"]
    assert payload["available_citations"] == all_labels(payload)
    assert payload["answer"].endswith(" [1]")
    assert validation["outcome"] == "supported"
    assert validation["citations_in_answer"] == ["[1]"]
    assert validation["unsupported_reasons"] == []


def test_unverifiable_answer_is_withheld_with_http_200(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    caplog.set_level(logging.INFO)
    app = app_with_fixed_answer(real_index, FABRICATED_ANSWER)

    response = call(app, "POST", "/answer", {"query": QUERY})
    payload = response.json()
    validation = payload["answer_metadata"]["grounding_validation"]
    audit_records = [record for record in caplog.records if record.name == AUDIT_LOGGER_NAME]
    failure_lines = [
        record.getMessage() for record in caplog.records if record.name == FAILURE_LOGGER_NAME
    ]
    logged = " ".join(
        record.getMessage() + json.dumps({key: str(value) for key, value in vars(record).items()})
        for record in caplog.records
    )

    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert payload["answer_status"] == "error"
    assert payload["answer"] == WITHHELD_ANSWER_MESSAGE
    assert payload["citations"] == []
    assert payload["available_citations"] == all_labels(payload)
    assert payload["results"] != []
    assert payload["provider_name"] == "fixed"
    assert payload["usage"] == {"input_tokens": 40, "output_tokens": 9, "total_tokens": 49}
    assert payload["answer_metadata"]["reason"] == "grounding_rejected"
    assert validation["is_supported"] is False
    assert validation["unsupported_reasons"] == WITHHELD_REASONS
    assert validation["matched_evidence_markers"] == []
    assert all(fragment not in response.text for fragment in FABRICATED_FRAGMENTS)

    assert len(audit_records) == 1
    assert audit_records[0].levelname == "WARNING"
    assert audit_records[0].event == "answer.withheld"
    assert audit_records[0].answer_status == "error"
    assert audit_records[0].failure_reason == "grounding_rejected"
    assert audit_records[0].citations == []
    assert audit_records[0].grounding_validation["unsupported_reasons"] == WITHHELD_REASONS

    assert len(failure_lines) == 1
    assert failure_lines[0].startswith(
        "answer_withheld request_id=req_grounding trace_id=trace_grounding "
        "reason=grounding_rejected "
    )
    assert failure_lines[0].endswith(
        "detail=\"reasons=unsupported_number:[1]; unsupported_name:[1]\""
    )
    assert all(fragment not in logged for fragment in FABRICATED_FRAGMENTS)


def test_provider_decline_returns_the_fixed_sentence(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    app = app_with_fixed_answer(
        real_index,
        "Insufficient evidence: nothing here answers that. Perhaps a zzrefund.",
    )

    response = call(app, "POST", "/answer", {"query": QUERY})
    payload = response.json()

    assert response.status_code == 200
    assert payload["answer_status"] == "insufficient_evidence"
    assert payload["answer"] == DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
    assert payload["citations"] == []
    assert payload["available_citations"] == all_labels(payload)
    assert payload["provider_name"] == "fixed"
    assert payload["answer_metadata"]["reason"] == "provider_declined"
    assert payload["answer_metadata"]["provider_called"] is True
    assert "zzrefund" not in response.text


def test_withheld_answer_is_counted_as_an_answer_error_not_a_provider_failure(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    app = app_with_fixed_answer(real_index, FABRICATED_ANSWER)

    call(app, "POST", "/answer", {"query": QUERY})
    metrics = call(app, "GET", "/metrics").text

    assert (
        "project5_answer_requests_total{"
        "answer_status=\"error\",provider=\"fixed\",status=\"ok\"} 1.0"
    ) in metrics
    assert "project5_llm_provider_selected_total{provider=\"fixed\"} 1.0" in metrics
    assert "project5_llm_provider_failure_total{" not in metrics
    assert "project5_insufficient_evidence_total{" not in metrics


def test_answer_response_schema_has_available_citations() -> None:
    fields: dict[str, Any] = {
        "status": "ok",
        "query": "q",
        "request_id": "req_schema",
        "trace_id": "trace_schema",
        "total_results": 0,
        "results": [],
        "answer_status": "ok",
        "answer": "An answer [1].",
        "evidence_count": 2,
        "citations": ["[1]"],
    }

    assert AnswerResponse(**fields).available_citations == []
    assert AnswerResponse(**fields, available_citations=["[1]", "[2]"]).available_citations == [
        "[1]",
        "[2]",
    ]
    with pytest.raises(ValidationError, match="citation must not be empty"):
        AnswerResponse(**fields, available_citations=["[1]", "   "])
