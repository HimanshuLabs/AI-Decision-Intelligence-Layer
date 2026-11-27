"""Tests for the server-side relevance gate of POST /answer."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry
from pydantic import ValidationError

from project5_ai.api import relevance
from project5_ai.api.answer_service import (
    AnswerServiceError,
    answer_from_retrieval_response,
    answer_with_local_index,
)
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.metrics import create_api_metrics
from project5_ai.api.relevance import (
    BELOW_RELEVANCE_FLOOR_REASON,
    DEFAULT_MIN_QUERY_TERM_COVERAGE,
    DEFAULT_RELEVANCE_GATE,
    RelevanceGate,
    apply_relevance_gate,
)
from project5_ai.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    ApiCitation,
    DocumentSearchRequest,
    RetrievedDocument,
    RetrieveResponse,
)
from project5_ai.api.search_service import (
    DocumentSearchServiceError,
    SearchCommandResult,
    SearchFailureReason,
    search_documents_with_local_index,
)
from project5_ai.llm import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmTokenUsage,
    MockLlmProvider,
)
from project5_ai.llm.answer_service import (
    PROMPT_REJECTED_REASON,
    GroundedAnswerServiceError,
    generate_grounded_answer,
)
from project5_ai.llm.prompts import DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
from project5_ai.retrieval.search_protocol import build_search_output

REPO_ROOT = Path(__file__).resolve().parents[1]
AUDIT_LOGGER_NAME = "project5_ai.api.answer_audit"
FAILURE_LOGGER_NAME = "project5_ai.api.failures"
HEADERS = {"X-Request-ID": "req_gate", "X-Trace-ID": "trace_gate"}
CONTEXT = ApiRequestContext(request_id="req_gate", trace_id="trace_gate")
EVIDENCE_TEXT = "Real-time-personalization-pipeline streaming event record evt_sample_001."
OFF_TOPIC_QUERY = "What is the capital of France?"
ON_TOPIC_QUERY = "evt_sample_001"
GATED_OUT_COUNTS = {
    "retrieved": 5,
    "usable": 0,
    "dropped_below_floor": 5,
    "dropped_non_positive_score": 0,
}


class SpyProvider(LlmProvider):
    """Provider that records every request it gets."""

    def __init__(self) -> None:
        self.requests: list[LlmGenerationRequest] = []

    @property
    def provider_name(self) -> str:
        return "spy"

    @property
    def model_name(self) -> str:
        return "spy-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    def is_available(self) -> bool:
        return True

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        self.requests.append(request)
        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content="According to [1], Real-time-personalization-pipeline recorded evt_sample_001.",
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=25, output_tokens=8),
            latency_ms=4.5,
            metadata={"spy": True},
        )


def record(number: int, coverage: Any, **overrides: Any) -> dict[str, Any]:
    """Return one search result as the search script would print it."""
    payload: dict[str, Any] = {
        "document_id": f"chunk_{number:03d}",
        "text": EVIDENCE_TEXT,
        "score": 0.9,
        "query_term_coverage": coverage,
        "metadata": {"source_project": "project1", "source_record_id": f"rec_{number:03d}"},
    }
    payload.update(overrides)
    return payload


def runner_for(records: list[dict[str, Any]]) -> Any:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=records)),
            stderr="",
        )

    return fake_runner


def answer(
    records: list[dict[str, Any]],
    provider: LlmProvider,
    **request_fields: Any,
) -> AnswerResponse:
    return answer_with_local_index(
        request=AnswerRequest(
            query="show Real-time-personalization-pipeline streaming events", **request_fields
        ),
        context=CONTEXT,
        command_runner=runner_for(records),
        provider=provider,
    )


def document(number: int, coverage: float | None, **overrides: Any) -> RetrievedDocument:
    fields: dict[str, Any] = {
        "document_id": f"chunk_{number:03d}",
        "text": EVIDENCE_TEXT,
        "score": 0.9,
        "metadata": {"source_project": "project1"},
        "citation": ApiCitation(document_id=f"chunk_{number:03d}"),
        "query_term_coverage": coverage,
    }
    fields.update(overrides)
    return RetrievedDocument(**fields)


def retrieval(documents: list[RetrievedDocument]) -> RetrieveResponse:
    return RetrieveResponse(
        status="ok" if documents else "empty",
        query="show Real-time-personalization-pipeline streaming events",
        request_id="req_gate",
        trace_id="trace_gate",
        total_results=len(documents),
        results=documents,
    )


def run_stage(name: str, *arguments: str) -> None:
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
    root = tmp_path_factory.mktemp("relevance_gate")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    run_stage("extract_sources", "--mode", "sample", "--output", str(extract))
    run_stage("generate_documents", "--input", str(extract), "--output", str(documents))
    run_stage("validate_documents", "--input", str(documents), "--output", str(validated))
    run_stage("chunk_documents", "--input", str(validated), "--output", str(chunks))
    run_stage(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(index_dir),
        "--state-dir",
        str(root / "state"),
    )
    return index_dir


@pytest.fixture
def provider_calls(monkeypatch: pytest.MonkeyPatch) -> list[LlmGenerationRequest]:
    """Record every call of the real mock provider, which still answers."""
    calls: list[LlmGenerationRequest] = []
    original = MockLlmProvider.generate

    def spy(self: MockLlmProvider, request: LlmGenerationRequest) -> LlmGenerationResult:
        calls.append(request)
        return original(self, request)

    monkeypatch.setattr(MockLlmProvider, "generate", spy)
    return calls


async def _request(app: FastAPI, method: str, path: str, payload: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, json=payload, headers=HEADERS)


def call(app: FastAPI, method: str, path: str, payload: Any = None) -> httpx.Response:
    """Send one request to the app. An unhandled server error fails the test."""
    return asyncio.run(_request(app, method, path, payload))


def test_default_floor_is_pinned() -> None:
    assert DEFAULT_MIN_QUERY_TERM_COVERAGE == 0.4
    assert DEFAULT_RELEVANCE_GATE == RelevanceGate(min_query_term_coverage=0.4)
    assert BELOW_RELEVANCE_FLOOR_REASON == "below_relevance_floor"


def test_the_gate_can_be_moved_but_not_switched_off() -> None:
    for value in (0, 0.0, -0.1, 1.01, math.nan, math.inf, True, "0.4", None):
        with pytest.raises(ValueError, match="greater than 0 and at most 1"):
            RelevanceGate(min_query_term_coverage=value)  # type: ignore[arg-type]

    assert RelevanceGate(min_query_term_coverage=1).min_query_term_coverage == 1
    assert RelevanceGate(min_query_term_coverage=0.01).min_query_term_coverage == 0.01


def test_gate_keeps_usable_results_in_retrieved_order() -> None:
    documents = [
        document(1, 0.9),
        document(2, 0.1),
        document(3, 1.0, score=0.0),
        document(4, 1.0, rerank_score=-0.2),
        document(5, None),
        document(6, 0.4),
        document(7, 0.39),
    ]

    gated, summary = apply_relevance_gate(response=retrieval(documents))

    assert [item.document_id for item in gated.results] == ["chunk_001", "chunk_006"]
    assert (gated.status, gated.total_results) == ("ok", 2)
    assert summary.to_metadata() == {
        "retrieved": 7,
        "usable": 2,
        "dropped_below_floor": 3,
        "dropped_non_positive_score": 2,
    }
    assert summary.nothing_usable is False


def test_gate_reports_nothing_usable_only_when_something_was_retrieved() -> None:
    gated, summary = apply_relevance_gate(response=retrieval([document(1, 0.1)]))
    empty, empty_summary = apply_relevance_gate(response=retrieval([]))

    assert (gated.status, gated.total_results, gated.results) == ("empty", 0, [])
    assert summary.nothing_usable is True
    assert (empty.status, empty.total_results) == ("empty", 0)
    assert empty_summary.nothing_usable is False


def test_a_stricter_gate_keeps_less() -> None:
    documents = [document(1, 0.9), document(2, 0.5)]

    gated, summary = apply_relevance_gate(
        response=retrieval(documents),
        gate=RelevanceGate(min_query_term_coverage=0.8),
    )

    assert [item.document_id for item in gated.results] == ["chunk_001"]
    assert summary.dropped_below_floor == 1


def test_answer_uses_only_the_kept_results_and_labels_follow_them() -> None:
    provider = SpyProvider()
    records = [
        record(1, 0.1, text="Unrelated text zzfirstzz."),
        record(2, 0.9),
        record(3, 0.0, text="Unrelated text zzthirdzz."),
        record(4, 0.7, text="Another record about evt_sample_001."),
    ]

    response = answer(records, provider, debug=True)
    counts = {
        "retrieved": 4,
        "usable": 2,
        "dropped_below_floor": 2,
        "dropped_non_positive_score": 0,
    }
    prompt = str(provider.requests[0].messages)

    assert (response.status, response.answer_status) == ("ok", "ok")
    assert [item.document_id for item in response.results] == ["chunk_002", "chunk_004"]
    assert [item.query_term_coverage for item in response.results] == [0.9, 0.7]
    assert (response.total_results, response.evidence_count) == (2, 2)
    assert response.available_citations == ["[1]", "[2]"]
    assert response.citations == ["[1]"]
    assert response.answer_metadata["evidence_document_ids"] == ["chunk_002", "chunk_004"]
    assert response.answer_metadata["relevance_gate"] == counts
    assert response.debug_trace is not None
    assert response.debug_trace.details["relevance_gate"] == counts
    assert len(provider.requests) == 1
    assert EVIDENCE_TEXT in prompt
    assert "zzfirstzz" not in prompt
    assert "zzthirdzz" not in prompt


def test_answer_is_refused_when_no_result_clears_the_floor() -> None:
    provider = SpyProvider()
    records = [record(number, 0.1) for number in range(1, 6)]

    response = answer(records, provider)

    assert (response.status, response.answer_status) == ("empty", "insufficient_evidence")
    assert response.answer == DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
    assert response.results == []
    assert (response.total_results, response.evidence_count) == (0, 0)
    assert response.citations == []
    assert response.available_citations == []
    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert response.answer_metadata["provider_called"] is False
    assert response.answer_metadata["relevance_gate"] == GATED_OUT_COUNTS
    assert response.provider_name is None
    assert provider.requests == []


def test_empty_retrieval_keeps_its_own_reason() -> None:
    provider = SpyProvider()

    response = answer([], provider)

    assert (response.status, response.answer_status) == ("empty", "insufficient_evidence")
    assert response.answer_metadata["reason"] == "empty_retrieval"
    assert response.answer_metadata["relevance_gate"] == {
        "retrieved": 0,
        "usable": 0,
        "dropped_below_floor": 0,
        "dropped_non_positive_score": 0,
    }
    assert provider.requests == []


def test_results_without_a_positive_score_are_dropped_whatever_their_coverage() -> None:
    provider = SpyProvider()
    records = [
        record(1, 1.0, score=0.0),
        record(2, 1.0, score=0.5, rerank_score=-0.3),
        record(3, 1.0, score=0.5, rerank_score=0.0),
    ]

    response = answer(records, provider)

    assert (response.status, response.answer_status) == ("empty", "insufficient_evidence")
    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert response.answer_metadata["relevance_gate"] == {
        "retrieved": 3,
        "usable": 0,
        "dropped_below_floor": 0,
        "dropped_non_positive_score": 3,
    }
    assert provider.requests == []


def test_min_score_is_applied_after_the_gate() -> None:
    provider = SpyProvider()
    records = [record(1, 0.9, score=0.2), record(2, 0.1, score=0.95), record(3, 0.9, score=0.8)]

    response = answer(records, provider, min_score=0.5)

    assert [item.document_id for item in response.results] == ["chunk_003"]
    assert response.available_citations == ["[1]"]
    assert response.answer_metadata["relevance_gate"]["usable"] == 2
    assert response.answer_metadata["relevance_gate"]["dropped_below_floor"] == 1
    assert len(provider.requests) == 1


def test_a_low_min_score_does_not_lower_the_gate() -> None:
    provider = SpyProvider()

    response = answer([record(1, 0.39)], provider, min_score=0.0)

    assert response.answer_status == "insufficient_evidence"
    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert provider.requests == []


def test_a_request_has_no_field_that_reaches_the_gate() -> None:
    for name in ("relevance_gate", "min_query_term_coverage", "relevance_floor"):
        with pytest.raises(ValidationError):
            AnswerRequest(
                query="show Real-time-personalization-pipeline streaming events", **{name: 0.0}
            )


def test_a_result_without_a_valid_coverage_is_malformed_search_output() -> None:
    without_key = record(1, 1.0)
    del without_key["query_term_coverage"]
    bad_records = [without_key] + [
        record(1, value) for value in (None, "0.5", True, -0.01, 1.01, [0.5])
    ]

    for bad_record in bad_records:
        with pytest.raises(DocumentSearchServiceError) as raised:
            search_documents_with_local_index(
                request=DocumentSearchRequest(query="show Real-time-personalization-pipeline "
                    "streaming events"),
                context=CONTEXT,
                command_runner=runner_for([record(2, 1.0), bad_record]),
            )

        assert raised.value.reason is SearchFailureReason.MALFORMED_OUTPUT
        assert "query_term_coverage" in raised.value.detail
        assert "query_term_coverage" not in str(raised.value)


def test_coverage_at_both_ends_is_accepted() -> None:
    response = search_documents_with_local_index(
        request=DocumentSearchRequest(
            query="show Real-time-personalization-pipeline streaming events"
        ),
        context=CONTEXT,
        command_runner=runner_for([record(1, 0), record(2, 1), record(3, 0.4)]),
    )

    assert [item.query_term_coverage for item in response.results] == [0.0, 1.0, 0.4]


def test_a_result_missing_the_coverage_is_a_503_on_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = SpyProvider()
    without_key = record(1, 1.0)
    del without_key["query_term_coverage"]

    def handler(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        return answer_with_local_index(
            request=request,
            context=context,
            command_runner=runner_for([without_key]),
            provider=provider,
        )

    caplog.set_level(logging.WARNING, logger=FAILURE_LOGGER_NAME)
    response = call(create_app(answer_handler=handler), "POST", "/answer", {"query": "anything"})
    lines = [item.getMessage() for item in caplog.records if item.name == FAILURE_LOGGER_NAME]

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "RETRIEVAL_FAILED",
            "message": "Search could not be completed.",
            "request_id": "req_gate",
            "trace_id": "trace_gate",
        }
    }
    assert provider.requests == []
    assert len(lines) == 1
    assert "reason=malformed_output" in lines[0]


def test_off_topic_question_is_refused_end_to_end_without_calling_the_provider(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_calls: list[LlmGenerationRequest],
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    registry = CollectorRegistry()
    app = create_app(index_path=real_index, api_metrics=create_api_metrics(registry=registry))

    response = call(app, "POST", "/answer", {"query": OFF_TOPIC_QUERY})
    payload = response.json()
    gate = payload["answer_metadata"]["relevance_gate"]
    audit = [item for item in caplog.records if item.name == AUDIT_LOGGER_NAME]
    answer_labels = {"status": "empty", "answer_status": "insufficient_evidence"}

    assert response.status_code == 200
    assert (payload["status"], payload["answer_status"]) == ("empty", "insufficient_evidence")
    assert payload["answer"] == DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
    assert payload["results"] == []
    assert (payload["total_results"], payload["evidence_count"]) == (0, 0)
    assert payload["citations"] == []
    assert payload["available_citations"] == []
    assert payload["provider_name"] is None
    assert payload["answer_metadata"]["reason"] == "below_relevance_floor"
    assert payload["answer_metadata"]["provider_called"] is False
    assert sorted(gate) == [
        "dropped_below_floor",
        "dropped_non_positive_score",
        "retrieved",
        "usable",
    ]
    assert gate["retrieved"] >= 1
    assert gate["usable"] == 0
    assert gate["dropped_below_floor"] + gate["dropped_non_positive_score"] == gate["retrieved"]
    assert provider_calls == []
    assert registry.get_sample_value(
        "project5_answer_requests_total", {**answer_labels, "provider": "mock"}
    ) == 1.0
    assert registry.get_sample_value(
        "project5_insufficient_evidence_total", {"provider": "mock"}
    ) == 1.0
    assert registry.get_sample_value(
        "project5_llm_provider_failure_total",
        {"provider": "mock", "error_code": "ANSWER_GENERATION_FAILED"},
    ) is None
    assert len(audit) == 1
    assert audit[0].getMessage() == "answer completed"
    assert audit[0].levelno == logging.INFO
    assert audit[0].failure_reason == "below_relevance_floor"
    assert audit[0].provider_called is False
    assert audit[0].retrieval_status == "empty"
    assert audit[0].total_results == 0
    assert audit[0].evidence_document_ids == []


def test_on_topic_question_still_reaches_the_provider_end_to_end(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
    provider_calls: list[LlmGenerationRequest],
) -> None:
    monkeypatch.chdir(REPO_ROOT)

    response = call(create_app(index_path=real_index), "POST", "/answer", {"query": ON_TOPIC_QUERY})
    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert payload["total_results"] >= 1
    assert all(item["query_term_coverage"] >= 0.4 for item in payload["results"])
    assert all(item["score"] > 0 for item in payload["results"])
    assert payload["answer_metadata"]["relevance_gate"]["usable"] == payload["total_results"]
    assert len(provider_calls) == 1


@pytest.mark.parametrize("path", ["/retrieve", "/documents/search"])
def test_search_endpoints_are_not_gated_and_show_the_coverage(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
    path: str,
) -> None:
    monkeypatch.chdir(REPO_ROOT)

    response = call(create_app(index_path=real_index), "POST", path, {"query": OFF_TOPIC_QUERY})
    payload = response.json()

    assert response.status_code == 200
    assert payload["status"] == "ok"
    assert payload["total_results"] >= 1
    assert all(item["query_term_coverage"] < 0.4 for item in payload["results"])


def test_the_server_can_move_the_floor_and_a_request_cannot(
    real_index: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    question = {"query": "evt_sample_001 zebra quokka", "mode": "keyword"}
    looser = create_app(
        index_path=real_index,
        relevance_gate=RelevanceGate(min_query_term_coverage=0.05),
    )

    default_payload = call(create_app(index_path=real_index), "POST", "/answer", question).json()
    looser_payload = call(looser, "POST", "/answer", question).json()
    refused = call(looser, "POST", "/answer", {**question, "min_query_term_coverage": 0.01})

    assert default_payload["answer_status"] == "insufficient_evidence"
    assert default_payload["answer_metadata"]["reason"] == "below_relevance_floor"
    assert looser_payload["status"] == "ok"
    assert looser_payload["total_results"] >= 1
    assert refused.status_code == 422


def test_evidence_the_prompt_model_rejects_is_a_service_error() -> None:
    provider = SpyProvider()
    rejected = retrieval([document(1, 1.0, score=-0.2)])

    with pytest.raises(GroundedAnswerServiceError) as raised:
        generate_grounded_answer(retrieval_response=rejected, provider=provider)
    with pytest.raises(AnswerServiceError) as api_raised:
        answer_from_retrieval_response(
            request=AnswerRequest(query="show Real-time-personalization-pipeline streaming events"),
            retrieval_response=rejected,
            provider=provider,
        )

    assert raised.value.reason == PROMPT_REJECTED_REASON == "prompt_rejected"
    assert api_raised.value.reason == "prompt_rejected"
    assert str(api_raised.value) == "The answer provider could not complete the request."
    assert provider.requests == []


def test_a_rejected_prompt_is_a_503_with_the_fixed_sentence(
    caplog: pytest.LogCaptureFixture,
) -> None:
    provider = SpyProvider()

    def handler(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        return answer_from_retrieval_response(
            request=request,
            retrieval_response=retrieval([document(1, 1.0, score=-0.2)]),
            provider=provider,
        )

    caplog.set_level(logging.WARNING, logger=FAILURE_LOGGER_NAME)
    response = call(create_app(answer_handler=handler), "POST", "/answer", {"query": "anything"})
    lines = [item.getMessage() for item in caplog.records if item.name == FAILURE_LOGGER_NAME]

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "ANSWER_GENERATION_FAILED",
            "message": "The answer provider could not complete the request.",
            "request_id": "req_gate",
            "trace_id": "trace_gate",
        }
    }
    assert provider.requests == []
    assert len(lines) == 1
    assert "reason=prompt_rejected" in lines[0]


def test_module_says_what_the_gate_lets_through_and_wrongly_refuses() -> None:
    text = " ".join((relevance.__doc__ or "").split())

    assert "What the gate still lets through:" in text
    assert "What the gate wrongly refuses:" in text
    assert "A request cannot lower it or switch it off." in text


def test_readme_describes_the_relevance_floor() -> None:
    readme = " ".join((REPO_ROOT / "README.md").read_text(encoding="utf-8").split())

    assert (
        "It invokes the selected provider only after retrieval returns usable evidence. "
        "If retrieval is empty, or no result clears the server-side relevance floor, "
        "the provider is not used."
    ) in readme
    assert "configured evidence threshold" not in readme
