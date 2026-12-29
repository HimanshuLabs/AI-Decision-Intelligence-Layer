"""Tests that each API metric counts what its name says, for each kind of request."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from project5_ai.api import app as app_module
from project5_ai.api import metrics as metrics_module
from project5_ai.api.answer_service import (
    AnswerServiceError,
    answer_from_retrieval_response,
    answer_with_local_index,
)
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.index_state import IndexState, IndexStateCache
from project5_ai.api.metrics import (
    ANSWER_FAILURE_REASONS,
    ANSWER_REFUSAL_REASONS,
    ANSWER_REQUEST_DURATION_BUCKETS_SECONDS,
    DEFAULT_LATENCY_BUCKETS_SECONDS,
    GENERATION_LATENCY_BUCKETS_SECONDS,
    INDEX_SIGNATURE_FILENAMES,
    INDEX_STATUSES,
    INVALID_REQUEST_ENDPOINTS,
    PROVIDER_CALL_OUTCOMES,
    PROVIDER_FAILURE_REASONS,
    RETRIEVAL_LATENCY_BUCKETS_SECONDS,
    answer_refusal_reason,
    create_api_metrics,
    index_files_signature,
    invalid_request_endpoint,
    observe_answer_failure,
    observe_answer_refusal,
    observe_answer_response,
    observe_llm_provider_call,
    observe_retrieval_response,
    offered_result_count,
    provider_was_called,
    set_index_status,
)
from project5_ai.api.relevance import BELOW_RELEVANCE_FLOOR_REASON
from project5_ai.api.retrieve_service import retrieve_documents_with_local_index
from project5_ai.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    ApiCitation,
    DocumentSearchRequest,
    DocumentSearchResponse,
    RetrievedDocument,
    RetrieveRequest,
    RetrieveResponse,
)
from project5_ai.api.search_service import (
    DEFAULT_SEARCH_TIMEOUT_SECONDS,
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
)
from project5_ai.llm.answer_service import (
    EMPTY_RETRIEVAL_REASON,
    EVIDENCE_TOO_LARGE_REASON,
    PROMPT_REJECTED_REASON,
    PROVIDER_DECLINED_REASON,
)
from project5_ai.llm.base import LlmProviderError, LlmProviderUnavailableError
from project5_ai.llm.ollama_provider import OLLAMA_DEFAULT_TIMEOUT_SECONDS
from project5_ai.retrieval.search_protocol import build_search_output

QUERY = "Which event shows user_001 viewed sku_001?"
FABRICATED_ANSWER = "Event evt_sample_001 was a zzrefund of 0.4242 by Zanzibar [1]."
DECLINED_ANSWER = "Insufficient evidence: nothing here answers that."
RECORD_TEXT = (
    "Real-time-personalization-pipeline streaming event record evt_sample_001 from events_sample. "
    "User user_001 performed event product_view for product sku_001."
)
AUDIT_LOGGER_NAME = "project5_ai.api.answer_audit"
INDEX_LABELS = {"index_name": "project5_local", "backend": "local_numpy"}


class FixedAnswerProvider(LlmProvider):
    """Provider that returns one fixed answer text, or fails when told to."""

    def __init__(self, content: str = "", *, available: bool = True, fails: bool = False) -> None:
        self.content = content
        self.available = available
        self.fails = fails
        self.calls = 0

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
        return self.available

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        self.calls += 1
        if self.fails:
            raise LlmProviderError("the provider call failed")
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
        )


def search_record(*, coverage: float = 1.0, text: str = RECORD_TEXT) -> dict[str, Any]:
    return {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": text,
        "score": 0.91,
        "query_term_coverage": coverage,
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "streaming_events",
            "chunk_hash": "a" * 64,
        },
    }


def found(*records: dict[str, Any]) -> Any:
    def runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=list(records))),
            stderr="",
        )

    return runner


def missing_index(command: list[str], timeout_seconds: float) -> SearchCommandResult:
    return SearchCommandResult(returncode=3, stdout="", stderr="missing vector index file")


def build_app(
    runner: Any,
    provider: LlmProvider | None = None,
    *,
    index_path: Path | None = None,
) -> tuple[FastAPI, CollectorRegistry]:
    def answer(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        return answer_with_local_index(
            request=request,
            context=context,
            command_runner=runner,
            provider=provider,
        )

    def retrieve(request: RetrieveRequest, context: ApiRequestContext) -> RetrieveResponse:
        return retrieve_documents_with_local_index(
            request=request,
            context=context,
            command_runner=runner,
        )

    def search(
        request: DocumentSearchRequest,
        context: ApiRequestContext,
    ) -> DocumentSearchResponse:
        return search_documents_with_local_index(
            request=request,
            context=context,
            command_runner=runner,
        )

    registry = CollectorRegistry()
    app = create_app(
        index_path=index_path or Path("no-such-index-directory"),
        answer_handler=answer,
        retrieve_handler=retrieve,
        document_search_handler=search,
        api_metrics=create_api_metrics(registry=registry),
    )
    return app, registry


async def _call(app: FastAPI, method: str, path: str, payload: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        if method == "GET":
            return await client.get(path)
        return await client.post(path, json=payload)


def post(app: FastAPI, path: str, payload: Any) -> httpx.Response:
    return asyncio.run(_call(app, "POST", path, payload))


def get(app: FastAPI, path: str) -> httpx.Response:
    return asyncio.run(_call(app, "GET", path, None))


def samples(registry: CollectorRegistry) -> dict[tuple[str, tuple[tuple[str, str], ...]], float]:
    """Return every sample of the registry except the creation timestamps."""
    return {
        (sample.name, tuple(sorted(sample.labels.items()))): sample.value
        for family in registry.collect()
        for sample in family.samples
        if not sample.name.endswith("_created")
    }


def counters(registry: CollectorRegistry) -> dict[str, float]:
    """Return the counters that rose, as 'name{label=value,...}': value."""
    risen: dict[str, float] = {}
    for (name, labels), value in samples(registry).items():
        if name.endswith("_total") and value:
            risen[name + "{" + ",".join(f"{key}={item}" for key, item in labels) + "}"] = value
    return risen


ZERO_ROW: dict[str, Any] = {
    "requests": {},
    "selected": 0.0,
    "insufficient": 0.0,
    "empty": {},
    "refusals": {},
    "calls": {},
    "withheld": 0.0,
    "provider_failure": 0.0,
    "failures": {},
    "invalid": {},
    "too_large": {},
    "duration_observations": 0.0,
    "generation_observations": 0.0,
    "other_counters": 0.0,
}
ROW_TOTALS = {
    "project5_llm_provider_selected_total": "selected",
    "project5_insufficient_evidence_total": "insufficient",
    "project5_answer_withheld_total": "withheld",
    "project5_llm_provider_failure_total": "provider_failure",
    "project5_answer_request_duration_seconds_count": "duration_observations",
    "project5_answer_generation_latency_seconds_count": "generation_observations",
}
ROW_BREAKDOWNS = {
    "project5_empty_retrieval_total": ("empty", "endpoint"),
    "project5_answer_refusals_total": ("refusals", "reason"),
    "project5_llm_provider_calls_total": ("calls", "outcome"),
    "project5_answer_failures_total": ("failures", "reason"),
    "project5_request_invalid_total": ("invalid", "endpoint"),
    "project5_request_too_large_total": ("too_large", "endpoint"),
}


def row(registry: CollectorRegistry) -> dict[str, Any]:
    """Return what one request raised, one entry per column of the table.

    Every counter of the registry lands in a column: a counter that has no
    column of its own is added to other_counters, so a row that equals the
    expected one proves that nothing else rose.
    """
    result: dict[str, Any] = {
        key: dict(value) if isinstance(value, dict) else value for key, value in ZERO_ROW.items()
    }
    for (name, label_items), value in samples(registry).items():
        labels = dict(label_items)
        if not value:
            continue
        if name == "project5_answer_requests_total":
            key = (labels["status"], labels["answer_status"])
            result["requests"][key] = result["requests"].get(key, 0.0) + value
        elif name in ROW_TOTALS:
            result[ROW_TOTALS[name]] += value
        elif name in ROW_BREAKDOWNS:
            column, label = ROW_BREAKDOWNS[name]
            result[column][labels[label]] = result[column].get(labels[label], 0.0) + value
        elif name.endswith("_total"):
            result["other_counters"] += value
    return result


def expected_row(**risen: Any) -> dict[str, Any]:
    """Return a whole row: the given columns, and zero in every other column."""
    assert set(risen) <= set(ZERO_ROW)
    return {**ZERO_ROW, **risen}


def audit_record(caplog: pytest.LogCaptureFixture) -> logging.LogRecord:
    records = [record for record in caplog.records if record.name == AUDIT_LOGGER_NAME]
    assert len(records) == 1
    return records[0]


@pytest.fixture
def audit_log(caplog: pytest.LogCaptureFixture) -> pytest.LogCaptureFixture:
    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    return caplog


def test_row_of_a_completed_answer(audit_log: pytest.LogCaptureFixture) -> None:
    app, registry = build_app(found(search_record()))

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert (response.status_code, response.json()["answer_status"]) == (200, "ok")
    assert row(registry) == expected_row(
        requests={("ok", "ok"): 1.0},
        selected=1.0,
        calls={"completed": 1.0},
        duration_observations=1.0,
        generation_observations=1.0,
    )
    assert (audit.event, audit.retrieval_total_results, audit.provider_name) == (
        "answer.completed",
        1,
        "mock",
    )


def test_row_of_a_gate_refusal(audit_log: pytest.LogCaptureFixture) -> None:
    app, registry = build_app(found(search_record(coverage=0.0)))

    response = post(app, "/answer", {"query": QUERY, "mode": "keyword"})
    audit = audit_record(audit_log)

    assert response.json()["answer_metadata"]["reason"] == "below_relevance_floor"
    assert row(registry) == expected_row(
        requests={("empty", "insufficient_evidence"): 1.0},
        selected=1.0,
        insufficient=1.0,
        empty={"answer": 1.0},
        refusals={"below_relevance_floor": 1.0},
        duration_observations=1.0,
    )
    assert registry.get_sample_value(
        "project5_empty_retrieval_total", {"endpoint": "answer", "mode": "keyword"}
    ) == 1.0
    assert (audit.failure_reason, audit.retrieval_total_results, audit.provider_called) == (
        "below_relevance_floor",
        0,
        False,
    )


def test_row_of_a_search_that_found_nothing(audit_log: pytest.LogCaptureFixture) -> None:
    app, registry = build_app(found())

    post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert row(registry) == expected_row(
        requests={("empty", "insufficient_evidence"): 1.0},
        selected=1.0,
        insufficient=1.0,
        empty={"answer": 1.0},
        refusals={"empty_retrieval": 1.0},
        duration_observations=1.0,
    )
    assert (audit.failure_reason, audit.relevance_gate["retrieved"]) == ("empty_retrieval", 0)


def test_row_of_results_all_removed_by_min_score(audit_log: pytest.LogCaptureFixture) -> None:
    app, registry = build_app(found(search_record()))

    response = post(app, "/answer", {"query": QUERY, "min_score": 0.99})
    audit = audit_record(audit_log)

    assert response.json()["answer_metadata"]["reason"] == "below_min_score"
    assert row(registry) == expected_row(
        requests={("empty", "insufficient_evidence"): 1.0},
        selected=1.0,
        insufficient=1.0,
        empty={"answer": 1.0},
        refusals={"below_min_score": 1.0},
        duration_observations=1.0,
    )
    assert audit.failure_reason == "below_min_score"
    assert (audit.relevance_gate["usable"], audit.retrieval_total_results) == (1, 0)


def test_row_of_evidence_that_does_not_fit_the_prompt(
    audit_log: pytest.LogCaptureFixture,
) -> None:
    app, registry = build_app(found(search_record(text="user_001 sku_001 " * 1_000)))

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert response.json()["answer_metadata"]["reason"] == "evidence_exceeds_prompt_limit"
    assert row(registry) == expected_row(
        requests={("empty", "insufficient_evidence"): 1.0},
        selected=1.0,
        insufficient=1.0,
        refusals={"evidence_exceeds_prompt_limit": 1.0},
        duration_observations=1.0,
    )
    assert (audit.retrieval_status, audit.retrieval_total_results, audit.total_results) == (
        "empty",
        1,
        0,
    )
    assert audit.evidence_dropped_for_size == 1


def test_row_of_a_provider_that_declines(audit_log: pytest.LogCaptureFixture) -> None:
    provider = FixedAnswerProvider(DECLINED_ANSWER)
    app, registry = build_app(found(search_record()), provider)

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert response.json()["answer_metadata"]["reason"] == "provider_declined"
    assert provider.calls == 1
    assert row(registry) == expected_row(
        requests={("ok", "insufficient_evidence"): 1.0},
        selected=1.0,
        insufficient=1.0,
        refusals={"provider_declined": 1.0},
        calls={"completed": 1.0},
        duration_observations=1.0,
        generation_observations=1.0,
    )
    assert (audit.failure_reason, audit.retrieval_total_results) == ("provider_declined", 1)


def test_row_of_a_withheld_answer(audit_log: pytest.LogCaptureFixture) -> None:
    provider = FixedAnswerProvider(FABRICATED_ANSWER)
    app, registry = build_app(found(search_record()), provider)

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert (response.status_code, response.json()["answer_status"]) == (200, "error")
    assert provider.calls == 1
    assert row(registry) == expected_row(
        requests={("ok", "error"): 1.0},
        selected=1.0,
        calls={"completed": 1.0},
        withheld=1.0,
        duration_observations=1.0,
        generation_observations=1.0,
    )
    assert registry.get_sample_value(
        "project5_answer_withheld_total", {"provider": "fixed"}
    ) == 1.0
    assert (audit.event, audit.provider_called) == ("answer.withheld", True)


def rejected_prompt_app(provider: LlmProvider) -> tuple[FastAPI, CollectorRegistry]:
    """Build an app whose answer handler gives the real prompt builder a record it rejects.

    The handler runs the real answer service and the real prompt model. It
    does not run the search path, because that path never lets such a record
    through; see the test after the row test.
    """

    def handler(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        record = RetrievedDocument(
            document_id="chunk_001",
            text=RECORD_TEXT,
            score=-0.2,
            metadata={"source_project": "project1"},
            citation=ApiCitation(document_id="chunk_001"),
            query_term_coverage=1.0,
        )
        return answer_from_retrieval_response(
            request=request,
            retrieval_response=RetrieveResponse(
                status="ok",
                query=request.query,
                request_id=context.request_id,
                trace_id=context.trace_id,
                total_results=1,
                results=[record],
            ),
            provider=provider,
        )

    registry = CollectorRegistry()
    app = create_app(answer_handler=handler, api_metrics=create_api_metrics(registry=registry))
    return app, registry


def test_row_of_a_rejected_prompt(audit_log: pytest.LogCaptureFixture) -> None:
    provider = FixedAnswerProvider(FABRICATED_ANSWER)
    app, registry = rejected_prompt_app(provider)

    response = post(app, "/answer", {"query": QUERY, "llm_provider": "ollama"})
    audit = audit_record(audit_log)

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "ANSWER_GENERATION_FAILED"
    assert provider.calls == 0
    assert audit.error_reason == PROMPT_REJECTED_REASON == "prompt_rejected"
    assert row(registry) == expected_row(
        requests={("error", "generation_failed"): 1.0},
        selected=1.0,
        failures={"prompt_rejected": 1.0},
        duration_observations=1.0,
    )


@pytest.mark.parametrize(
    ("record", "outcome"),
    (
        ({"score": -0.2}, "below_relevance_floor"),
        ({"score": 0.0}, "below_relevance_floor"),
        ({"text": "   "}, "malformed_output"),
        ({"document_id": "  "}, "malformed_output"),
    ),
)
def test_the_search_path_stops_a_record_the_prompt_builder_would_reject(
    record: dict[str, Any],
    outcome: str,
) -> None:
    app, registry = build_app(found({**search_record(), **record}))

    response = post(app, "/answer", {"query": QUERY})
    result = row(registry)

    assert "prompt_rejected" not in result["failures"]
    if response.status_code == 200:
        assert result["refusals"] == {outcome: 1.0}
    else:
        assert (response.status_code, result["failures"]) == (503, {outcome: 1.0})


def test_row_of_a_failed_search(audit_log: pytest.LogCaptureFixture) -> None:
    app, registry = build_app(missing_index)

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert response.status_code == 503
    assert audit.error_reason == "index_unavailable"
    assert row(registry) == expected_row(
        requests={("error", "retrieval_failed"): 1.0},
        selected=1.0,
        failures={"index_unavailable": 1.0},
        duration_observations=1.0,
    )


def test_row_of_a_failed_provider_call(audit_log: pytest.LogCaptureFixture) -> None:
    provider = FixedAnswerProvider(fails=True)
    app, registry = build_app(found(search_record()), provider)

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert response.status_code == 503
    assert provider.calls == 1
    assert audit.error_reason == "generation_failed"
    assert row(registry) == expected_row(
        requests={("error", "generation_failed"): 1.0},
        selected=1.0,
        calls={"failed": 1.0},
        provider_failure=1.0,
        failures={"generation_failed": 1.0},
        duration_observations=1.0,
    )
    assert registry.get_sample_value(
        "project5_llm_provider_failure_total",
        {"provider": "mock", "error_code": "ANSWER_GENERATION_FAILED"},
    ) == 1.0


def test_row_of_an_unavailable_provider(audit_log: pytest.LogCaptureFixture) -> None:
    provider = FixedAnswerProvider(available=False)
    app, registry = build_app(found(search_record()), provider)

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)

    assert response.status_code == 503
    assert provider.calls == 0
    assert audit.error_reason == "provider_unavailable"
    assert row(registry) == expected_row(
        requests={("error", "generation_failed"): 1.0},
        selected=1.0,
        provider_failure=1.0,
        failures={"provider_unavailable": 1.0},
        duration_observations=1.0,
    )


def test_row_of_a_provider_lost_during_its_call(
    audit_log: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    provider = FixedAnswerProvider()

    def lose_the_connection(request: LlmGenerationRequest) -> LlmGenerationResult:
        provider.calls += 1
        raise LlmProviderUnavailableError("Ollama API connection lost: RemoteDisconnected")

    monkeypatch.setattr(provider, "generate", lose_the_connection)
    app, registry = build_app(found(search_record()), provider)

    response = post(app, "/answer", {"query": QUERY})
    audit = audit_record(audit_log)
    failure = next(r for r in audit_log.records if r.name == "project5_ai.api.failures")

    assert response.status_code == 503
    assert "connection lost" not in response.text
    assert audit.error_reason == "provider_unavailable"
    assert "connection lost: RemoteDisconnected" in failure.detail
    # The provider was reached, so the call counts, whatever ended it.
    assert row(registry) == expected_row(
        requests={("error", "generation_failed"): 1.0},
        selected=1.0,
        calls={"failed": 1.0},
        provider_failure=1.0,
        failures={"provider_unavailable": 1.0},
        duration_observations=1.0,
    )


def test_row_of_a_refused_request(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="project5_ai")
    app, registry = build_app(found(search_record()))

    response = post(app, "/answer", {"query": "q" * 2_001})
    lines = [record.getMessage() for record in caplog.records]

    assert response.status_code == 422
    assert len(lines) == 1
    assert lines[0].startswith("request_invalid ")
    assert row(registry) == expected_row(invalid={"answer": 1.0})


def test_refused_requests_are_counted_by_route_and_never_by_path() -> None:
    app, registry = build_app(found(search_record()))

    refused = [
        post(app, "/answer", {"query": QUERY, "llm_provider": "someone-else"}),
        post(app, "/answer?zzparam=1", {"zzfield": 1}),
        post(app, "/retrieve", {"query": QUERY, "mode": "telepathy"}),
        post(app, "/documents/search", {}),
    ]

    assert [response.status_code for response in refused] == [422, 422, 422, 422]
    assert row(registry) == expected_row(
        invalid={"answer": 2.0, "retrieve": 1.0, "documents_search": 1.0}
    )
    assert INVALID_REQUEST_ENDPOINTS == ("documents_search", "retrieve", "answer", "other")
    assert invalid_request_endpoint("/answer") == "answer"
    for path in ("/answer/", "/ANSWER", "/metrics", "/zzpath", "", "/answer?zzparam=1"):
        assert invalid_request_endpoint(path) == "other"


def test_a_failed_search_on_the_other_routes_is_an_error_and_not_an_empty_retrieval() -> None:
    app, registry = build_app(missing_index)

    retrieve_response = post(app, "/retrieve", {"query": QUERY})
    search_response = post(app, "/documents/search", {"query": QUERY, "mode": "vector"})

    assert (retrieve_response.status_code, search_response.status_code) == (503, 503)
    assert counters(registry) == {
        "project5_retrieval_requests_total{mode=hybrid,status=error}": 1.0,
        "project5_document_search_requests_total{mode=vector,status=error}": 1.0,
    }


def test_retrieve_and_document_search_count_their_own_requests() -> None:
    app, registry = build_app(found(search_record()))
    empty_app, empty_registry = build_app(found())

    post(app, "/retrieve", {"query": QUERY})
    post(app, "/documents/search", {"query": QUERY, "mode": "keyword"})
    post(empty_app, "/retrieve", {"query": QUERY})
    post(empty_app, "/documents/search", {"query": QUERY})

    assert counters(registry) == {
        "project5_retrieval_requests_total{mode=hybrid,status=ok}": 1.0,
        "project5_document_search_requests_total{mode=keyword,status=ok}": 1.0,
    }
    assert counters(empty_registry) == {
        "project5_retrieval_requests_total{mode=hybrid,status=empty}": 1.0,
        "project5_empty_retrieval_total{endpoint=retrieve,mode=hybrid}": 1.0,
        "project5_document_search_requests_total{mode=hybrid,status=empty}": 1.0,
    }


def test_no_label_value_can_come_from_a_client() -> None:
    app, registry = build_app(found(search_record()), FixedAnswerProvider(FABRICATED_ANSWER))

    post(app, "/answer", {"query": "zzquery-text"})
    post(app, "/retrieve", {"query": "zzquery-text"})
    post(app, "/documents/search", {"query": "zzquery-text"})
    asyncio.run(
        _call_with_headers(app, {"X-Request-ID": "zzrequest-id", "X-Trace-ID": "zztrace-id"})
    )
    post(app, "/answer?zzparam=1", {"zzfield": "zzvalue"})
    post(app, "/retrieve", {"query": "zzquery-text", "mode": "zzmode"})

    def fail(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        raise AnswerServiceError("zzdetail", reason="zzreason")

    failures_registry = CollectorRegistry()
    failing_app = create_app(
        answer_handler=fail,
        api_metrics=create_api_metrics(registry=failures_registry),
    )
    post(failing_app, "/answer", {"query": "zzquery-text"})
    post(build_app(missing_index)[0], "/answer", {"query": "zzquery-text"})
    body = get(app, "/metrics").text + get(failing_app, "/metrics").text
    by_metric = {
        ("project5_answer_refusals_total", "reason"): set(ANSWER_REFUSAL_REASONS),
        ("project5_answer_failures_total", "reason"): set(ANSWER_FAILURE_REASONS),
        ("project5_empty_retrieval_total", "endpoint"): {"retrieve", "answer"},
        ("project5_request_invalid_total", "endpoint"): set(INVALID_REQUEST_ENDPOINTS),
        ("project5_request_too_large_total", "endpoint"): set(INVALID_REQUEST_ENDPOINTS),
    }
    allowed = {
        "status": {"ok", "empty", "error"},
        "mode": {"vector", "keyword", "hybrid"},
        "answer_status": {
            "ok",
            "insufficient_evidence",
            "error",
            "retrieval_failed",
            "generation_failed",
        },
        "provider": {"mock", "ollama", "fixed"},
        "error_code": {"ANSWER_GENERATION_FAILED"},
        "outcome": set(PROVIDER_CALL_OUTCOMES),
        "index_name": {"project5_local"},
        "backend": {"local_numpy"},
    }
    seen = {**samples(registry), **samples(failures_registry)}

    assert "zz" not in body
    assert failures_registry.get_sample_value(
        "project5_answer_failures_total", {"reason": "other"}
    ) == 1.0
    assert registry.get_sample_value(
        "project5_request_invalid_total", {"endpoint": "answer"}
    ) == 1.0
    for (name, labels), _value in seen.items():
        for key, value in labels:
            if key == "le":
                continue
            values = by_metric.get((name, key), allowed.get(key))
            assert values is not None, (name, key)
            assert value in values, (name, key, value)


async def _call_with_headers(app: FastAPI, headers: dict[str, str]) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post("/answer", json={"query": QUERY}, headers=headers)


def test_refusal_reasons_are_a_fixed_set_and_anything_else_is_other() -> None:
    registry = CollectorRegistry()
    metrics = create_api_metrics(registry=registry)

    observe_answer_refusal(metrics=metrics, reason="a reason nobody defined")
    observe_answer_refusal(metrics=metrics, reason="below_min_score")

    assert ANSWER_REFUSAL_REASONS == (
        EMPTY_RETRIEVAL_REASON,
        BELOW_RELEVANCE_FLOOR_REASON,
        "below_min_score",
        EVIDENCE_TOO_LARGE_REASON,
        PROVIDER_DECLINED_REASON,
        "named_entity_not_found",
        "no_summary_record",
        "instruction_in_question",
        "not_answerable_from_records",
        "other",
    )
    assert counters(registry) == {
        "project5_answer_refusals_total{reason=other}": 1.0,
        "project5_answer_refusals_total{reason=below_min_score}": 1.0,
    }
    assert answer_refusal_reason({}) == "other"
    assert answer_refusal_reason({"reason": 7}) == "other"
    assert answer_refusal_reason({"reason": "zzquery-text"}) == "other"
    assert answer_refusal_reason({"reason": "empty_retrieval"}) == "empty_retrieval"
    assert answer_refusal_reason(
        {"reason": "empty_retrieval", "relevance_gate": {"usable": 0}}
    ) == "empty_retrieval"
    assert answer_refusal_reason(
        {"reason": "empty_retrieval", "relevance_gate": {"usable": True}}
    ) == "empty_retrieval"
    assert answer_refusal_reason(
        {"reason": "empty_retrieval", "relevance_gate": {"usable": 2}}
    ) == "empty_retrieval"
    assert answer_refusal_reason({"reason": "below_min_score"}) == "below_min_score"
    assert answer_refusal_reason(
        {"reason": "below_relevance_floor", "relevance_gate": {"usable": 2}}
    ) == "below_relevance_floor"


def test_provider_reasons_and_call_outcomes_are_fixed_sets() -> None:
    metrics = create_api_metrics(registry=CollectorRegistry())

    assert PROVIDER_FAILURE_REASONS == {"provider_unavailable", "generation_failed"}
    assert PROMPT_REJECTED_REASON not in PROVIDER_FAILURE_REASONS
    assert AnswerServiceError().reason == metrics_module.PROVIDER_GENERATION_FAILED_REASON
    assert PROVIDER_CALL_OUTCOMES == ("completed", "failed")
    assert ANSWER_FAILURE_REASONS == (
        *(reason.value for reason in SearchFailureReason),
        PROMPT_REJECTED_REASON,
        "provider_unavailable",
        "generation_failed",
        "unsupported_provider",
        "other",
    )
    assert len(set(ANSWER_FAILURE_REASONS)) == len(ANSWER_FAILURE_REASONS) == 10
    observe_answer_failure(metrics=metrics, reason="zzreason")
    observe_answer_failure(metrics=metrics, reason="timeout")
    assert counters(metrics.registry) == {
        "project5_answer_failures_total{reason=other}": 1.0,
        "project5_answer_failures_total{reason=timeout}": 1.0,
    }
    with pytest.raises(ValueError, match="unknown provider call outcome"):
        observe_llm_provider_call(metrics=metrics, provider="mock", outcome="maybe")
    with pytest.raises(ValueError, match="unknown index status"):
        set_index_status(metrics=metrics, status="fine", **INDEX_LABELS)


def test_what_the_response_says_decides_the_provider_call_and_the_offered_count() -> None:
    assert provider_was_called({"provider_called": True}, provider_name=None) is True
    assert provider_was_called({"provider_called": False}, provider_name="mock") is False
    assert provider_was_called({}, provider_name="mock") is True
    assert provider_was_called({"provider_called": "yes"}, provider_name=None) is False
    assert offered_result_count({"retrieval_total_results": 0}, fallback=3) == 0
    assert offered_result_count({"retrieval_total_results": 2}, fallback=0) == 2
    assert offered_result_count({}, fallback=3) == 3
    assert offered_result_count({"retrieval_total_results": "many"}, fallback=3) == 3
    assert offered_result_count({"retrieval_total_results": True}, fallback=3) == 3
    assert offered_result_count({"retrieval_total_results": -1}, fallback=3) == 3


def test_latency_buckets_reach_the_timeouts_and_keep_the_earlier_boundaries() -> None:
    registry = CollectorRegistry()
    metrics = create_api_metrics(registry=registry)

    observe_answer_response(
        metrics=metrics,
        status="ok",
        answer_status="ok",
        provider="ollama",
        generation_latency_ms=45_000.0,
    )
    observe_retrieval_response(
        metrics=metrics,
        status="error",
        mode="hybrid",
        latency_ms=15_050.0,
        result_count=0,
    )

    def bucket(name: str, labels: dict[str, str], le: str) -> float | None:
        return registry.get_sample_value(name + "_bucket", {**labels, "le": le})

    generation = {"provider": "ollama", "answer_status": "ok"}
    retrieval = {"status": "error", "mode": "hybrid"}
    assert DEFAULT_LATENCY_BUCKETS_SECONDS[-1] == 10.0
    assert RETRIEVAL_LATENCY_BUCKETS_SECONDS == (*DEFAULT_LATENCY_BUCKETS_SECONDS, 20.0)
    assert GENERATION_LATENCY_BUCKETS_SECONDS == (
        *DEFAULT_LATENCY_BUCKETS_SECONDS,
        20.0,
        30.0,
        60.0,
        120.0,
    )
    assert ANSWER_REQUEST_DURATION_BUCKETS_SECONDS == (*GENERATION_LATENCY_BUCKETS_SECONDS, 300.0)
    assert RETRIEVAL_LATENCY_BUCKETS_SECONDS[-1] > DEFAULT_SEARCH_TIMEOUT_SECONDS
    assert GENERATION_LATENCY_BUCKETS_SECONDS[-1] >= OLLAMA_DEFAULT_TIMEOUT_SECONDS
    name = "project5_answer_generation_latency_seconds"
    assert [bucket(name, generation, le) for le in ("10.0", "30.0", "60.0", "120.0", "+Inf")] == [
        0.0,
        0.0,
        1.0,
        1.0,
        1.0,
    ]
    name = "project5_retrieval_latency_seconds"
    assert [bucket(name, retrieval, le) for le in ("10.0", "20.0", "+Inf")] == [0.0, 1.0, 1.0]


def replace_file(path: Path, data: bytes) -> None:
    """Write a file the way the index writer does: a new file renamed over the old one."""
    staging = path.with_name("." + path.name + ".tmp")
    staging.write_bytes(data)
    os.replace(staging, path)


def write_plain_index(index_path: Path, document_count: int) -> None:
    index_path.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"document_id": f"doc_{number}"}) for number in range(document_count)]
    replace_file(index_path / "documents.jsonl", "".join(line + "\n" for line in lines).encode())
    replace_file(index_path / "vectors.npy", b"vectors")
    replace_file(
        index_path / "manifest.json",
        json.dumps({"files": {"vectors": "vectors.npy", "documents": "documents.jsonl"}}).encode(),
    )


def write_hashed_index(index_path: Path, document_count: int, *, consistent: bool) -> None:
    write_plain_index(index_path, document_count)
    replace_file(index_path / "vectors.npy", b"vectors")
    digests = {
        "vectors": hashlib.sha256(b"vectors").hexdigest(),
        "documents": hashlib.sha256((index_path / "documents.jsonl").read_bytes()).hexdigest(),
    }
    if not consistent:
        digests["documents"] = "0" * 64
    replace_file(index_path / "manifest.json", json.dumps({"files_sha256": digests}).encode())


def index_gauges(registry: CollectorRegistry) -> tuple[float | None, dict[str, float | None]]:
    count = registry.get_sample_value("project5_index_document_count", INDEX_LABELS)
    statuses = {
        status: registry.get_sample_value(
            "project5_index_status", {**INDEX_LABELS, "status": status}
        )
        for status in INDEX_STATUSES
    }
    return count, statuses


def test_the_index_gauges_have_no_value_until_the_first_scrape(tmp_path: Path) -> None:
    app, registry = build_app(found(), index_path=tmp_path / "index")

    assert index_gauges(registry) == (None, {"ok": None, "empty": None, "error": None})

    get(app, "/metrics")

    assert index_gauges(registry) == (0.0, {"ok": 0.0, "empty": 1.0, "error": 0.0})


def test_the_index_gauges_agree_with_the_index_status_endpoint(tmp_path: Path) -> None:
    index_path = tmp_path / "index"
    app, registry = build_app(found(), index_path=index_path)
    seen: list[tuple[tuple[str, int], tuple[float | None, dict[str, float | None]]]] = []

    def scrape() -> None:
        body = get(app, "/metrics").text
        status = get(app, "/index/status").json()
        seen.append(((status["status"], status["document_count"]), index_gauges(registry)))
        assert "project5_index_document_count{" in body

    scrape()
    write_plain_index(index_path, 3)
    scrape()
    write_hashed_index(index_path, 5, consistent=True)
    scrape()
    write_hashed_index(index_path, 5, consistent=False)
    scrape()

    assert seen == [
        (("empty", 0), (0.0, {"ok": 0.0, "empty": 1.0, "error": 0.0})),
        (("ok", 3), (3.0, {"ok": 1.0, "empty": 0.0, "error": 0.0})),
        (("ok", 5), (5.0, {"ok": 1.0, "empty": 0.0, "error": 0.0})),
        (("error", 0), (0.0, {"ok": 0.0, "empty": 0.0, "error": 1.0})),
    ]


def ok_state(document_count: int) -> IndexState:
    return IndexState(status="ok", reason="ok", document_count=document_count)


def test_an_unchanged_index_is_not_read_again(tmp_path: Path) -> None:
    index_path = tmp_path / "index"
    write_plain_index(index_path, 2)
    cache = IndexStateCache(index_path=index_path, read_state=lambda: ok_state(2))

    def reads_after(calls: int) -> int:
        for _call_number in range(calls):
            cache.get()
        return cache.read_count

    first = reads_after(5)
    (index_path / "documents.jsonl").write_text("{}\n{}\n{}\n")
    second = reads_after(3)
    (index_path / "manifest.json.next").write_text("{}")
    third = reads_after(2)

    assert (first, second, third) == (1, 2, 3)
    assert len(index_files_signature(index_path)) == len(INDEX_SIGNATURE_FILENAMES) == 8
    assert index_files_signature(tmp_path / "missing") == (None,) * 8


def test_an_index_that_cannot_be_read_shows_as_an_error_with_no_documents(
    tmp_path: Path,
) -> None:
    answers: list[Any] = [
        OSError("unreadable"),
        ("nonsense", 4),
        IndexState(status="ok", reason="a reason nobody defined", document_count=4),
        IndexState(status="fine", reason="ok", document_count=4),
        IndexState(status="ok", reason="ok", document_count=-1),
        IndexState(status="ok", reason="ok", document_count=True),
        IndexState(status="ok", reason="ok", document_count="4"),  # type: ignore[arg-type]
        ok_state(4),
    ]

    def read_state() -> Any:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    seen = []
    for _answer in list(answers):
        state = IndexStateCache(index_path=tmp_path / "index", read_state=read_state).get()
        seen.append((state.status, state.reason, state.document_count, state.error_class))

    assert seen == [
        ("error", "index_unreadable", 0, "OSError"),
        ("error", "index_unreadable", 0, "InvalidIndexState"),
        ("error", "index_unreadable", 0, "InvalidIndexState"),
        *[("error", "index_unreadable", 0, "InvalidIndexState")] * 4,
        ("ok", "ok", 4, None),
    ]


def test_a_write_that_lands_during_the_read_causes_one_more_read(tmp_path: Path) -> None:
    index_path = tmp_path / "index"
    write_plain_index(index_path, 2)
    counts = [2, 3]
    reads: list[int] = []

    def read_state() -> IndexState:
        count = counts[len(reads)]
        reads.append(count)
        if len(reads) == 1:
            write_plain_index(index_path, 3)
        return ok_state(count)

    cache = IndexStateCache(index_path=index_path, read_state=read_state)

    seen = [cache.get().document_count for _call_number in range(4)]

    assert seen == [2, 3, 3, 3]
    assert reads == [2, 3]
    assert cache.read_count == 2


def test_metrics_still_answers_when_reading_the_index_raises(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken(index_path: Path) -> Any:
        raise RuntimeError("zzbroken index reader")

    monkeypatch.setattr(app_module, "read_index_state", broken)
    app, registry = build_app(found(search_record()), index_path=tmp_path / "index")

    post(app, "/answer", {"query": QUERY})
    response = get(app, "/metrics")

    assert response.status_code == 200
    assert "zzbroken" not in response.text
    assert (
        "project5_answer_requests_total{answer_status=\"ok\",provider=\"mock\",status=\"ok\"} 1.0"
    ) in response.text
    assert "# TYPE project5_retrieval_latency_seconds histogram" in response.text
    assert "# TYPE project5_request_invalid_total counter" in response.text
    assert index_gauges(registry) == (0.0, {"ok": 0.0, "empty": 0.0, "error": 1.0})


def test_the_index_is_read_in_a_worker_thread_and_not_on_the_event_loop(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    index_path = tmp_path / "index"
    write_plain_index(index_path, 2)
    real_read_index_state = app_module.read_index_state
    reader_threads: list[int] = []

    def recording(index_path: Path) -> Any:
        reader_threads.append(threading.get_ident())
        return real_read_index_state(index_path)

    monkeypatch.setattr(app_module, "read_index_state", recording)
    app, registry = build_app(found(), index_path=index_path)
    route = next(item for item in app.routes if getattr(item, "path", None) == "/metrics")

    async def scrape() -> tuple[int, httpx.Response]:
        return threading.get_ident(), await _call(app, "GET", "/metrics", None)

    loop_thread, response = asyncio.run(scrape())

    assert not inspect.iscoroutinefunction(route.endpoint)
    assert response.status_code == 200
    assert len(reader_threads) == 1
    assert reader_threads[0] != loop_thread
    assert index_gauges(registry)[0] == 2.0


def test_the_index_status_gauge_has_exactly_one_series_at_one(tmp_path: Path) -> None:
    index_path = tmp_path / "index"
    app, registry = build_app(found(), index_path=index_path)
    seen: list[dict[str, float | None]] = []

    for consistent in (True, False, True, False, True):
        write_hashed_index(index_path, 4, consistent=consistent)
        get(app, "/metrics")
        seen.append(index_gauges(registry)[1])

    ok = {"ok": 1.0, "empty": 0.0, "error": 0.0}
    error = {"ok": 0.0, "empty": 0.0, "error": 1.0}
    assert seen == [ok, error, ok, error, ok]
    for statuses in seen:
        assert sorted(statuses) == sorted(INDEX_STATUSES)
        assert sorted(statuses.values()) == [0.0, 0.0, 1.0]
