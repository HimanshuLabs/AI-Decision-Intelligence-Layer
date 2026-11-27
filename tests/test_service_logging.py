"""Tests for the service log: what a running API writes for each kind of request."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Iterator
from io import StringIO
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from project5_ai import logging_config
from project5_ai.api.answer_audit import (
    answer_failure_audit_payload,
    answer_response_audit_payload,
)
from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.errors import (
    LOG_DETAIL_LIMIT,
    LOG_ID_LIMIT,
    LOG_QUERY_LIMIT,
    LOG_TRUNCATION_MARK,
    capped_text,
    log_request_failure,
)
from project5_ai.api.retrieve_service import retrieve_documents_with_local_index
from project5_ai.api.schemas import (
    AnswerRequest,
    AnswerResponse,
    RetrieveRequest,
    RetrieveResponse,
)
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.llm import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmTokenUsage,
)
from project5_ai.logging_config import (
    SERVICE_LOGGER_NAME,
    RequestIdFilter,
    configure_service_logging,
    remove_service_logging,
    request_context,
    service_log_level,
)
from project5_ai.retrieval.search_protocol import build_search_output

HEADERS = {"X-Request-ID": "req_log", "X-Trace-ID": "trace_log"}
QUERY = "Which event shows user_001 viewed sku_001?"
FABRICATED_ANSWER = "Event evt_sample_001 was a zzrefund of 0.4242 by Zanzibar [1]."
FABRICATED_FRAGMENTS = ("zzrefund", "0.4242", "Zanzibar")
PRIVATE_PATH = "/srv/private/index/manifest.json"
RECORD_TEXT = (
    "Real-time-personalization-pipeline streaming event record evt_sample_001 from events_sample. "
    "User user_001 performed event product_view for product sku_001."
)
FAILURE_LOGGER_NAME = "project5_ai.api.failures"
AUDIT_LOGGER_NAME = "project5_ai.api.answer_audit"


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
        )


def search_record(coverage: float = 1.0) -> dict[str, Any]:
    return {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": RECORD_TEXT,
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


def found(coverage: float = 1.0) -> Any:
    def runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=[search_record(coverage)])),
            stderr="",
        )

    return runner


def missing_index(command: list[str], timeout_seconds: float) -> SearchCommandResult:
    return SearchCommandResult(
        returncode=3,
        stdout="",
        stderr=f"missing vector index file: {PRIVATE_PATH}",
    )


def build_app(runner: Any, provider: LlmProvider | None = None) -> FastAPI:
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

    return create_app(answer_handler=answer, retrieve_handler=retrieve)


async def _post(app: FastAPI, path: str, payload: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(path, json=payload, headers=HEADERS)


def post(app: FastAPI, path: str, payload: Any) -> httpx.Response:
    return asyncio.run(_post(app, path, payload))


@pytest.fixture
def service_log() -> Iterator[StringIO]:
    stream = StringIO()
    configure_service_logging(stream)
    try:
        yield stream
    finally:
        remove_service_logging()


def lines_of(stream: StringIO) -> list[dict[str, Any]]:
    return [json.loads(line) for line in stream.getvalue().splitlines()]


def service_handlers() -> list[logging.Handler]:
    logger = logging.getLogger(SERVICE_LOGGER_NAME)
    return [handler for handler in logger.handlers if isinstance(handler, logging.StreamHandler)]


def test_creating_the_app_attaches_no_handler() -> None:
    before = list(logging.getLogger(SERVICE_LOGGER_NAME).handlers)

    create_app()

    assert logging.getLogger(SERVICE_LOGGER_NAME).handlers == before


def test_service_logging_attaches_one_handler_to_the_project_logger_only() -> None:
    root_handlers = list(logging.getLogger().handlers)
    server_handlers = list(logging.getLogger("uvicorn").handlers)
    project_handlers = list(logging.getLogger(SERVICE_LOGGER_NAME).handlers)

    try:
        first = configure_service_logging(StringIO())
        second = configure_service_logging(StringIO())
        attached = [
            handler
            for handler in logging.getLogger(SERVICE_LOGGER_NAME).handlers
            if handler not in project_handlers
        ]

        assert attached == [second]
        assert first not in logging.getLogger(SERVICE_LOGGER_NAME).handlers
        assert logging.getLogger(SERVICE_LOGGER_NAME).level == logging.INFO
        assert logging.getLogger().handlers == root_handlers
        assert logging.getLogger("uvicorn").handlers == server_handlers
    finally:
        remove_service_logging()

    assert logging.getLogger(SERVICE_LOGGER_NAME).handlers == project_handlers
    assert logging.getLogger(SERVICE_LOGGER_NAME).level == logging.NOTSET


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        (None, "INFO"),
        ("", "INFO"),
        ("warning", "WARNING"),
        ("  DEBUG ", "DEBUG"),
        ("ERROR", "ERROR"),
        ("verbose", "INFO"),
        ("10", "INFO"),
    ),
)
def test_the_level_comes_from_one_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
    value: str | None,
    expected: str,
) -> None:
    if value is None:
        monkeypatch.delenv("PROJECT5_LOG_LEVEL", raising=False)
    else:
        monkeypatch.setenv("PROJECT5_LOG_LEVEL", value)

    assert service_log_level() == expected


def test_service_logging_reads_no_settings_and_no_env_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the service log must not load settings or a .env file")

    monkeypatch.setattr(logging_config, "get_settings", refuse)
    monkeypatch.delenv("PROJECT5_LOG_LEVEL", raising=False)

    try:
        handler = configure_service_logging(StringIO())

        assert handler.level == logging.INFO
    finally:
        remove_service_logging()


def test_a_warning_level_drops_the_record_of_a_completed_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROJECT5_LOG_LEVEL", "WARNING")
    stream = StringIO()
    configure_service_logging(stream)

    try:
        response = post(build_app(found()), "/answer", {"query": QUERY})
    finally:
        remove_service_logging()

    assert response.status_code == 200
    assert stream.getvalue() == ""


def test_a_completed_answer_writes_one_audit_line(service_log: StringIO) -> None:
    response = post(build_app(found()), "/answer", {"query": QUERY})
    lines = lines_of(service_log)

    assert response.status_code == 200
    assert len(lines) == 1
    line = lines[0]
    assert (line["level"], line["logger"], line["message"]) == (
        "INFO",
        AUDIT_LOGGER_NAME,
        "answer completed",
    )
    assert line["request_id"] == "req_log"
    extra = line["extra"]
    assert extra["event"] == "answer.completed"
    assert extra["trace_id"] == "trace_log"
    assert (extra["query"], extra["query_length"]) == (QUERY, len(QUERY))
    assert (extra["retrieval_status"], extra["answer_status"]) == ("ok", "ok")
    assert extra["relevance_gate"] == {
        "retrieved": 1,
        "usable": 1,
        "dropped_below_floor": 0,
        "dropped_non_positive_score": 0,
    }
    assert (extra["retrieval_total_results"], extra["evidence_dropped_for_size"]) == (1, 0)
    assert (extra["total_results"], extra["evidence_count"]) == (1, 1)
    assert extra["citations"] == ["[1]"]
    assert extra["provider_name"] == "mock"
    assert extra["prompt_version"] == response.json()["prompt_version"]
    assert extra["failure_reason"] is None
    assert "answer" not in extra
    assert "Mock grounded answer" not in service_log.getvalue()
    assert RECORD_TEXT not in service_log.getvalue()


def test_a_withheld_answer_writes_an_audit_line_and_a_failure_line(
    service_log: StringIO,
) -> None:
    app = build_app(found(), FixedAnswerProvider(FABRICATED_ANSWER))

    response = post(app, "/answer", {"query": QUERY})
    lines = lines_of(service_log)

    assert response.status_code == 200
    assert response.json()["answer_status"] == "error"
    assert [(line["logger"], line["level"]) for line in lines] == [
        (AUDIT_LOGGER_NAME, "WARNING"),
        (FAILURE_LOGGER_NAME, "WARNING"),
    ]
    audit, failure = (line["extra"] for line in lines)
    assert (lines[0]["message"], audit["event"]) == ("answer withheld", "answer.withheld")
    assert audit["failure_reason"] == "grounding_rejected"
    assert audit["grounding_validation"]["unsupported_reasons"] == [
        "unsupported_number:[1]",
        "unsupported_name:[1]",
    ]
    assert lines[1]["message"].startswith(
        "answer_withheld request_id=req_log trace_id=trace_log reason=grounding_rejected "
    )
    assert (failure["event"], failure["reason"]) == ("answer_withheld", "grounding_rejected")
    assert failure["detail"] == "reasons=unsupported_number:[1]; unsupported_name:[1]"
    assert all(line["request_id"] == "req_log" for line in lines)
    assert all(fragment not in service_log.getvalue() for fragment in FABRICATED_FRAGMENTS)


def test_a_gate_refusal_is_a_completed_answer_with_its_reason_and_counts(
    service_log: StringIO,
) -> None:
    response = post(build_app(found(coverage=0.0)), "/answer", {"query": QUERY})
    lines = lines_of(service_log)

    assert response.status_code == 200
    assert response.json()["answer_metadata"]["reason"] == "below_relevance_floor"
    assert len(lines) == 1
    extra = lines[0]["extra"]
    assert (lines[0]["level"], extra["event"]) == ("INFO", "answer.completed")
    assert (extra["retrieval_status"], extra["answer_status"]) == (
        "empty",
        "insufficient_evidence",
    )
    assert extra["failure_reason"] == "below_relevance_floor"
    assert extra["provider_called"] is False
    assert extra["relevance_gate"] == {
        "retrieved": 1,
        "usable": 0,
        "dropped_below_floor": 1,
        "dropped_non_positive_score": 0,
    }
    assert (extra["retrieval_total_results"], extra["total_results"]) == (0, 0)
    assert extra["evidence_dropped_for_size"] is None


def test_a_refused_request_writes_one_warning_line(service_log: StringIO) -> None:
    long_query = "q" * 2_001

    response = post(build_app(found()), "/answer", {"query": long_query, "surprise": 1})
    lines = lines_of(service_log)

    assert response.status_code == 422
    assert len(lines) == 1
    line = lines[0]
    assert (line["level"], line["logger"]) == ("WARNING", FAILURE_LOGGER_NAME)
    assert line["request_id"] == "req_log"
    assert line["message"].startswith(
        "request_invalid request_id=req_log trace_id=trace_log reason=invalid_request "
        "path=\"/answer\" "
    )
    extra = line["extra"]
    assert (extra["event"], extra["reason"], extra["path"]) == (
        "request_invalid",
        "invalid_request",
        "/answer",
    )
    assert extra["error_count"] == 2
    assert sorted(extra["errors"]) == [
        "extra_forbidden@body.surprise",
        "string_too_long@body.query",
    ]
    assert "qqqq" not in service_log.getvalue()


def test_a_search_failure_is_an_error_line_and_the_path_stays_in_the_log(
    service_log: StringIO,
) -> None:
    app = build_app(missing_index)

    retrieve_response = post(app, "/retrieve", {"query": QUERY})
    answer_response = post(app, "/answer", {"query": QUERY})
    lines = lines_of(service_log)
    failures = [line for line in lines if line["logger"] == FAILURE_LOGGER_NAME]
    audits = [line for line in lines if line["logger"] == AUDIT_LOGGER_NAME]

    assert (retrieve_response.status_code, answer_response.status_code) == (503, 503)
    assert PRIVATE_PATH not in retrieve_response.text + answer_response.text
    assert [line["level"] for line in failures] == ["ERROR", "ERROR"]
    assert all(line["request_id"] == "req_log" for line in lines)
    for line in failures:
        extra = line["extra"]
        assert (extra["event"], extra["reason"]) == ("search_failed", "index_unavailable")
        assert extra["detail"] == f"exit_code=3 stderr=missing vector index file: {PRIVATE_PATH}"
        assert (extra["query"], extra["query_length"]) == (QUERY, len(QUERY))
        assert line["message"].startswith(
            "search_failed request_id=req_log trace_id=trace_log reason=index_unavailable "
        )
    assert len(audits) == 1
    assert (audits[0]["level"], audits[0]["message"]) == ("WARNING", "answer retrieval failed")
    assert audits[0]["extra"]["event"] == "answer.failed"
    assert audits[0]["extra"]["error_reason"] == "index_unavailable"
    assert PRIVATE_PATH not in json.dumps(audits[0])


def test_every_line_is_one_json_object_and_only_failure_lines_cut_the_query(
    service_log: StringIO,
) -> None:
    query = "line one\nline two \"quoted\" " + "word " * 300
    normal = " ".join(query.split("\n")).strip()

    post(build_app(found()), "/answer", {"query": query})
    post(build_app(found(), FixedAnswerProvider(FABRICATED_ANSWER)), "/answer", {"query": query})
    post(build_app(missing_index), "/answer", {"query": query})
    raw_lines = service_log.getvalue().splitlines()
    lines = lines_of(service_log)

    assert len(raw_lines) == 5
    assert all(line.startswith("{") and line.endswith("}") for line in raw_lines)
    assert all(line.isascii() for line in raw_lines)
    assert [line["logger"] for line in lines] == [
        AUDIT_LOGGER_NAME,
        AUDIT_LOGGER_NAME,
        FAILURE_LOGGER_NAME,
        AUDIT_LOGGER_NAME,
        FAILURE_LOGGER_NAME,
    ]
    for raw_line, line in zip(raw_lines, lines, strict=True):
        extra = line["extra"]
        assert extra["query_length"] == len(normal)
        if line["logger"] == AUDIT_LOGGER_NAME:
            assert extra["query"] == normal
        else:
            assert extra["query"] == normal[:LOG_QUERY_LIMIT] + LOG_TRUNCATION_MARK
            assert "word " * 30 not in raw_line


def test_audit_payloads_cut_the_ids_and_keep_the_whole_query() -> None:
    long_id = "r" * 500
    long_query = "why " * 100
    response = AnswerResponse(
        status="ok",
        query=long_query,
        request_id=long_id,
        trace_id=long_id,
        total_results=0,
        results=[],
        answer_status="ok",
        answer="An answer [1].",
        evidence_count=0,
        citations=[],
    )
    completed = answer_response_audit_payload(response)
    failed = answer_failure_audit_payload(
        request=AnswerRequest(query=long_query),
        context=ApiRequestContext(request_id=long_id, trace_id=long_id),
        error_code="RETRIEVAL_FAILED",
        error_reason="timeout",
        error_message="Search could not be completed.",
    )
    normal = long_query.strip()

    assert capped_text("short", 10) == "short"
    assert capped_text("x" * 11, 10) == "x" * 10 + LOG_TRUNCATION_MARK
    for payload in (completed, failed):
        assert payload["request_id"] == "r" * LOG_ID_LIMIT + LOG_TRUNCATION_MARK
        assert payload["trace_id"] == "r" * LOG_ID_LIMIT + LOG_TRUNCATION_MARK
        assert payload["query"] == normal
        assert payload["query_length"] == len(normal)
    assert len(normal) > LOG_QUERY_LIMIT
    assert (LOG_QUERY_LIMIT, LOG_ID_LIMIT, LOG_DETAIL_LIMIT) == (120, 80, 400)


def test_the_audit_record_tells_an_empty_prompt_from_an_empty_search() -> None:
    def payload_for(metadata: dict[str, Any]) -> dict[str, Any]:
        response = AnswerResponse(
            status="empty",
            query=QUERY,
            request_id="req_log",
            trace_id="trace_log",
            total_results=0,
            results=[],
            answer_status="insufficient_evidence",
            answer="Insufficient evidence: retrieval returned no usable context.",
            evidence_count=0,
            citations=[],
            answer_metadata=metadata,
        )
        return answer_response_audit_payload(response)

    gate = {"retrieved": 5, "usable": 2, "dropped_below_floor": 3, "dropped_non_positive_score": 0}
    nothing_fitted = payload_for(
        {
            "reason": "evidence_exceeds_prompt_limit",
            "retrieval_total_results": 2,
            "evidence_dropped_for_size": 2,
            "relevance_gate": gate,
        }
    )
    nothing_found = payload_for(
        {
            "reason": "empty_retrieval",
            "retrieval_total_results": 0,
            "relevance_gate": {**gate, "retrieved": 0, "usable": 0, "dropped_below_floor": 0},
        }
    )
    no_gate = payload_for({"reason": "empty_retrieval", "retrieval_total_results": "many"})

    assert nothing_fitted["retrieval_status"] == nothing_found["retrieval_status"] == "empty"
    assert nothing_fitted["relevance_gate"] == gate
    assert (
        nothing_fitted["retrieval_total_results"],
        nothing_fitted["evidence_dropped_for_size"],
        nothing_fitted["total_results"],
    ) == (2, 2, 0)
    assert nothing_found["relevance_gate"]["retrieved"] == 0
    assert (
        nothing_found["retrieval_total_results"],
        nothing_found["evidence_dropped_for_size"],
    ) == (0, None)
    assert (no_gate["relevance_gate"], no_gate["retrieval_total_results"]) == (None, None)


def test_a_record_keeps_its_own_request_id_outside_a_bound_request() -> None:
    def filtered(extra: dict[str, Any]) -> str:
        record = logging.makeLogRecord({"name": "project5_ai.test", "msg": "line", **extra})
        RequestIdFilter().filter(record)
        return str(record.request_id)

    assert filtered({}) == "-"
    assert filtered({"request_id": ""}) == "-"
    assert filtered({"request_id": "req_own"}) == "req_own"
    with request_context("req_bound"):
        assert filtered({}) == "req_bound"
        assert filtered({"request_id": "req_own"}) == "req_bound"


@pytest.mark.parametrize(
    ("event", "level"),
    (
        ("search_failed", logging.ERROR),
        ("answer_failed", logging.ERROR),
        ("answer_withheld", logging.WARNING),
    ),
)
def test_failure_lines_have_a_level_and_capped_fields(
    caplog: pytest.LogCaptureFixture,
    event: str,
    level: int,
) -> None:
    caplog.set_level(logging.WARNING, logger=FAILURE_LOGGER_NAME)

    log_request_failure(
        event=event,
        context=ApiRequestContext(request_id="i" * 200, trace_id="trace_log"),
        reason="timeout",
        query="q" * 2_000,
        detail="d" * 2_000,
    )
    record = caplog.records[-1]

    assert record.levelno == level
    assert record.event == event
    assert record.reason == "timeout"
    assert record.request_id == "i" * LOG_ID_LIMIT + LOG_TRUNCATION_MARK
    assert record.query == "q" * LOG_QUERY_LIMIT + LOG_TRUNCATION_MARK
    assert record.query_length == 2_000
    assert record.detail == "d" * LOG_DETAIL_LIMIT + LOG_TRUNCATION_MARK
    assert "q" * (LOG_QUERY_LIMIT + 1) not in record.getMessage()


def test_the_running_server_turns_the_service_log_on_and_off(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("PROJECT5_LOG_LEVEL", raising=False)
    app = build_app(found())
    before = service_handlers()

    async def run() -> int:
        async with app.router.lifespan_context(app):
            during = [handler for handler in service_handlers() if handler not in before]
            await _post(app, "/answer", {"query": QUERY})
            return len(during)

    attached = asyncio.run(run())
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    assert attached == 1
    assert service_handlers() == before
    assert [line["message"] for line in lines] == [
        "service started",
        "service settings",
        "answer completed",
    ]
    assert lines[0]["extra"] == {
        "event": "service.started",
        "version": "0.1.0",
        "log_level": "INFO",
    }
    assert lines[1]["extra"]["event"] == "service.settings"
    assert lines[2]["extra"]["event"] == "answer.completed"
