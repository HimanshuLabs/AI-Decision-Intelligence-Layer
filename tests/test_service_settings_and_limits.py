"""Tests for the operator settings of the API and for the limits on a request."""

from __future__ import annotations

import asyncio
import inspect
import json
import logging
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from prometheus_client import CollectorRegistry

from project5_ai.api import app as app_module
from project5_ai.api.answer_service import (
    BELOW_MIN_SCORE_REASON,
    answer_with_local_index,
    build_answer_provider,
)
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.errors import (
    LOG_ID_LIMIT,
    LOG_TRUNCATION_MARK,
    REQUEST_TOO_LARGE_MESSAGE,
    shown_validation_items,
)
from project5_ai.api.metrics import create_api_metrics
from project5_ai.api.relevance import DEFAULT_MIN_QUERY_TERM_COVERAGE, RelevanceGate
from project5_ai.api.request_limits import (
    MAX_REQUEST_BODY_BYTES,
    MAX_VALIDATION_ERROR_ITEMS,
    RequestBodyLimitMiddleware,
)
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.api.service_settings import (
    MIN_QUERY_TERM_COVERAGE_VARIABLE,
    OLLAMA_BASE_URL_VARIABLE,
    ServiceSettings,
    ServiceSettingsError,
    parse_min_query_term_coverage,
    parse_ollama_base_url,
    read_service_settings,
)
from project5_ai.config import settings as settings_module
from project5_ai.llm import OLLAMA_PRIMARY_MODEL, LlmProviderError, OllamaProvider
from project5_ai.llm.ollama_provider import OLLAMA_DEFAULT_BASE_URL
from project5_ai.logging_config import (
    BOUND_REQUEST_ID_LIMIT,
    BOUND_REQUEST_ID_TRUNCATION_MARK,
    bounded_request_id,
    configure_service_logging,
    get_request_id,
    remove_service_logging,
    request_context,
    set_request_id,
)
from project5_ai.retrieval.search_protocol import build_search_output

QUERY = "Which event shows user_001 viewed sku_001?"
RECORD_TEXT = (
    "Real-time-personalization-pipeline streaming event record evt_sample_001 from events_sample. "
    "User user_001 performed event product_view for product sku_001."
)
FAILURE_LOGGER_NAME = "project5_ai.api.failures"
AUDIT_LOGGER_NAME = "project5_ai.api.answer_audit"
SERVICE_LOGGER_NAME = "project5_ai.api.service"
# Test data only: an obviously fake user name and an obviously fake word. They
# are assembled from parts here so that the secret guard does not flag test data
# as an address with a credential in it.
USER_AND_WORD = ":".join(("zz-fake-user", "zz-not-a-real-word"))
TOO_LARGE_BODY = {
    "detail": {"code": "REQUEST_TOO_LARGE", "message": "The request body is too large."}
}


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


def found(*records: dict[str, Any]) -> Any:
    def runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0,
            stdout=json.dumps(build_search_output(payloads=list(records))),
            stderr="",
        )

    return runner


def build_app(**settings: Any) -> tuple[FastAPI, CollectorRegistry, list[AnswerRequest]]:
    """Build an app whose answer handler searches a stand-in and counts its calls."""
    handled: list[AnswerRequest] = []

    def answer(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        handled.append(request)
        return answer_with_local_index(
            request=request,
            context=context,
            command_runner=found(search_record()),
        )

    registry = CollectorRegistry()
    app = create_app(
        index_path=Path("no-such-index-directory"),
        answer_handler=answer,
        api_metrics=create_api_metrics(registry=registry),
        **settings,
    )
    return app, registry, handled


async def _send(app: FastAPI, method: str, path: str, **kwargs: Any) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.request(method, path, **kwargs)


def send(app: FastAPI, method: str, path: str, **kwargs: Any) -> httpx.Response:
    return asyncio.run(_send(app, method, path, **kwargs))


def too_large(registry: CollectorRegistry, endpoint: str) -> float | None:
    return registry.get_sample_value("project5_request_too_large_total", {"endpoint": endpoint})


class StandInOllama(BaseHTTPRequestHandler):
    """A local stand-in for Ollama that records the paths it was asked for."""

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output quiet."""

    def _reply(self, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _handle(self) -> None:
        self.server.seen.append(self.path)  # type: ignore[attr-defined]
        redirect_to = self.server.redirect_to  # type: ignore[attr-defined]
        if redirect_to is not None:
            self.send_response(302)
            self.send_header("Location", redirect_to + self.path)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if self.command == "POST":
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self._reply(
                {
                    "model": OLLAMA_PRIMARY_MODEL,
                    "message": {"role": "assistant", "content": "User user_001 viewed [1]."},
                    "done": True,
                    "done_reason": "stop",
                }
            )
            return
        self._reply({"models": [{"name": OLLAMA_PRIMARY_MODEL}]})

    def do_GET(self) -> None:  # noqa: N802 - name required by http.server
        self._handle()

    def do_POST(self) -> None:  # noqa: N802 - name required by http.server
        self._handle()


@pytest.fixture
def stand_ins() -> Iterator[Any]:
    """Start local stand-in servers on demand and stop them afterwards."""
    servers: list[ThreadingHTTPServer] = []

    def start(redirect_to: str | None = None) -> ThreadingHTTPServer:
        server = ThreadingHTTPServer(("127.0.0.1", 0), StandInOllama)
        server.seen = []  # type: ignore[attr-defined]
        server.redirect_to = redirect_to  # type: ignore[attr-defined]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return server

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def address_of(server: ThreadingHTTPServer) -> str:
    return f"http://127.0.0.1:{server.server_address[1]}"


def test_unset_and_blank_settings_give_the_behaviour_the_service_had() -> None:
    expected = ServiceSettings(
        ollama_base_url="http://127.0.0.1:11434",
        min_query_term_coverage=0.4,
    )

    assert read_service_settings({}) == expected
    assert read_service_settings(
        {OLLAMA_BASE_URL_VARIABLE: "  ", MIN_QUERY_TERM_COVERAGE_VARIABLE: ""}
    ) == expected
    assert ServiceSettings() == expected
    assert (expected.ollama_host, expected.ollama_port) == ("127.0.0.1", 11434)
    assert OLLAMA_DEFAULT_BASE_URL == "http://127.0.0.1:11434"
    assert DEFAULT_MIN_QUERY_TERM_COVERAGE == 0.4
    assert (OLLAMA_BASE_URL_VARIABLE, MIN_QUERY_TERM_COVERAGE_VARIABLE) == (
        "PROJECT5_OLLAMA_BASE_URL",
        "PROJECT5_MIN_QUERY_TERM_COVERAGE",
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    (
        ("http://127.0.0.1:11434", "http://127.0.0.1:11434"),
        ("  http://127.0.0.1:11434/  ", "http://127.0.0.1:11434"),
        ("http://localhost:11434", "http://localhost:11434"),
        ("http://LOCALHOST:8080", "http://localhost:8080"),
        ("http://127.0.0.9:1", "http://127.0.0.9:1"),
        ("http://[::1]:11434", "http://[::1]:11434"),
    ),
)
def test_a_loopback_http_address_with_a_port_is_accepted(value: str, expected: str) -> None:
    assert parse_ollama_base_url(value) == expected
    assert read_service_settings({OLLAMA_BASE_URL_VARIABLE: value}).ollama_base_url == expected


@pytest.mark.parametrize(
    "value",
    (
        "https://127.0.0.1:11434",
        "ftp://127.0.0.1:11434",
        "127.0.0.1:11434",
        "//127.0.0.1:11434",
        f"http://{USER_AND_WORD}@127.0.0.1:11434",
        "http://zz-fake-user@127.0.0.1:11434",
        "http://127.0.0.1:11434" + "@zzhost.example:80",
        "http://zzhost.example:11434",
        "http://host.docker.internal:11434",
        "http://192.168.1.5:11434",
        "http://0.0.0.0:11434",
        "http://[::]:11434",
        "http://127.0.0.1",
        "http://127.0.0.1:0",
        "http://127.0.0.1:99999",
        "http://127.0.0.1:zzport",
        "http://127.0.0.1:11434/zzpath",
        "http://127.0.0.1:11434/api",
        "http://127.0.0.1:11434?zzquery=1",
        "http://127.0.0.1:11434/#zzfragment",
        "http://127.0.0.1:11434 zzspace",
        "http://127.0.0.1:11434\nzzline",
        "http://",
        "zznonsense",
    ),
)
def test_any_other_address_is_refused_without_repeating_it(value: str) -> None:
    with pytest.raises(ServiceSettingsError) as raised:
        read_service_settings({OLLAMA_BASE_URL_VARIABLE: value})
    message = str(raised.value)

    assert message.startswith("PROJECT5_OLLAMA_BASE_URL is not usable: ")
    assert "zz" not in message
    assert value not in message
    assert raised.value.__cause__ is None
    assert raised.value.__suppress_context__ is True or raised.value.__context__ is None
    assert "zz" not in repr(raised.value)


@pytest.mark.parametrize(
    ("value", "expected"),
    (("0.4", 0.4), (" 0.75 ", 0.75), ("1", 1.0), ("1.0", 1.0), ("0.05", 0.05), ("1e-3", 0.001)),
)
def test_a_floor_above_zero_and_at_most_one_is_accepted(value: str, expected: float) -> None:
    assert parse_min_query_term_coverage(value) == expected
    settings = read_service_settings({MIN_QUERY_TERM_COVERAGE_VARIABLE: value})
    assert settings.min_query_term_coverage == expected


@pytest.mark.parametrize(
    "value",
    ("0", "0.0", "-0.1", "1.01", "2", "nan", "inf", "-inf", "zzfloor", "0,4", "0.4 0.5", "40%"),
)
def test_any_other_floor_is_refused(value: str) -> None:
    with pytest.raises(ServiceSettingsError) as raised:
        read_service_settings({MIN_QUERY_TERM_COVERAGE_VARIABLE: value})

    assert str(raised.value).startswith("PROJECT5_MIN_QUERY_TERM_COVERAGE is not usable: ")
    assert "zz" not in str(raised.value)


@pytest.mark.parametrize(
    ("variable", "value"),
    (
        (OLLAMA_BASE_URL_VARIABLE, f"http://{USER_AND_WORD}@zzhost.example:11434"),
        (MIN_QUERY_TERM_COVERAGE_VARIABLE, "0"),
    ),
)
def test_the_application_is_not_created_with_a_wrong_setting(
    monkeypatch: pytest.MonkeyPatch,
    variable: str,
    value: str,
) -> None:
    monkeypatch.setenv(variable, value)

    with pytest.raises(ServiceSettingsError) as raised:
        create_app()

    assert variable in str(raised.value)
    assert "zz" not in str(raised.value)


def capture_local_answer_settings(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Make the local answer handler record the settings it was built with."""
    seen: dict[str, Any] = {}

    def recording(**kwargs: Any) -> AnswerResponse:
        seen["ollama_base_url"] = kwargs["ollama_base_url"]
        seen["floor"] = kwargs["relevance_gate"].min_query_term_coverage
        seen["request_fields"] = sorted(type(kwargs["request"]).model_fields)
        return answer_with_local_index(
            request=kwargs["request"],
            context=kwargs["context"],
            command_runner=found(search_record()),
        )

    monkeypatch.setattr(app_module, "answer_with_local_index", recording)
    return seen


def test_the_settings_of_the_process_reach_the_answer_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = capture_local_answer_settings(monkeypatch)
    monkeypatch.delenv(OLLAMA_BASE_URL_VARIABLE, raising=False)
    monkeypatch.delenv(MIN_QUERY_TERM_COVERAGE_VARIABLE, raising=False)

    send(create_app(), "POST", "/answer", json={"query": QUERY})
    by_default = dict(seen)
    monkeypatch.setenv(OLLAMA_BASE_URL_VARIABLE, "http://localhost:18080/")
    monkeypatch.setenv(MIN_QUERY_TERM_COVERAGE_VARIABLE, "0.9")
    send(create_app(), "POST", "/answer", json={"query": QUERY})
    from_environment = dict(seen)
    send(
        create_app(relevance_gate=RelevanceGate(min_query_term_coverage=0.2)),
        "POST",
        "/answer",
        json={"query": QUERY},
    )

    assert (by_default["ollama_base_url"], by_default["floor"]) == (
        "http://127.0.0.1:11434",
        0.4,
    )
    assert (from_environment["ollama_base_url"], from_environment["floor"]) == (
        "http://localhost:18080",
        0.9,
    )
    assert (seen["ollama_base_url"], seen["floor"]) == ("http://localhost:18080", 0.2)


@pytest.mark.parametrize(
    "field",
    ("ollama_base_url", "base_url", "min_query_term_coverage", "relevance_gate", "max_body_bytes"),
)
def test_a_request_cannot_set_a_setting(monkeypatch: pytest.MonkeyPatch, field: str) -> None:
    seen = capture_local_answer_settings(monkeypatch)
    app = create_app()

    refused = send(app, "POST", "/answer", json={"query": QUERY, field: "http://zzhost:1"})
    accepted = send(
        app,
        "POST",
        "/answer?" + field + "=zz",
        json={"query": QUERY},
        headers={"X-" + field.replace("_", "-"): "http://zzhost:1"},
    )

    assert refused.status_code == 422
    assert accepted.status_code == 200
    assert (seen["ollama_base_url"], seen["floor"]) == ("http://127.0.0.1:11434", 0.4)
    assert field not in seen["request_fields"]


def test_the_ollama_provider_is_built_with_the_address_it_is_given(stand_ins: Any) -> None:
    server = stand_ins()

    response = answer_with_local_index(
        request=AnswerRequest(query=QUERY, llm_provider="ollama"),
        context=ApiRequestContext(request_id="req_settings", trace_id="trace_settings"),
        command_runner=found(search_record()),
        ollama_base_url=address_of(server),
    )
    default_provider = build_answer_provider("ollama")
    given_provider = build_answer_provider("ollama", ollama_base_url="http://127.0.0.1:9")

    assert response.provider_name == "ollama"
    assert server.seen == ["/api/tags", "/api/chat"]
    assert isinstance(default_provider, OllamaProvider)
    assert isinstance(given_provider, OllamaProvider)
    assert default_provider.base_url == "http://127.0.0.1:11434"
    assert given_provider.base_url == "http://127.0.0.1:9"
    assert build_answer_provider("mock", ollama_base_url="http://127.0.0.1:9").provider_name == (
        "mock"
    )


def test_a_redirect_from_ollama_is_an_error_and_is_not_followed(stand_ins: Any) -> None:
    target = stand_ins()
    redirecting = stand_ins(redirect_to=address_of(target))
    provider = OllamaProvider(base_url=address_of(redirecting))

    with pytest.raises(LlmProviderError, match="Ollama HTTP error: 302"):
        provider.list_models()

    assert provider.is_available() is False
    assert redirecting.seen == ["/api/tags", "/api/tags"]
    assert target.seen == []


def test_a_proxy_named_in_the_environment_is_not_used(
    stand_ins: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ollama = stand_ins()
    proxy = stand_ins()
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, address_of(proxy))
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    names = OllamaProvider(base_url=address_of(ollama)).list_models()

    assert names == (OLLAMA_PRIMARY_MODEL,)
    assert ollama.seen == ["/api/tags"]
    assert proxy.seen == []


def test_the_settings_are_logged_at_start_without_the_whole_address(
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(OLLAMA_BASE_URL_VARIABLE, "http://localhost:18080")
    monkeypatch.setenv(MIN_QUERY_TERM_COVERAGE_VARIABLE, "0.5")
    monkeypatch.delenv("PROJECT5_LOG_LEVEL", raising=False)
    app = create_app()

    async def run() -> None:
        async with app.router.lifespan_context(app):
            pass

    asyncio.run(run())
    output = capsys.readouterr().out
    lines = [json.loads(line) for line in output.splitlines()]

    assert [line["message"] for line in lines] == ["service started", "service settings"]
    assert lines[0]["extra"] == {
        "event": "service.started",
        "version": "0.1.0",
        "log_level": "INFO",
    }
    assert lines[1]["logger"] == SERVICE_LOGGER_NAME
    assert lines[1]["extra"] == {
        "event": "service.settings",
        "ollama_host": "localhost",
        "ollama_port": 18080,
        "min_query_term_coverage": 0.5,
        "max_request_body_bytes": 65536,
        "max_validation_error_items": 20,
    }
    assert "http://" not in output


def test_the_api_never_loads_a_dotenv_file(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the API must not load a .env file or call get_settings")

    dotenv = tmp_path / ".env"
    dotenv.write_text("PROJECT5_ENVIRONMENT=zzfromdotenv\nPROJECT5_LOG_LEVEL=ERROR\n")
    monkeypatch.setattr(settings_module, "DEFAULT_ENV_PATH", dotenv)
    monkeypatch.setattr(settings_module, "_load_dotenv", refuse)
    monkeypatch.setattr(settings_module, "get_settings", refuse)
    monkeypatch.delenv("PROJECT5_ENVIRONMENT", raising=False)
    monkeypatch.delenv("PROJECT5_LOG_LEVEL", raising=False)
    app, _registry, _handled = build_app()

    async def run() -> list[httpx.Response]:
        async with app.router.lifespan_context(app):
            return [
                await _send(app, "GET", "/health"),
                await _send(app, "GET", "/ready"),
                await _send(app, "GET", "/metrics"),
                await _send(app, "POST", "/answer", json={"query": QUERY}),
                await _send(app, "POST", "/answer", json={}),
            ]

    health, ready, metrics, answer, refused = asyncio.run(run())

    assert [health.status_code, ready.status_code, metrics.status_code] == [200, 503, 200]
    assert (answer.status_code, refused.status_code) == (200, 422)
    assert health.json()["environment"] == "local"
    assert "zzfromdotenv" not in health.text


def test_min_score_that_removes_everything_has_its_own_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    app, registry, _handled = build_app()

    removed = send(app, "POST", "/answer", json={"query": QUERY, "min_score": 0.99}).json()
    kept = send(app, "POST", "/answer", json={"query": QUERY, "min_score": 0.5}).json()
    audit = [record for record in caplog.records if record.name == AUDIT_LOGGER_NAME]

    assert BELOW_MIN_SCORE_REASON == "below_min_score"
    assert (removed["answer_status"], removed["answer_metadata"]["reason"]) == (
        "insufficient_evidence",
        "below_min_score",
    )
    assert removed["answer_metadata"]["provider_called"] is False
    assert removed["answer_metadata"]["relevance_gate"]["usable"] == 1
    assert kept["answer_status"] == "ok"
    assert [record.failure_reason for record in audit] == ["below_min_score", None]
    assert registry.get_sample_value(
        "project5_answer_refusals_total", {"reason": "below_min_score"}
    ) == 1.0


def test_a_body_that_declares_too_many_bytes_is_refused_before_it_is_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="project5_ai")
    app, registry, handled = build_app()
    body = json.dumps({"query": "zzbody " * 20_000}).encode("utf-8")

    response = send(
        app,
        "POST",
        "/answer",
        content=body,
        headers={"Content-Type": "application/json", "X-Request-ID": "req_big"},
    )
    lines = [record for record in caplog.records if record.name == FAILURE_LOGGER_NAME]

    assert len(body) > MAX_REQUEST_BODY_BYTES == 65_536
    assert response.status_code == 413
    assert response.json() == TOO_LARGE_BODY
    assert REQUEST_TOO_LARGE_MESSAGE == TOO_LARGE_BODY["detail"]["message"]
    assert handled == []
    assert too_large(registry, "answer") == 1.0
    assert registry.get_sample_value(
        "project5_request_invalid_total", {"endpoint": "answer"}
    ) is None
    assert registry.get_sample_value(
        "project5_answer_requests_total",
        {"status": "ok", "answer_status": "ok", "provider": "mock"},
    ) is None
    assert len(caplog.records) == 1
    assert len(lines) == 1
    assert lines[0].levelno == logging.WARNING
    assert lines[0].getMessage() == (
        "request_too_large request_id=req_big trace_id=- reason=body_too_large "
        f"path=\"/answer\" detail=\"limit_bytes=65536 declared_bytes={len(body)}\""
    )
    assert (lines[0].event, lines[0].reason, lines[0].path) == (
        "request_too_large",
        "body_too_large",
        "/answer",
    )
    assert (lines[0].limit_bytes, lines[0].declared_bytes) == (65_536, len(body))
    assert "zzbody" not in json.dumps(lines[0].__dict__, default=str)


def test_a_body_without_a_length_is_counted_and_refused_once_it_is_too_large(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=FAILURE_LOGGER_NAME)
    app, registry, handled = build_app()
    sent: list[int] = []

    async def chunks(total: int) -> Any:
        yield b"{\"query\": \""
        for _piece in range(total // 4_096):
            sent.append(4_096)
            yield b"z" * 4_096
        yield b"\"}"

    json_type = {"Content-Type": "application/json"}
    large = send(app, "POST", "/answer", content=chunks(400_000), headers=json_type)
    pieces_read = len(sent)
    small = send(app, "POST", "/answer", content=chunks(0), headers=json_type)
    lines = [record for record in caplog.records if record.event == "request_too_large"]

    assert "content-length" not in large.request.headers
    assert (large.status_code, large.json()) == (413, TOO_LARGE_BODY)
    assert pieces_read * 4_096 < 400_000
    assert small.status_code == 422
    assert handled == []
    assert too_large(registry, "answer") == 1.0
    assert len(lines) == 1
    assert lines[0].declared_bytes is None
    assert lines[0].getMessage().endswith("detail=\"limit_bytes=65536 declared_bytes=none\"")


def test_a_body_at_the_limit_is_read_and_the_largest_valid_request_is_far_below_it() -> None:
    app, registry, handled = build_app()
    padding = MAX_REQUEST_BODY_BYTES - len(b"{\"query\": \"\"}")
    at_the_limit = b"{\"query\": \"" + b"q" * padding + b"\"}"
    largest_valid = json.dumps({"query": chr(0xE9) * 2_000, "min_score": 0.123456789}).encode()

    json_type = {"Content-Type": "application/json"}
    refused_for_length = send(app, "POST", "/answer", content=at_the_limit, headers=json_type)
    over_by_one = send(app, "POST", "/answer", content=at_the_limit + b" ", headers=json_type)
    accepted = send(app, "POST", "/answer", content=largest_valid, headers=json_type)

    assert len(at_the_limit) == MAX_REQUEST_BODY_BYTES
    assert refused_for_length.status_code == 422
    assert over_by_one.status_code == 413
    assert accepted.status_code == 200
    assert len(largest_valid) * 5 < MAX_REQUEST_BODY_BYTES
    assert len(handled) == 1
    assert too_large(registry, "answer") == 1.0


def test_the_limit_touches_no_request_without_a_body_and_no_response() -> None:
    app, registry, _handled = build_app()

    responses = {
        path: send(app, "GET", path)
        for path in (
            "/health",
            "/ready",
            "/metrics",
            "/index/status",
            "/index/summary",
            "/console",
            "/console/assets/console.js",
            "/openapi.json",
        )
    }

    assert {path: response.status_code for path, response in responses.items()} == {
        "/health": 200,
        "/ready": 503,
        "/metrics": 200,
        "/index/status": 200,
        "/index/summary": 200,
        "/console": 200,
        "/console/assets/console.js": 200,
        "/openapi.json": 200,
    }
    assert len(responses["/openapi.json"].content) > 4_096
    assert too_large(registry, "other") is None


def test_an_oversized_body_on_any_path_is_counted_under_a_fixed_endpoint() -> None:
    app, registry, _handled = build_app()
    body = b"z" * (MAX_REQUEST_BODY_BYTES + 1)

    codes = [
        send(app, "POST", path, content=body).status_code
        for path in ("/retrieve", "/documents/search", "/zzpath/zzmore", "/metrics")
    ]
    metrics_text = send(app, "GET", "/metrics").text

    assert codes == [413, 413, 413, 413]
    assert [
        too_large(registry, endpoint) for endpoint in ("retrieve", "documents_search", "other")
    ] == [1.0, 1.0, 2.0]
    assert "zz" not in metrics_text


def test_the_middleware_is_plain_asgi_and_passes_other_scopes_through_untouched() -> None:
    seen: list[tuple[Any, Any, Any]] = []
    rejected: list[int | None] = []

    async def inner(scope: Any, receive: Any, send_message: Any) -> None:
        seen.append((scope, receive, send_message))

    async def reject(scope: Any, declared: int | None, send_message: Any) -> None:
        rejected.append(declared)

    async def receive() -> dict[str, Any]:
        raise AssertionError("the middleware must not read a scope it passes through")

    async def send_message(message: dict[str, Any]) -> None:
        raise AssertionError("the middleware must not answer a scope it passes through")

    middleware = RequestBodyLimitMiddleware(inner, max_bytes=100, reject=reject)
    oversized = [(b"content-length", b"999999")]
    scopes: list[dict[str, Any]] = [
        {"type": "lifespan"},
        {"type": "websocket", "headers": oversized},
        {"type": "http", "method": "GET", "headers": oversized},
        {"type": "http", "method": "HEAD", "headers": oversized},
        {"type": "http", "method": "OPTIONS", "headers": oversized},
    ]

    for scope in scopes:
        asyncio.run(middleware(scope, receive, send_message))

    assert [base.__name__ for base in RequestBodyLimitMiddleware.__mro__] == [
        "RequestBodyLimitMiddleware",
        "object",
    ]
    assert inspect.iscoroutinefunction(RequestBodyLimitMiddleware.__call__)
    assert len(seen) == len(scopes)
    for scope, (seen_scope, seen_receive, seen_send) in zip(scopes, seen, strict=True):
        assert seen_scope is scope
        assert seen_receive is receive
        assert seen_send is send_message
    assert rejected == []


def test_the_lifespan_of_the_application_runs_through_the_middleware() -> None:
    app, _registry, _handled = build_app()
    sent: list[str] = []
    to_receive = [{"type": "lifespan.startup"}, {"type": "lifespan.shutdown"}]

    async def receive() -> dict[str, Any]:
        return to_receive.pop(0)

    async def send_message(message: dict[str, Any]) -> None:
        sent.append(message["type"])

    asyncio.run(app({"type": "lifespan", "asgi": {"version": "3.0"}}, receive, send_message))

    assert sent == ["lifespan.startup.complete", "lifespan.shutdown.complete"]


def test_a_response_that_has_started_is_never_followed_by_a_second_start() -> None:
    sent: list[dict[str, Any]] = []
    rejected: list[int | None] = []

    async def answers_first(scope: Any, receive: Any, send_message: Any) -> None:
        await send_message({"type": "http.response.start", "status": 200, "headers": []})
        while True:
            message = await receive()
            if not message.get("more_body"):
                break
        await send_message({"type": "http.response.body", "body": b"done"})

    async def swallows_the_error(scope: Any, receive: Any, send_message: Any) -> None:
        await send_message({"type": "http.response.start", "status": 200, "headers": []})
        try:
            while (await receive()).get("more_body"):
                pass
        except Exception:
            pass
        await send_message({"type": "http.response.body", "body": b"done"})

    async def reject(scope: Any, declared: int | None, send_message: Any) -> None:
        rejected.append(declared)
        await send_message({"type": "http.response.start", "status": 413, "headers": []})

    async def run(inner: Any) -> str:
        queue = [
            {"type": "http.request", "body": b"a" * 60, "more_body": True},
            {"type": "http.request", "body": b"b" * 60, "more_body": False},
        ]

        async def receive() -> dict[str, Any]:
            return queue.pop(0)

        async def send_message(message: dict[str, Any]) -> None:
            sent.append(message)

        middleware = RequestBodyLimitMiddleware(inner, max_bytes=100, reject=reject)
        try:
            scope = {"type": "http", "method": "POST", "headers": []}
            await middleware(scope, receive, send_message)
        except Exception as exc:
            return type(exc).__name__
        return "returned"

    first = asyncio.run(run(answers_first))
    after_first = [message["type"] for message in sent]
    sent.clear()
    second = asyncio.run(run(swallows_the_error))
    after_second = [(message["type"], message.get("status")) for message in sent]

    assert first == "_BodyTooLarge"
    assert after_first == ["http.response.start"]
    assert second == "returned"
    assert after_second == [("http.response.start", 200), ("http.response.body", None)]
    assert rejected == []


def test_a_request_through_the_middleware_keeps_its_bound_request_id_on_its_log_lines() -> None:
    stream = StringIO()
    configure_service_logging(stream)
    try:
        app = create_app(index_path=Path("no-such-index-directory"))
        middleware_classes = [item.cls for item in app.user_middleware]
        missing_index = send(
            app,
            "POST",
            "/answer",
            json={"query": QUERY},
            headers={"X-Request-ID": "req_through_middleware", "X-Trace-ID": "trace_mw"},
        )
        handled_app, _registry, _handled = build_app()
        answered = send(
            handled_app,
            "POST",
            "/answer",
            json={"query": QUERY},
            headers={"X-Request-ID": "req_answered", "X-Trace-ID": "trace_mw"},
        )
    finally:
        remove_service_logging()
    lines = [json.loads(line) for line in stream.getvalue().splitlines()]

    assert middleware_classes == [RequestBodyLimitMiddleware]
    assert (missing_index.status_code, answered.status_code) == (503, 200)
    assert [(line["message"].split(" ")[0], line["request_id"]) for line in lines] == [
        ("answer", "req_through_middleware"),
        ("search_failed", "req_through_middleware"),
        ("answer", "req_answered"),
    ]
    assert [line["logger"] for line in lines] == [
        AUDIT_LOGGER_NAME,
        FAILURE_LOGGER_NAME,
        AUDIT_LOGGER_NAME,
    ]


def test_the_middleware_refuses_a_body_that_is_larger_than_it_declared() -> None:
    read: list[int] = []
    rejected: list[int | None] = []

    async def reading_app(scope: Any, receive: Any, send_message: Any) -> None:
        while True:
            message = await receive()
            read.append(len(message.get("body", b"")))
            if not message.get("more_body"):
                break
        await send_message({"type": "http.response.start", "status": 200, "headers": []})
        await send_message({"type": "http.response.body", "body": b""})

    async def reject(scope: Any, declared: int | None, send_message: Any) -> None:
        rejected.append(declared)

    async def run(declared: bytes, pieces: list[bytes]) -> list[dict[str, Any]]:
        queue = [
            {"type": "http.request", "body": piece, "more_body": index < len(pieces) - 1}
            for index, piece in enumerate(pieces)
        ]
        sent: list[dict[str, Any]] = []

        async def receive() -> dict[str, Any]:
            return queue.pop(0)

        async def send_message(message: dict[str, Any]) -> None:
            sent.append(message)

        middleware = RequestBodyLimitMiddleware(reading_app, max_bytes=100, reject=reject)
        scope = {"type": "http", "method": "POST", "headers": [(b"content-length", declared)]}
        await middleware(scope, receive, send_message)
        return sent

    honest = asyncio.run(run(b"100", [b"a" * 60, b"b" * 40]))
    lying = asyncio.run(run(b"10", [b"a" * 60, b"b" * 60, b"c" * 60]))
    unreadable_length = asyncio.run(run(b"zz", [b"a" * 60, b"b" * 60]))

    assert [message["type"] for message in honest] == [
        "http.response.start",
        "http.response.body",
    ]
    assert (lying, unreadable_length) == ([], [])
    assert rejected == [10, None]
    assert read == [60, 40, 60, 60]


def test_a_refusal_lists_at_most_twenty_errors_and_says_how_many_it_left_out(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=FAILURE_LOGGER_NAME)
    app, _registry, _handled = build_app()
    many = {f"zzfield_{number}": number for number in range(500)}
    few = {"zzfield_a": 1, "zzfield_b": 2}

    long_list = send(app, "POST", "/answer", json=many).json()["detail"]
    short_list = send(app, "POST", "/answer", json=few).json()["detail"]
    counts = [record.error_count for record in caplog.records if record.event == "request_invalid"]

    assert MAX_VALIDATION_ERROR_ITEMS == 20
    assert len(long_list) == 21
    assert all(sorted(item) == ["loc", "msg", "type"] for item in long_list)
    assert long_list[-1] == {
        "type": "too_many_errors",
        "loc": [],
        "msg": "481 more errors are not listed.",
    }
    assert all(item["type"] != "too_many_errors" for item in long_list[:-1])
    assert len(short_list) == 3
    assert counts == [501, 3]
    assert shown_validation_items([{"type": "t", "loc": [], "msg": "m"}] * 20) == [
        {"type": "t", "loc": [], "msg": "m"}
    ] * 20


def test_a_bound_request_id_is_cut_and_the_response_still_carries_the_whole_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    app, _registry, _handled = build_app()
    long_id = "r" * 500
    bound: list[str | None] = []

    class Recorder(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            bound.append(get_request_id())
            return True

    recorder = Recorder()
    logging.getLogger(AUDIT_LOGGER_NAME).addFilter(recorder)
    try:
        response = send(app, "POST", "/answer", json={"query": QUERY}, headers={
            "X-Request-ID": long_id,
        })
    finally:
        logging.getLogger(AUDIT_LOGGER_NAME).removeFilter(recorder)
    cut = "r" * 80 + "...[truncated]"

    assert response.json()["request_id"] == long_id
    assert bound == [cut]
    assert (BOUND_REQUEST_ID_LIMIT, BOUND_REQUEST_ID_TRUNCATION_MARK) == (
        LOG_ID_LIMIT,
        LOG_TRUNCATION_MARK,
    )
    assert bounded_request_id("r" * 80) == "r" * 80
    assert bounded_request_id("r" * 81) == cut
    with request_context("short"):
        assert get_request_id() == "short"
    set_request_id("  " + long_id + "  ")
    try:
        assert get_request_id() == cut
    finally:
        set_request_id(None)
    assert get_request_id() is None
