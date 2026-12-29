"""Tests for the optional Ollama LLM provider."""

from __future__ import annotations

import http.client
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlparse

import pytest

from project5_ai.llm import (
    OLLAMA_DEFAULT_BASE_URL,
    OLLAMA_DEFAULT_NUM_CTX,
    OLLAMA_DEFAULT_SEED,
    OLLAMA_DEFAULT_TIMEOUT_SECONDS,
    OLLAMA_EVALUATION_MODEL,
    OLLAMA_FALLBACK_MODEL,
    OLLAMA_MODEL_VERSION,
    OLLAMA_PRIMARY_MODEL,
    OLLAMA_PROVIDER_NAME,
    LlmFinishReason,
    LlmGenerationRequest,
    LlmMessage,
    LlmProviderError,
    LlmProviderUnavailableError,
    LlmRole,
    LlmValidationError,
    OllamaProvider,
)
from project5_ai.llm import ollama_provider as ollama_provider_module


class OllamaMockHandler(BaseHTTPRequestHandler):
    """Tiny local HTTP mock for Ollama API tests."""

    model_names: tuple[str, ...] = (OLLAMA_PRIMARY_MODEL,)
    chat_response: dict[str, Any] = {
        "model": OLLAMA_PRIMARY_MODEL,
        "message": {
            "role": "assistant",
            "content": "According to [1], evt_sample_001 viewed sku_001.",
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 19,
        "eval_count": 8,
        "total_duration": 100,
        "load_duration": 10,
        "prompt_eval_duration": 20,
        "eval_duration": 70,
    }
    invalid_json: bool = False
    last_chat_payload: dict[str, Any] | None = None

    def log_message(self, format: str, *args: object) -> None:
        """Silence request logs during tests."""

    def _send_json(self, payload: dict[str, Any], status_code: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        """Handle mocked tags endpoint."""
        path = urlparse(self.path).path

        if path != "/api/tags":
            self._send_json({"error": "not found"}, status_code=404)
            return

        if self.invalid_json:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{bad-json")
            return

        self._send_json(
            {
                "models": [
                    {"name": model_name}
                    for model_name in self.model_names
                ]
            }
        )

    def do_POST(self) -> None:
        """Handle mocked chat endpoint."""
        path = urlparse(self.path).path

        if path != "/api/chat":
            self._send_json({"error": "not found"}, status_code=404)
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(content_length)

        try:
            self.__class__.last_chat_payload = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError:
            self.__class__.last_chat_payload = None

        if self.invalid_json:
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{bad-json")
            return

        self._send_json(self.chat_response)


@pytest.fixture()
def ollama_mock_server() -> str:
    """Run a local HTTP server that mimics the needed Ollama endpoints."""
    OllamaMockHandler.model_names = (OLLAMA_PRIMARY_MODEL,)
    OllamaMockHandler.chat_response = {
        "model": OLLAMA_PRIMARY_MODEL,
        "message": {
            "role": "assistant",
            "content": "According to [1], evt_sample_001 viewed sku_001.",
        },
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 19,
        "eval_count": 8,
        "total_duration": 100,
        "load_duration": 10,
        "prompt_eval_duration": 20,
        "eval_duration": 70,
    }
    OllamaMockHandler.invalid_json = False
    OllamaMockHandler.last_chat_payload = None

    server = ThreadingHTTPServer(("127.0.0.1", 0), OllamaMockHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    host, port = server.server_address

    try:
        yield f"http://{host}:{port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def build_request(**overrides: Any) -> LlmGenerationRequest:
    values = {
        "request_id": "req_ollama_001",
        "prompt_version": "grounded_answer_v001",
        "messages": (
            LlmMessage(
                role=LlmRole.SYSTEM,
                content="Use retrieved evidence only.",
            ),
            LlmMessage(
                role=LlmRole.USER,
                content=(
                    "Question: What happened?\n"
                    "Retrieved evidence: [1] evt_sample_001 viewed sku_001."
                ),
            ),
        ),
        "temperature": 0.0,
        "max_output_tokens": 512,
    }
    values.update(overrides)
    return LlmGenerationRequest(**values)


def test_ollama_provider_constants_match_project_model_decision() -> None:
    assert OLLAMA_PROVIDER_NAME == "ollama"
    assert OLLAMA_DEFAULT_BASE_URL == "http://127.0.0.1:11434"
    assert OLLAMA_PRIMARY_MODEL == "llama3.2:3b"
    assert OLLAMA_FALLBACK_MODEL == "llama3.2:1b"
    assert OLLAMA_EVALUATION_MODEL == "qwen3:4b"
    assert OLLAMA_MODEL_VERSION == "local-ollama"
    assert OLLAMA_DEFAULT_TIMEOUT_SECONDS == 120.0


def test_ollama_provider_identity_and_urls_are_stable() -> None:
    provider = OllamaProvider(base_url="http://localhost:11434/")

    assert provider.provider_name == "ollama"
    assert provider.model_name == "llama3.2:3b"
    assert provider.model_version == "local-ollama"
    assert provider.provider_key == "ollama:llama3.2:3b:local-ollama"
    assert provider.base_url == "http://localhost:11434"
    assert provider.chat_url == "http://localhost:11434/api/chat"
    assert provider.tags_url == "http://localhost:11434/api/tags"


@pytest.mark.parametrize(
    "kwargs",
    (
        {"base_url": "   "},
        {"base_url": "localhost:11434"},
        {"model": "   "},
        {"version": "   "},
        {"timeout_seconds": 0},
    ),
)
def test_ollama_provider_rejects_invalid_configuration(kwargs: dict[str, Any]) -> None:
    with pytest.raises(LlmValidationError):
        OllamaProvider(**kwargs)


def test_ollama_provider_lists_available_models(ollama_mock_server: str) -> None:
    OllamaMockHandler.model_names = (
        OLLAMA_PRIMARY_MODEL,
        OLLAMA_FALLBACK_MODEL,
    )
    provider = OllamaProvider(base_url=ollama_mock_server)

    assert provider.list_models() == (
        OLLAMA_FALLBACK_MODEL,
        OLLAMA_PRIMARY_MODEL,
    )


def test_ollama_provider_availability_requires_configured_model(
    ollama_mock_server: str,
) -> None:
    provider = OllamaProvider(base_url=ollama_mock_server, model=OLLAMA_PRIMARY_MODEL)

    assert provider.is_available() is True

    missing_provider = OllamaProvider(
        base_url=ollama_mock_server,
        model=OLLAMA_EVALUATION_MODEL,
    )

    assert missing_provider.is_available() is False


def test_ollama_provider_unavailable_when_api_is_down() -> None:
    provider = OllamaProvider(base_url="http://127.0.0.1:1", timeout_seconds=0.1)

    assert provider.is_available() is False


def test_ollama_provider_generates_grounded_response(
    ollama_mock_server: str,
) -> None:
    provider = OllamaProvider(base_url=ollama_mock_server)
    request = build_request()

    result = provider.generate(request)

    assert result.request_id == "req_ollama_001"
    assert result.provider_name == "ollama"
    assert result.model_name == "llama3.2:3b"
    assert result.model_version == "local-ollama"
    assert result.prompt_version == "grounded_answer_v001"
    assert result.content == "According to [1], evt_sample_001 viewed sku_001."
    assert result.finish_reason is LlmFinishReason.STOP
    assert result.usage.input_tokens == 19
    assert result.usage.output_tokens == 8
    assert result.usage.total_tokens == 27
    assert result.latency_ms is not None
    assert result.latency_ms >= 0
    assert result.metadata["ollama_model"] == "llama3.2:3b"
    assert result.metadata["done"] is True
    assert result.metadata["done_reason"] == "stop"
    assert result.metadata["temperature"] == 0.0
    assert result.metadata["max_output_tokens"] == 512
    assert result.metadata["base_url"] == ollama_mock_server


def test_ollama_provider_sends_chat_payload_with_temperature_and_token_budget(
    ollama_mock_server: str,
) -> None:
    provider = OllamaProvider(base_url=ollama_mock_server)
    request = build_request(temperature=0.0, max_output_tokens=128)

    provider.generate(request)

    payload = OllamaMockHandler.last_chat_payload

    assert payload is not None
    assert payload["model"] == "llama3.2:3b"
    assert payload["stream"] is False
    assert payload["messages"][0]["role"] == "system"
    assert payload["messages"][1]["role"] == "user"
    assert payload["options"] == {
        "temperature": 0.0,
        "num_predict": 128,
        "seed": 20261117,
        "num_ctx": 8192,
    }


def test_ollama_provider_maps_length_finish_reason(
    ollama_mock_server: str,
) -> None:
    OllamaMockHandler.chat_response = {
        "model": OLLAMA_PRIMARY_MODEL,
        "message": {
            "role": "assistant",
            "content": "Short response.",
        },
        "done": True,
        "done_reason": "length",
    }
    provider = OllamaProvider(base_url=ollama_mock_server)

    result = provider.generate(build_request())

    assert result.finish_reason is LlmFinishReason.LENGTH


def test_ollama_provider_estimates_usage_when_ollama_counts_are_missing(
    ollama_mock_server: str,
) -> None:
    OllamaMockHandler.chat_response = {
        "model": OLLAMA_PRIMARY_MODEL,
        "message": {
            "role": "assistant",
            "content": "Short response.",
        },
        "done": True,
        "done_reason": "stop",
    }
    provider = OllamaProvider(base_url=ollama_mock_server)

    result = provider.generate(build_request())

    assert result.usage.input_tokens > 0
    assert result.usage.output_tokens == 2


def test_ollama_provider_raises_for_missing_message_content(
    ollama_mock_server: str,
) -> None:
    OllamaMockHandler.chat_response = {
        "model": OLLAMA_PRIMARY_MODEL,
        "message": {
            "role": "assistant",
            "content": "",
        },
        "done": True,
    }
    provider = OllamaProvider(base_url=ollama_mock_server)

    with pytest.raises(LlmProviderError, match="missing message content"):
        provider.generate(build_request())


def test_ollama_provider_raises_for_invalid_json(ollama_mock_server: str) -> None:
    OllamaMockHandler.invalid_json = True
    provider = OllamaProvider(base_url=ollama_mock_server)

    with pytest.raises(LlmProviderError, match="invalid JSON"):
        provider.generate(build_request())


def test_ollama_provider_raises_unavailable_when_chat_api_is_down() -> None:
    provider = OllamaProvider(base_url="http://127.0.0.1:1", timeout_seconds=0.1)

    with pytest.raises(LlmProviderUnavailableError, match="Ollama API unavailable"):
        provider.generate(build_request())


@pytest.mark.parametrize(
    "error",
    [
        ConnectionResetError(104, "Connection reset by peer"),
        http.client.RemoteDisconnected("Remote end closed connection without response"),
        http.client.IncompleteRead(b"{"),
    ],
)
def test_ollama_provider_raises_unavailable_when_the_connection_is_lost(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    def lose_the_connection(*args: Any, **kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(ollama_provider_module, "_open", lose_the_connection)
    provider = OllamaProvider()

    with pytest.raises(LlmProviderUnavailableError, match="connection lost"):
        provider.generate(build_request())
    with pytest.raises(LlmProviderUnavailableError, match="connection lost"):
        provider.list_models()


def test_ollama_provider_raises_unavailable_when_ollama_closes_without_a_response() -> None:
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]

    def accept_and_close() -> None:
        connection, _ = listener.accept()
        connection.recv(65536)
        connection.close()

    thread = threading.Thread(target=accept_and_close, daemon=True)
    thread.start()
    provider = OllamaProvider(base_url=f"http://127.0.0.1:{port}", timeout_seconds=5)
    try:
        with pytest.raises(LlmProviderUnavailableError, match="connection lost"):
            provider.generate(build_request())
    finally:
        thread.join(timeout=5)
        listener.close()


def test_ollama_provider_sends_a_fixed_seed_and_context_size(
    ollama_mock_server: str,
) -> None:
    provider = OllamaProvider(base_url=ollama_mock_server)

    first = provider.generate(build_request())
    first_options = dict(OllamaMockHandler.last_chat_payload["options"])
    provider.generate(build_request())
    second_options = dict(OllamaMockHandler.last_chat_payload["options"])

    assert OLLAMA_DEFAULT_SEED == 20261117
    assert OLLAMA_DEFAULT_NUM_CTX == 8192
    assert first_options["seed"] == OLLAMA_DEFAULT_SEED
    assert first_options["num_ctx"] == OLLAMA_DEFAULT_NUM_CTX
    assert second_options == first_options
    assert first.metadata["seed"] == OLLAMA_DEFAULT_SEED
    assert first.metadata["num_ctx"] == OLLAMA_DEFAULT_NUM_CTX


def test_ollama_provider_sends_the_seed_and_context_size_it_was_given(
    ollama_mock_server: str,
) -> None:
    provider = OllamaProvider(base_url=ollama_mock_server, seed=7, num_ctx=4096)

    provider.generate(build_request())
    options = OllamaMockHandler.last_chat_payload["options"]

    assert (options["seed"], options["num_ctx"]) == (7, 4096)


@pytest.mark.parametrize(
    "kwargs",
    (
        {"seed": 0},
        {"seed": -1},
        {"seed": True},
        {"seed": 1.5},
        {"num_ctx": 0},
        {"num_ctx": True},
        {"num_ctx": "8192"},
    ),
)
def test_ollama_provider_rejects_an_invalid_seed_or_context_size(kwargs: dict[str, Any]) -> None:
    with pytest.raises(LlmValidationError, match="must be an integer of at least 1"):
        OllamaProvider(**kwargs)


class RawReplyHandler(BaseHTTPRequestHandler):
    """Answers every request with one fixed status and body."""

    status: int = 200
    body: bytes = b""

    def log_message(self, format: str, *args: object) -> None:
        """Silence request logs during tests."""

    def do_GET(self) -> None:
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        self.send_response(self.status)
        self.send_header("Content-Length", str(len(self.body)))
        self.end_headers()
        self.wfile.write(self.body)

    do_POST = do_GET


@pytest.fixture
def raw_reply() -> Any:
    server = ThreadingHTTPServer(("127.0.0.1", 0), RawReplyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def reply_with(body: bytes, status: int = 200) -> OllamaProvider:
        RawReplyHandler.status = status
        RawReplyHandler.body = body
        return OllamaProvider(base_url=f"http://127.0.0.1:{server.server_port}", timeout_seconds=5)

    yield reply_with
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


@pytest.mark.parametrize(
    "body",
    [b'{"message": {"content": "caf\xe9"}}', b"[" * 100_000, b"<html>", b""],
    ids=["not UTF-8", "nested too deep", "not JSON", "empty"],
)
def test_a_reply_that_cannot_be_read_is_a_provider_error(raw_reply: Any, body: bytes) -> None:
    provider = raw_reply(body)

    with pytest.raises(LlmProviderError, match="invalid JSON"):
        provider.generate(build_request())
    assert provider.is_available() is False


@pytest.mark.parametrize("count", [True, -1, 1.5, "7", None])
def test_a_token_count_that_is_no_count_is_replaced_by_the_estimate(
    raw_reply: Any, count: object
) -> None:
    reply = {
        "message": {"content": "one two three"},
        "done": True,
        "prompt_eval_count": count,
        "eval_count": count,
    }
    result = raw_reply(json.dumps(reply).encode()).generate(build_request())

    assert result.usage.output_tokens == 3
    assert result.usage.input_tokens > 0


@pytest.mark.parametrize("status", [200, 500])
def test_the_error_text_of_ollama_is_kept_short_and_on_one_line(
    raw_reply: Any, status: int
) -> None:
    text = "model requires\nmore memory " + "x" * 500
    provider = raw_reply(json.dumps({"error": text}).encode(), status)

    with pytest.raises(LlmProviderError, match="model requires more memory") as raised:
        provider.generate(build_request())
    assert "\n" not in str(raised.value)
    assert len(str(raised.value)) < 300


def test_an_http_error_without_a_readable_text_keeps_its_code(raw_reply: Any) -> None:
    with pytest.raises(LlmProviderError, match="^Ollama HTTP error: 502$"):
        raw_reply(b"\xff", 502).generate(build_request())
