"""Ollama-backed local LLM provider.

This provider targets a local Ollama runtime. It is optional and must not be
required by CI. Tests should use local HTTP mocks, not a live Ollama service.

Default AI-Decision-Intelligence-Layer model decision:
- primary: llama3.2:3b
- fallback: llama3.2:1b
- evaluation candidate: qwen3:4b
"""

from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from time import perf_counter
from typing import Any

from project5_ai.llm.base import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderError,
    LlmProviderUnavailableError,
    LlmTokenUsage,
    LlmValidationError,
)
from project5_ai.llm.mock_provider import estimate_token_count


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Turn every redirect into an HTTP error instead of following it."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _open(request: urllib.request.Request | str, *, timeout_seconds: float) -> Any:
    """Open a request to Ollama with no proxy and without following a redirect.

    A prompt holds retrieved records. It goes to the configured address and
    nowhere else: a proxy named in the environment is not used, and a redirect
    is an HTTP error.
    """
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirects())
    return opener.open(request, timeout=timeout_seconds)

OLLAMA_PROVIDER_NAME = "ollama"
OLLAMA_DEFAULT_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_PRIMARY_MODEL = "llama3.2:3b"
OLLAMA_FALLBACK_MODEL = "llama3.2:1b"
OLLAMA_EVALUATION_MODEL = "qwen3:4b"
OLLAMA_MODEL_VERSION = "local-ollama"
OLLAMA_DEFAULT_TIMEOUT_SECONDS = 120.0
# Sent with every request. The seed reduces run-to-run variation; it does not
# make runs identical. num_ctx is sent so that the context window is the one
# this project sized its prompt for and not whatever the Ollama server defaults
# to.
OLLAMA_DEFAULT_SEED = 20261117
OLLAMA_DEFAULT_NUM_CTX = 8192


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise LlmValidationError(f"{field_name} must not be empty.")
    return normalized


def _normalize_base_url(value: str) -> str:
    normalized = _require_non_empty(value, "base_url").rstrip("/")
    if not normalized.startswith(("http://", "https://")):
        raise LlmValidationError("base_url must start with http:// or https://.")
    return normalized


def _validate_timeout(value: float) -> float:
    timeout = float(value)
    if timeout <= 0:
        raise LlmValidationError("timeout_seconds must be positive.")
    return timeout


def _validate_integer(value: int, field_name: str, *, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise LlmValidationError(f"{field_name} must be an integer of at least {minimum}.")
    return value


def _post_json(
    *,
    url: str,
    payload: Mapping[str, Any],
    timeout_seconds: float,
) -> dict[str, Any]:
    request = urllib.request.Request(
        url=url,
        data=json.dumps(dict(payload)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with _open(request, timeout_seconds=timeout_seconds) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise LlmProviderError(f"Ollama HTTP error: {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise LlmProviderUnavailableError(f"Ollama API unavailable: {exc}") from exc
    except TimeoutError as exc:
        raise LlmProviderUnavailableError("Ollama API request timed out.") from exc
    except (ConnectionError, http.client.HTTPException) as exc:
        # Ollama closed the connection before a whole response: it stopped or
        # restarted (a model runner killed for memory, say). Like a refused
        # connection, the answer is refused as provider_unavailable, never a 500.
        raise LlmProviderUnavailableError(
            f"Ollama API connection lost: {type(exc).__name__}"
        ) from exc

    try:
        decoded = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise LlmProviderError("Ollama API returned invalid JSON.") from exc

    if not isinstance(decoded, dict):
        raise LlmProviderError("Ollama API response must be a JSON object.")

    return decoded


def _get_json(*, url: str, timeout_seconds: float) -> dict[str, Any]:
    try:
        with _open(url, timeout_seconds=timeout_seconds) as response:
            raw_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise LlmProviderError(f"Ollama HTTP error: {exc.code}") from exc
    except urllib.error.URLError as exc:
        raise LlmProviderUnavailableError(f"Ollama API unavailable: {exc}") from exc
    except TimeoutError as exc:
        raise LlmProviderUnavailableError("Ollama API request timed out.") from exc
    except (ConnectionError, http.client.HTTPException) as exc:
        # Ollama closed the connection before a whole response: it stopped or
        # restarted (a model runner killed for memory, say). Like a refused
        # connection, the answer is refused as provider_unavailable, never a 500.
        raise LlmProviderUnavailableError(
            f"Ollama API connection lost: {type(exc).__name__}"
        ) from exc

    try:
        decoded = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise LlmProviderError("Ollama API returned invalid JSON.") from exc

    if not isinstance(decoded, dict):
        raise LlmProviderError("Ollama API response must be a JSON object.")

    return decoded


def _map_finish_reason(response: Mapping[str, Any]) -> LlmFinishReason:
    done_reason = str(response.get("done_reason", "")).strip().lower()

    if done_reason == "length":
        return LlmFinishReason.LENGTH

    if response.get("done") is False:
        return LlmFinishReason.ERROR

    return LlmFinishReason.STOP


def _extract_content(response: Mapping[str, Any]) -> str:
    message = response.get("message")
    if not isinstance(message, dict):
        raise LlmProviderError("Ollama response missing message object.")

    content = message.get("content")
    if not isinstance(content, str) or not content.strip():
        raise LlmProviderError("Ollama response missing message content.")

    return content


@dataclass(frozen=True, slots=True)
class OllamaProvider(LlmProvider):
    """Local Ollama LLM provider."""

    base_url: str = OLLAMA_DEFAULT_BASE_URL
    model: str = OLLAMA_PRIMARY_MODEL
    version: str = OLLAMA_MODEL_VERSION
    timeout_seconds: float = OLLAMA_DEFAULT_TIMEOUT_SECONDS
    seed: int = OLLAMA_DEFAULT_SEED
    num_ctx: int = OLLAMA_DEFAULT_NUM_CTX

    def __post_init__(self) -> None:
        object.__setattr__(self, "seed", _validate_integer(self.seed, "seed", minimum=1))
        object.__setattr__(
            self,
            "num_ctx",
            _validate_integer(self.num_ctx, "num_ctx", minimum=1),
        )
        object.__setattr__(self, "base_url", _normalize_base_url(self.base_url))
        object.__setattr__(self, "model", _require_non_empty(self.model, "model"))
        object.__setattr__(self, "version", _require_non_empty(self.version, "version"))
        object.__setattr__(
            self,
            "timeout_seconds",
            _validate_timeout(self.timeout_seconds),
        )

    @property
    def provider_name(self) -> str:
        """Return provider name."""
        return OLLAMA_PROVIDER_NAME

    @property
    def model_name(self) -> str:
        """Return Ollama model name."""
        return self.model

    @property
    def model_version(self) -> str:
        """Return local Ollama provider version marker."""
        return self.version

    @property
    def chat_url(self) -> str:
        """Return Ollama chat endpoint URL."""
        return f"{self.base_url}/api/chat"

    @property
    def tags_url(self) -> str:
        """Return Ollama tags endpoint URL."""
        return f"{self.base_url}/api/tags"

    def list_models(self) -> tuple[str, ...]:
        """Return model names currently available in Ollama."""
        payload = _get_json(url=self.tags_url, timeout_seconds=self.timeout_seconds)
        models = payload.get("models", [])

        if not isinstance(models, list):
            raise LlmProviderError("Ollama tags response models must be a list.")

        names: list[str] = []
        for model_record in models:
            if isinstance(model_record, dict):
                name = model_record.get("name")
                if isinstance(name, str) and name.strip():
                    names.append(name.strip())

        return tuple(sorted(names))

    def is_available(self) -> bool:
        """Return whether Ollama is reachable and the configured model exists."""
        try:
            names = self.list_models()
        except LlmProviderError:
            return False

        return self.model in names

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        """Generate a response using local Ollama /api/chat."""
        started_at = perf_counter()

        payload = {
            "model": self.model,
            "stream": False,
            "messages": [message.to_dict() for message in request.messages],
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_output_tokens,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
            },
        }

        response = _post_json(
            url=self.chat_url,
            payload=payload,
            timeout_seconds=self.timeout_seconds,
        )

        content = _extract_content(response)
        latency_ms = (perf_counter() - started_at) * 1000

        prompt_eval_count = response.get("prompt_eval_count")
        eval_count = response.get("eval_count")

        input_tokens = (
            prompt_eval_count
            if isinstance(prompt_eval_count, int) and prompt_eval_count >= 0
            else sum(estimate_token_count(message.content) for message in request.messages)
        )
        output_tokens = (
            eval_count
            if isinstance(eval_count, int) and eval_count >= 0
            else estimate_token_count(content)
        )

        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=content,
            finish_reason=_map_finish_reason(response),
            usage=LlmTokenUsage(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
            ),
            latency_ms=latency_ms,
            metadata={
                "ollama_model": response.get("model", self.model),
                "done": response.get("done"),
                "done_reason": response.get("done_reason"),
                "total_duration": response.get("total_duration"),
                "load_duration": response.get("load_duration"),
                "prompt_eval_duration": response.get("prompt_eval_duration"),
                "eval_duration": response.get("eval_duration"),
                "temperature": request.temperature,
                "max_output_tokens": request.max_output_tokens,
                "seed": self.seed,
                "num_ctx": self.num_ctx,
                "base_url": self.base_url,
            },
        )
