"""Tests for the local API smoke-check script."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT_PATH = Path("scripts/smoke_api.py")


def load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("smoke_api_script", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load smoke_api.py module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_args() -> argparse.Namespace:
    return argparse.Namespace(
        base_url="http://127.0.0.1:8005",
        timeout_seconds=5.0,
        query="show Real-time-personalization-pipeline streaming events",
        top_k=5,
        mode="hybrid",
        min_score=0.1,
        pretty=False,
        allow_degraded=False,
    )


def test_smoke_report_is_ok_for_valid_api_responses(monkeypatch: pytest.MonkeyPatch) -> None:
    module = load_script_module()
    requests: list[dict[str, Any]] = []

    def posted(path: str) -> int:
        return sum(request["url"].endswith(path) for request in requests)

    def fake_http_request(**kwargs: Any) -> Any:
        requests.append(kwargs)
        url = kwargs["url"]
        method = kwargs["method"]

        if method == "GET" and url.endswith("/health"):
            return module.HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps({"status": "ok"}),
            )

        if method == "GET" and url.endswith("/metrics"):
            return module.HttpResponse(
                status_code=200,
                headers={"content-type": "text/plain; version=0.0.4"},
                body=(
                    f"project5_retrieval_requests_total {posted('/retrieve')}.0\n"
                    f"project5_answer_requests_total {posted('/answer')}.0\n"
                ),
            )

        if method == "POST" and url.endswith("/retrieve"):
            return module.HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(
                    {
                        "status": "ok",
                        "request_id": "req_local_api_smoke_retrieve",
                        "trace_id": "trace_local_api_smoke_retrieve",
                        "results": [{"document_id": "doc-1"}],
                    },
                ),
            )

        if method == "POST" and url.endswith("/answer"):
            return module.HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps(
                    {
                        "status": "ok",
                        "answer_status": "ok",
                        "provider_name": "mock",
                        "request_id": "req_local_api_smoke_answer",
                        "trace_id": "trace_local_api_smoke_answer",
                    },
                ),
            )

        raise AssertionError(f"Unexpected request: {method} {url}")

    monkeypatch.setattr(module, "http_request", fake_http_request)

    report = module.build_smoke_report(build_args())

    assert report["status"] == "ok"
    assert report["check_count"] == 5
    assert report["failed_check_count"] == 0

    retrieve_request = next(
        request
        for request in requests
        if request["method"] == "POST" and request["url"].endswith("/retrieve")
    )
    assert retrieve_request["payload"]["mode"] == "hybrid"
    assert retrieve_request["headers"]["X-Trace-ID"] == "trace_local_api_smoke_retrieve"

    answer_request = next(
        request
        for request in requests
        if request["method"] == "POST" and request["url"].endswith("/answer")
    )
    assert answer_request["payload"]["llm_provider"] == "mock"
    assert answer_request["payload"]["include_evidence"] is True


def test_smoke_report_is_degraded_when_metrics_are_not_prometheus_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    module = load_script_module()

    def fake_http_request(**kwargs: Any) -> Any:
        url = kwargs["url"]

        if url.endswith("/health"):
            return module.HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps({"status": "ok"}),
            )

        if url.endswith("/metrics"):
            return module.HttpResponse(
                status_code=200,
                headers={"content-type": "application/json"},
                body=json.dumps({"status": "not_prometheus"}),
            )

        return module.HttpResponse(
            status_code=200,
            headers={"content-type": "application/json"},
            body=json.dumps(
                {
                    "status": "empty",
                    "answer_status": "insufficient_evidence",
                    "provider_name": "mock",
                    "results": [],
                },
            ),
        )

    monkeypatch.setattr(module, "http_request", fake_http_request)

    report = module.build_smoke_report(build_args())

    assert report["status"] == "degraded"
    assert report["failed_check_count"] == 2

    checks = {check["name"]: check for check in report["checks"]}
    assert checks["metrics_baseline"]["status"] == "failed"
    assert checks["metrics_after_requests"]["status"] == "failed"


def test_validate_answer_rejects_non_mock_provider() -> None:
    module = load_script_module()
    response = module.HttpResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body=json.dumps(
            {
                "status": "ok",
                "answer_status": "ok",
                "provider_name": "ollama",
            },
        ),
    )

    ok, status, details, error = module.validate_answer(response)

    assert ok is False
    assert status == "failed"
    assert details["provider_name"] == "ollama"
    assert error == "expected mock provider for local smoke"


def test_validate_retrieve_rejects_invalid_json_body() -> None:
    module = load_script_module()
    response = module.HttpResponse(
        status_code=200,
        headers={"content-type": "application/json"},
        body="{not-json}",
    )

    ok, status, _details, error = module.validate_retrieve(response)

    assert ok is False
    assert status == "failed"
    assert error is not None
    assert "Expecting property name" in error


def test_main_returns_nonzero_when_report_is_degraded(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    module = load_script_module()

    monkeypatch.setattr(
        module,
        "parse_args",
        lambda: argparse.Namespace(
            base_url="http://127.0.0.1:8005",
            timeout_seconds=5.0,
            query="query",
            top_k=5,
            mode="hybrid",
            min_score=0.1,
            pretty=False,
            allow_degraded=False,
        ),
    )
    monkeypatch.setattr(
        module,
        "build_smoke_report",
        lambda _args: {
            "status": "degraded",
            "base_url": "http://127.0.0.1:8005",
            "check_count": 1,
            "failed_check_count": 1,
            "checks": [],
        },
    )

    exit_code = module.main()

    assert exit_code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "degraded"
