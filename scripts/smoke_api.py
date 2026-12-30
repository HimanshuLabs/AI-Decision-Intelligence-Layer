"""Smoke-check a running local AI-Decision-Intelligence-Layer Retrieval API.

The script is intentionally local-first and dependency-light. It does not start
the API, does not require Ollama, does not require paid APIs, and does not write
runtime artifacts.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Small HTTP response container."""

    status_code: int
    headers: dict[str, str]
    body: str


@dataclass(frozen=True, slots=True)
class ApiSmokeCheck:
    """Result of one API smoke check."""

    name: str
    method: str
    path: str
    ok: bool
    status: str
    http_status: int | None = None
    latency_ms: float | None = None
    details: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Smoke-check a running local AI-Decision-Intelligence-Layer API.",
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8005",
        help="Base URL for the running AI-Decision-Intelligence-Layer API.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=5.0,
        help="HTTP timeout for each smoke request.",
    )
    parser.add_argument(
        "--query",
        default="show Real-time-personalization-pipeline streaming events",
        help="Retrieval/answer query used for smoke requests.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k value used for retrieve and answer smoke requests.",
    )
    parser.add_argument(
        "--mode",
        choices=("vector", "keyword", "hybrid"),
        default="hybrid",
        help="Retrieval mode used for retrieve and answer smoke requests.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.1,
        help="Minimum retrieval score used for retrieve and answer smoke requests.",
    )
    parser.add_argument(
        "--pretty",
        action="store_true",
        help="Pretty-print JSON output.",
    )
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help="Return exit code 0 even when one or more smoke checks fail.",
    )
    return parser.parse_args()


def normalize_base_url(base_url: str) -> str:
    """Normalize a base URL for urljoin."""
    normalized = base_url.strip()
    if not normalized:
        raise ValueError("base URL must not be empty")
    return normalized.rstrip("/") + "/"


def build_url(base_url: str, path: str) -> str:
    """Build a full URL from a base URL and endpoint path."""
    return urljoin(normalize_base_url(base_url), path.lstrip("/"))


def http_request(
    *,
    method: str,
    url: str,
    timeout_seconds: float,
    payload: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
) -> HttpResponse:
    """Execute one HTTP request using the Python standard library."""
    request_headers = dict(headers or {})
    data: bytes | None = None

    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        request_headers.setdefault("Content-Type", "application/json")

    request = Request(
        url=url,
        data=data,
        headers=request_headers,
        method=method,
    )

    try:
        with urlopen(request, timeout=timeout_seconds) as response:
            response_body = response.read().decode("utf-8")
            return HttpResponse(
                status_code=response.status,
                headers={key.lower(): value for key, value in response.headers.items()},
                body=response_body,
            )
    except HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        return HttpResponse(
            status_code=exc.code,
            headers={key.lower(): value for key, value in exc.headers.items()},
            body=error_body,
        )
    except URLError as exc:
        raise ConnectionError(str(exc.reason)) from exc


def parse_json_object(body: str) -> dict[str, Any]:
    """Parse an HTTP body as a JSON object."""
    payload = json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("response body must be a JSON object")
    return payload


def run_check(
    *,
    name: str,
    method: str,
    path: str,
    base_url: str,
    timeout_seconds: float,
    payload: dict[str, Any] | None,
    headers: dict[str, str] | None,
    validator: Any,
) -> ApiSmokeCheck:
    """Run one smoke check and convert exceptions into structured status."""
    started_at = time.perf_counter()

    try:
        response = http_request(
            method=method,
            url=build_url(base_url, path),
            timeout_seconds=timeout_seconds,
            payload=payload,
            headers=headers,
        )
        latency_ms = round((time.perf_counter() - started_at) * 1000, 3)
        ok, status, details, error = validator(response)
        return ApiSmokeCheck(
            name=name,
            method=method,
            path=path,
            ok=ok,
            status=status,
            http_status=response.status_code,
            latency_ms=latency_ms,
            details=details,
            error=error,
        )
    except Exception as exc:
        latency_ms = round((time.perf_counter() - started_at) * 1000, 3)
        return ApiSmokeCheck(
            name=name,
            method=method,
            path=path,
            ok=False,
            status="error",
            latency_ms=latency_ms,
            error=str(exc),
        )


def validate_health(response: HttpResponse) -> tuple[bool, str, dict[str, Any], str | None]:
    """Validate /health response."""
    if response.status_code != 200:
        return False, "failed", {}, f"expected HTTP 200, got {response.status_code}"

    try:
        payload = parse_json_object(response.body)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, "failed", {}, str(exc)

    api_status = payload.get("status")
    if api_status != "ok":
        return False, "failed", {"api_status": api_status}, "expected status=ok"

    return True, "ok", {"api_status": api_status}, None


def validate_metrics(response: HttpResponse) -> tuple[bool, str, dict[str, Any], str | None]:
    """Validate /metrics Prometheus response."""
    if response.status_code != 200:
        return False, "failed", {}, f"expected HTTP 200, got {response.status_code}"

    content_type = response.headers.get("content-type", "")
    has_prometheus_text = "text/plain" in content_type
    has_project_metrics = "project5_" in response.body

    details = {
        "content_type": content_type,
        "has_project_metrics": has_project_metrics,
    }

    if not has_prometheus_text:
        return False, "failed", details, "expected Prometheus text/plain response"

    if not has_project_metrics:
        return False, "failed", details, "expected project5_* metrics in response body"

    return True, "ok", details, None


REQUEST_COUNTERS = (
    "project5_retrieval_requests_total",
    "project5_answer_requests_total",
)


def counter_total(body: str, metric: str) -> float:
    """Return the sum of all series of a counter; 0 when it has none yet.

    The HELP and TYPE lines of a counter are there before its first request, so
    the name alone says nothing.
    """
    total = 0.0
    for line in body.splitlines():
        name, _, rest = line.partition("{")
        if rest:
            value = rest.rpartition("}")[2]
        else:
            name, _, value = line.partition(" ")
        if name == metric:
            total += float(value.split()[0])
    return total


def validate_metrics_after_requests(
    response: HttpResponse,
    baseline: Mapping[str, float],
) -> tuple[bool, str, dict[str, Any], str | None]:
    """Validate that the retrieve and the answer request of this run were counted."""
    ok, status, details, error = validate_metrics(response)
    if not ok:
        return ok, status, details, error

    increases = {
        metric: counter_total(response.body, metric) - baseline.get(metric, 0.0)
        for metric in REQUEST_COUNTERS
    }
    not_counted = [metric for metric, increase in increases.items() if increase < 1]

    details = dict(details)
    details["counter_increases"] = increases

    if not_counted:
        return False, "failed", details, f"counters did not rise: {', '.join(not_counted)}"

    return True, "ok", details, None


def validate_retrieve(response: HttpResponse) -> tuple[bool, str, dict[str, Any], str | None]:
    """Validate /retrieve response."""
    if response.status_code != 200:
        return False, "failed", {}, f"expected HTTP 200, got {response.status_code}"

    try:
        payload = parse_json_object(response.body)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, "failed", {}, str(exc)

    retrieval_status = payload.get("status")
    results = payload.get("results", [])
    result_count = len(results) if isinstance(results, list) else 0

    details = {
        "retrieval_status": retrieval_status,
        "result_count": result_count,
        "request_id": payload.get("request_id"),
        "trace_id": payload.get("trace_id"),
    }

    if retrieval_status not in {"ok", "empty"}:
        return False, "failed", details, "expected retrieval status ok or empty"

    return True, "ok", details, None


def validate_answer(response: HttpResponse) -> tuple[bool, str, dict[str, Any], str | None]:
    """Validate /answer response."""
    if response.status_code != 200:
        return False, "failed", {}, f"expected HTTP 200, got {response.status_code}"

    try:
        payload = parse_json_object(response.body)
    except (json.JSONDecodeError, ValueError) as exc:
        return False, "failed", {}, str(exc)

    response_status = payload.get("status")
    answer_status = payload.get("answer_status")

    details = {
        "status": response_status,
        "answer_status": answer_status,
        "provider_name": payload.get("provider_name"),
        "request_id": payload.get("request_id"),
        "trace_id": payload.get("trace_id"),
    }

    if response_status not in {"ok", "empty"}:
        return False, "failed", details, "expected response status ok or empty"

    if answer_status not in {"ok", "insufficient_evidence"}:
        return False, "failed", details, "expected answer status ok or insufficient_evidence"

    provider = payload.get("provider_name")
    if provider is not None and provider != "mock":
        return False, "failed", details, "expected mock provider for local smoke"

    return True, "ok", details, None


def build_retrieve_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Build the /retrieve smoke request payload."""
    return {
        "query": args.query,
        "top_k": args.top_k,
        "mode": args.mode,
        "min_score": args.min_score,
    }


def build_answer_payload(args: argparse.Namespace) -> dict[str, Any]:
    """Build the /answer smoke request payload."""
    return {
        "query": args.query,
        "top_k": args.top_k,
        "mode": args.mode,
        "min_score": args.min_score,
        "llm_provider": "mock",
        "include_evidence": True,
    }


def build_smoke_report(args: argparse.Namespace) -> dict[str, Any]:
    """Run all API smoke checks and return a JSON-serializable report."""
    baseline: dict[str, float] = {}

    def validate_baseline(
        response: HttpResponse,
    ) -> tuple[bool, str, dict[str, Any], str | None]:
        result = validate_metrics(response)
        if result[0]:
            baseline.update(
                (metric, counter_total(response.body, metric)) for metric in REQUEST_COUNTERS
            )
        return result

    def validate_increase(
        response: HttpResponse,
    ) -> tuple[bool, str, dict[str, Any], str | None]:
        return validate_metrics_after_requests(response, baseline)

    checks = [
        run_check(
            name="health",
            method="GET",
            path="/health",
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
            payload=None,
            headers=None,
            validator=validate_health,
        ),
        run_check(
            name="metrics_baseline",
            method="GET",
            path="/metrics",
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
            payload=None,
            headers=None,
            validator=validate_baseline,
        ),
        run_check(
            name="retrieve",
            method="POST",
            path="/retrieve",
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
            payload=build_retrieve_payload(args),
            headers={
                "X-Request-ID": "req_local_api_smoke_retrieve",
                "X-Trace-ID": "trace_local_api_smoke_retrieve",
            },
            validator=validate_retrieve,
        ),
        run_check(
            name="answer",
            method="POST",
            path="/answer",
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
            payload=build_answer_payload(args),
            headers={
                "X-Request-ID": "req_local_api_smoke_answer",
                "X-Trace-ID": "trace_local_api_smoke_answer",
            },
            validator=validate_answer,
        ),
        run_check(
            name="metrics_after_requests",
            method="GET",
            path="/metrics",
            base_url=args.base_url,
            timeout_seconds=args.timeout_seconds,
            payload=None,
            headers=None,
            validator=validate_increase,
        ),
    ]

    failed_checks = [check for check in checks if not check.ok]
    status = "ok" if not failed_checks else "degraded"

    return {
        "status": status,
        "base_url": normalize_base_url(args.base_url).rstrip("/"),
        "check_count": len(checks),
        "failed_check_count": len(failed_checks),
        "checks": [asdict(check) for check in checks],
    }


def main() -> int:
    """Run local API smoke checks."""
    args = parse_args()
    report = build_smoke_report(args)

    indent = 2 if args.pretty else None
    print(json.dumps(report, indent=indent, sort_keys=True))

    if report["status"] != "ok" and not args.allow_degraded:
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
