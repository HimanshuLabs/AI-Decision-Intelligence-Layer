"""Regression tests for safe mock answers returned by the HTTP API."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
from fastapi import FastAPI

from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.retrieval.search_protocol import build_search_output


async def async_post(
    app: FastAPI,
    path: str,
    *,
    json_body: dict[str, Any],
) -> httpx.Response:
    """Execute an ASGI POST request without Starlette TestClient."""
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(
        transport=transport,
        base_url="http://testserver",
    ) as client:
        return await client.post(path, json=json_body)


def post(
    app: FastAPI,
    path: str,
    *,
    json_body: dict[str, Any],
) -> httpx.Response:
    """Execute an ASGI POST request from a synchronous test."""
    return asyncio.run(async_post(app, path, json_body=json_body))


def build_record() -> dict[str, Any]:
    """Build one deterministic local-index search record."""
    return {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": (
            "Real-time-personalization-pipeline streaming event record evt_sample_001 from "
            "events_sample. "
            "User user_001 performed event product_view for product sku_001."
        ),
        "score": 0.91,
        "query_term_coverage": 1.0,
        "metadata": {
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "domain_tag": "streaming_events",
            "chunk_hash": "a" * 64,
            "event_timestamp": "2026-06-17T08:30:00+00:00",
        },
    }


def fake_runner(
    command: list[str],
    timeout_seconds: float,
) -> SearchCommandResult:
    """Return one deterministic record without reading a local index."""
    del command
    del timeout_seconds

    return SearchCommandResult(
        returncode=0,
        stdout=json.dumps(build_search_output(payloads=[build_record()])),
        stderr="",
    )


def mock_answer_handler(
    request: AnswerRequest,
    context: ApiRequestContext,
) -> AnswerResponse:
    """Run the real local answer flow with the default mock provider."""
    return answer_with_local_index(
        request=request,
        context=context,
        command_runner=fake_runner,
    )


def test_answer_endpoint_mock_provider_does_not_echo_prompt_content() -> None:
    app = create_app(answer_handler=mock_answer_handler)

    response = post(
        app,
        "/answer",
        json_body={
            "query": "Which event shows user_001 viewed sku_001?",
            "mode": "hybrid",
            "top_k": 5,
            "rerank": True,
            "include_evidence": True,
            "llm_provider": "mock",
        },
    )

    assert response.status_code == 200

    payload = response.json()
    answer = payload["answer"]

    assert payload["answer_status"] == "ok"
    assert payload["provider_name"] == "mock"
    assert payload["citations"] == ["[1]"]
    assert answer == (
        "Mock grounded answer: Highest-ranked evidence identifies source record "
        "evt_sample_001 from Real-time-personalization-pipeline. [1]"
    )

    for forbidden_text in (
        "System instruction:",
        "User request:",
        "Retrieved evidence count:",
        "Retrieved evidence:",
        "Retrieval is the source of truth",
        "Question:",
    ):
        assert forbidden_text not in answer
        assert forbidden_text not in response.text
