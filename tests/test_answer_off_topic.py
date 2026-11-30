"""Tests for the off-topic mark of POST /answer.

"Off topic" here means one thing: no content word of the question is in any
record of the index. The search is a fake that returns fixed results, so the
gate outcome is chosen by the test. The mark is read from a real index written
to a temporary directory, with term statistics verified by hash.
"""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from project5_ai.api.answer_service import answer_with_local_index, is_off_topic
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.indexing.index_snapshot import TERM_STATISTICS_FILENAME, write_index_snapshot
from project5_ai.retrieval.coverage import CorpusTermStatistics
from project5_ai.retrieval.search_protocol import build_search_output

CONTEXT = ApiRequestContext(request_id="req_topic", trace_id="trace_topic")
EVIDENCE_TEXT = "Real-time-personalization-pipeline streaming event record evt_sample_001."
INDEX_TEXTS = (
    "Prediction record p_001 from prediction_outputs. Entity type: user. Anomaly flag: true.",
    "Model registry record isolation_forest:v007 from model_metadata. Status: rolled_back.",
    EVIDENCE_TEXT,
)
OFF_TOPIC = "What is the weather in Bengaluru today?"
SHARES_A_WORD = "Which language model are you?"
CONSOLE_JS = Path("src/project5_ai/api/static/console.js").read_text(encoding="utf-8")


def write_index(index_dir: Path) -> Path:
    lines = [
        json.dumps({"document_id": f"chunk_{number:03d}", "text": text}) + "\n"
        for number, text in enumerate(INDEX_TEXTS, start=1)
    ]
    write_index_snapshot(
        index_dir,
        vectors=np.zeros((len(lines), 4), dtype=np.float64),
        document_lines=lines,
        manifest={
            "embedding_model": "deterministic-hash-embedding",
            "embedding_model_version": "local-v001",
            "backend_name": "local_numpy",
            "collection_name": "project5_local",
            "dimension": 4,
            "index_version": "local-index-v001",
            "vector_count": len(lines),
            "vector_dtype": "float64",
        },
    )
    return index_dir


@pytest.fixture
def index_dir(tmp_path: Path) -> Path:
    return write_index(tmp_path / "vector_index")


def record(number: int, coverage: float, score: float = 0.9) -> dict[str, Any]:
    return {
        "document_id": f"chunk_{number:03d}",
        "text": EVIDENCE_TEXT,
        "score": score,
        "query_term_coverage": coverage,
        "metadata": {"source_project": "project1", "source_record_id": f"rec_{number:03d}"},
    }


def runner_for(records: list[dict[str, Any]]) -> Any:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0, stdout=json.dumps(build_search_output(payloads=records)), stderr=""
        )

    return fake_runner


def answer(
    index_path: Path, records: list[dict[str, Any]], query: str, **request_fields: Any
) -> AnswerResponse:
    return answer_with_local_index(
        request=AnswerRequest(query=query, **request_fields),
        context=CONTEXT,
        index_path=index_path,
        command_runner=runner_for(records),
    )


BELOW_FLOOR = [record(number, 0.1) for number in range(1, 4)]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("weather Bengaluru today", True),
        ("capital of France", True),
        ("language model", False),
        ("poem about anomalies", False),
        ("funnel_day flagged", False),
        ("what is the", False),
        ("something more", False),
        ("", False),
    ],
)
def test_a_question_has_no_term_in_the_index_only_when_every_content_word_is_unknown(
    question: str, expected: bool
) -> None:
    statistics = CorpusTermStatistics.from_texts(
        ("Model registry record. Anomaly flag: true.", "Entity type: funnel_day.")
    )

    assert statistics.has_no_term_in_the_index(question) is expected


def test_a_floor_refusal_with_no_word_in_any_record_is_marked_off_topic(index_dir: Path) -> None:
    response = answer(index_dir, BELOW_FLOOR, OFF_TOPIC)

    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert response.answer_metadata["off_topic"] is True
    assert response.answer_metadata["words_in_no_record"] == ["weather", "bengaluru", "today"]
    assert (response.status, response.answer_status) == ("empty", "insufficient_evidence")


def test_the_mark_changes_nothing_else_of_the_refusal(index_dir: Path, tmp_path: Path) -> None:
    marked = answer(index_dir, BELOW_FLOOR, OFF_TOPIC).model_dump(mode="json")
    unmarked = answer(tmp_path / "no_index", BELOW_FLOOR, OFF_TOPIC).model_dump(mode="json")

    assert marked["answer_metadata"].pop("off_topic") is True
    assert marked["answer_metadata"].pop("words_in_no_record")
    assert "off_topic" not in unmarked["answer_metadata"]
    assert marked == unmarked


def test_a_question_that_shares_one_word_with_a_record_is_not_marked(index_dir: Path) -> None:
    response = answer(index_dir, BELOW_FLOOR, SHARES_A_WORD)

    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert response.answer_metadata["words_in_no_record"] == ["language"]
    assert "off_topic" not in response.answer_metadata
    assert is_off_topic(SHARES_A_WORD, index_dir) is False


def test_a_question_that_names_a_stored_source_value_is_not_marked(index_dir: Path) -> None:
    response = answer(index_dir, BELOW_FLOOR, "weather in project4")

    assert response.answer_metadata["words_in_no_record"] == ["weather"]
    assert "off_topic" not in response.answer_metadata
    assert is_off_topic("weather in project4", index_dir) is False


@pytest.mark.parametrize(
    ("records", "fields", "reason"),
    [
        ([], {}, "empty_retrieval"),
        ([record(1, 1.0, score=0.5)], {"min_score": 0.9}, "below_min_score"),
    ],
)
def test_other_refusals_and_answers_are_never_marked(
    index_dir: Path, records: list[dict[str, Any]], fields: dict[str, Any], reason: str
) -> None:
    refused = answer(index_dir, records, OFF_TOPIC, **fields)
    answered = answer(index_dir, [record(1, 1.0)], OFF_TOPIC)

    assert refused.answer_metadata["reason"] == reason
    assert "off_topic" not in refused.answer_metadata
    assert answered.answer_status == "ok"
    assert "off_topic" not in answered.answer_metadata


def test_without_verified_statistics_nothing_is_marked(index_dir: Path, tmp_path: Path) -> None:
    tampered = write_index(tmp_path / "tampered")
    (tampered / TERM_STATISTICS_FILENAME).write_bytes(
        (tampered / TERM_STATISTICS_FILENAME).read_bytes() + b" "
    )

    assert is_off_topic(OFF_TOPIC, index_dir) is True
    for path in (tmp_path / "no_index", tampered):
        assert is_off_topic(OFF_TOPIC, path) is False
        assert "off_topic" not in answer(path, BELOW_FLOOR, OFF_TOPIC).answer_metadata


def test_the_http_refusal_carries_the_mark_and_keeps_its_status(index_dir: Path) -> None:
    def handler(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        return answer_with_local_index(
            request=request,
            context=context,
            index_path=index_dir,
            command_runner=runner_for(BELOW_FLOOR),
        )

    app = create_app(answer_handler=handler)

    async def post() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/answer", json={"query": OFF_TOPIC})

    response = asyncio.run(post())

    assert response.status_code == 200
    assert response.json()["answer_metadata"]["off_topic"] is True
    assert response.json()["answer_status"] == "insufficient_evidence"


def test_the_console_hint_says_off_topic_only_for_the_mark() -> None:
    match = re.search(
        r"function renderNoRecordWords\(metadata\) \{.*?\n  \}\n", CONSOLE_JS, re.DOTALL
    )
    assert match is not None
    body = match.group()

    assert "metadata.off_topic === true" in body
    assert "Off topic for the indexed records. None of these words appear in any record: " in body
    assert 'These words appear in no record: ${words.join(", ")}' in body
    assert "answerHint.textContent" in body
