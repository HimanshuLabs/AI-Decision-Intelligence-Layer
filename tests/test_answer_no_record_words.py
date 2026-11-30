"""Tests for the refusal hint of POST /answer: the question words that are in no record.

The search is a fake that returns fixed results, so the gate outcome is
chosen by the test. The hint is read from a real index written to a temporary
directory, with term statistics verified by hash.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest

from project5_ai.api.answer_service import (
    MAX_NO_RECORD_WORDS,
    answer_with_local_index,
    no_record_words,
)
from project5_ai.api.app import create_app
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.indexing.index_snapshot import (
    TERM_STATISTICS_FILENAME,
    term_statistics_bytes,
    write_index_snapshot,
)
from project5_ai.retrieval.coverage import QUESTION_RULE_VERSION
from project5_ai.retrieval.search_protocol import build_search_output

CONTEXT = ApiRequestContext(request_id="req_hint", trace_id="trace_hint")
AUDIT_LOGGER_NAME = "project5_ai.api.answer_audit"
EVIDENCE_TEXT = "Real-time-personalization-pipeline streaming event record evt_sample_001."
INDEX_TEXTS = (
    "Prediction record p_001 from prediction_outputs. Entity type: user. Anomaly flag: true.",
    "Model registry record isolation_forest:v007 from model_metadata. Status: rolled_back.",
    EVIDENCE_TEXT,
)
QUESTION = "show something from mlOps"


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
    index_path: Path,
    records: list[dict[str, Any]],
    query: str = QUESTION,
    **request_fields: Any,
) -> AnswerResponse:
    return answer_with_local_index(
        request=AnswerRequest(query=query, **request_fields),
        context=CONTEXT,
        index_path=index_path,
        command_runner=runner_for(records),
    )


BELOW_FLOOR = [record(number, 0.1) for number in range(1, 4)]


def test_a_floor_refusal_names_the_words_in_no_record(index_dir: Path) -> None:
    response = answer(index_dir, BELOW_FLOOR)

    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert response.answer_metadata["words_in_no_record"] == ["mlops"]
    assert response.answer_metadata["question_rule"] == QUESTION_RULE_VERSION


def test_the_hint_changes_nothing_else_of_the_refusal(index_dir: Path, tmp_path: Path) -> None:
    with_hint = answer(index_dir, BELOW_FLOOR).model_dump(mode="json")
    without_hint = answer(tmp_path / "no_index", BELOW_FLOOR).model_dump(mode="json")

    assert with_hint["answer_metadata"].pop("words_in_no_record") == ["mlops"]
    assert with_hint["answer_metadata"].pop("off_topic") is True
    assert "words_in_no_record" not in without_hint["answer_metadata"]
    assert "off_topic" not in without_hint["answer_metadata"]
    assert with_hint == without_hint
    assert (with_hint["status"], with_hint["answer_status"]) == ("empty", "insufficient_evidence")
    assert with_hint["results"] == []


@pytest.mark.parametrize(
    ("records", "fields", "reason"),
    [
        ([], {}, "empty_retrieval"),
        ([record(1, 1.0, score=0.5)], {"min_score": 0.9}, "below_min_score"),
    ],
)
def test_other_refusals_carry_no_hint(
    index_dir: Path, records: list[dict[str, Any]], fields: dict[str, Any], reason: str
) -> None:
    response = answer(index_dir, records, **fields)

    assert response.answer_metadata["reason"] == reason
    assert "words_in_no_record" not in response.answer_metadata
    assert response.answer_metadata["question_rule"] == QUESTION_RULE_VERSION


def test_an_answered_question_carries_no_hint(index_dir: Path) -> None:
    response = answer(index_dir, [record(1, 1.0)], query="zzunseen evt_sample_001")

    assert response.answer_status == "ok"
    assert "words_in_no_record" not in response.answer_metadata
    assert response.answer_metadata["question_rule"] == QUESTION_RULE_VERSION


def test_without_verified_current_statistics_there_is_no_hint(
    index_dir: Path, tmp_path: Path
) -> None:
    tampered = write_index(tmp_path / "tampered")
    (tampered / TERM_STATISTICS_FILENAME).write_bytes(
        (tampered / TERM_STATISTICS_FILENAME).read_bytes() + b" "
    )
    other_rule = write_index(tmp_path / "other_rule")
    data = term_statistics_bytes(
        term_rule="terms_v0", document_count=1, document_frequency={"zulu": 1}
    )
    (other_rule / TERM_STATISTICS_FILENAME).write_bytes(data)
    manifest_path = other_rule / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["files_sha256"]["term_statistics"] = hashlib.sha256(data).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    assert no_record_words(QUESTION, index_dir) == ["mlops"]
    for path in (tmp_path / "no_index", tampered, other_rule):
        assert no_record_words(QUESTION, path) == []
        response = answer(path, BELOW_FLOOR)
        assert response.answer_metadata["reason"] == "below_relevance_floor"
        assert "words_in_no_record" not in response.answer_metadata


def test_stored_source_values_are_left_out_and_the_list_is_capped(index_dir: Path) -> None:
    many = " ".join(f"zzword{chr(97 + number)}" for number in range(MAX_NO_RECORD_WORDS + 5))

    assert no_record_words("project4 project1_events mlOps", index_dir) == ["mlops"]
    assert len(no_record_words(many, index_dir)) == MAX_NO_RECORD_WORDS
    assert no_record_words("flagged rolled_back evt_sample_001", index_dir) == []


def test_the_http_refusal_keeps_its_status_and_the_audit_gains_no_field(
    index_dir: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def handler(request: AnswerRequest, context: ApiRequestContext) -> AnswerResponse:
        return answer_with_local_index(
            request=request,
            context=context,
            index_path=index_dir,
            command_runner=runner_for(BELOW_FLOOR),
        )

    caplog.set_level(logging.INFO, logger=AUDIT_LOGGER_NAME)
    app = create_app(answer_handler=handler)

    async def post() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.post("/answer", json={"query": QUESTION})

    response = asyncio.run(post())
    payload = response.json()
    audit = [item for item in caplog.records if item.name == AUDIT_LOGGER_NAME]

    assert response.status_code == 200
    assert payload["answer_metadata"]["reason"] == "below_relevance_floor"
    assert payload["answer_metadata"]["words_in_no_record"] == ["mlops"]
    assert len(audit) == 1
    assert audit[0].failure_reason == "below_relevance_floor"
    assert not hasattr(audit[0], "words_in_no_record")
    assert not hasattr(audit[0], "question_rule")
