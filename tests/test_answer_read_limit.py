"""Tests for the read-limit sentence of an answer drawn from a bounded read."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.api.source_reads import read_limit_note
from project5_ai.llm import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmTokenUsage,
)
from project5_ai.retrieval.search_protocol import build_search_output

PREDICTIONS = "project4.postgres.prediction_outputs"
USERS = "project1.api.features"
REGISTRY = "project4.postgres.model_metadata"
RUN_ID = "0cbe4b79-5fd9-4628-bb01-b7eeaf918cf7"
PREDICTION_READ = {
    "records_read": 2000,
    "slice_limit": 2000,
    "truncated": True,
    "batch_run_id": RUN_ID,
    "selection_row_count": 59255,
}
USER_READ = {"records_read": 1000, "slice_limit": 1000, "truncated": True}
REGISTRY_READ = {"records_read": 7, "slice_limit": None, "truncated": False}
MANIFEST = {
    "source_reads": {
        PREDICTIONS: PREDICTION_READ,
        USERS: USER_READ,
        REGISTRY: REGISTRY_READ,
    }
}
PREDICTION_CLAUSE = f"2,000 of the 59,255 anomalies of batch run {RUN_ID}"
USER_CLAUSE = "the first 1,000 users the feature API returned (it holds more)"
SENTENCE_END = "so a count or comparison here describes those records, not the whole source."
ANSWER_TEXT = "According to [1], Real-time-personalization-pipeline recorded evt_sample_001."


def sentence(clauses: str) -> str:
    return f"Read limit: these records come from a bounded read ({clauses}), {SENTENCE_END}"


def test_a_truncated_prediction_read_names_both_numbers_and_the_batch_run() -> None:
    note, metadata = read_limit_note(MANIFEST, [PREDICTIONS])

    assert note == sentence(PREDICTION_CLAUSE)
    assert metadata == {PREDICTIONS: PREDICTION_READ}


def test_a_truncated_user_read_says_the_source_holds_more_and_gives_no_total() -> None:
    note, metadata = read_limit_note(MANIFEST, [USERS, USERS])

    assert note == sentence(USER_CLAUSE)
    assert note is not None and "of the" not in note
    assert metadata == {USERS: USER_READ}


def test_two_truncated_sources_are_joined_with_and_in_source_id_order() -> None:
    note, metadata = read_limit_note(MANIFEST, [PREDICTIONS, REGISTRY, USERS])

    assert note == sentence(f"{USER_CLAUSE} and {PREDICTION_CLAUSE}")
    assert list(metadata or {}) == [USERS, PREDICTIONS]


def test_another_truncated_source_gets_the_plain_clause() -> None:
    manifest = {
        "source_reads": {REGISTRY: {"records_read": 1500, "slice_limit": 1500, "truncated": True}}
    }

    note, _metadata = read_limit_note(manifest, [REGISTRY])

    assert note == sentence(
        "1,500 records of ML-Pipeline-Anomaly-Detection.postgres.model_metadata "
        "(the source holds more)"
    )


@pytest.mark.parametrize(
    "kept",
    [[], [REGISTRY], ["project1.files.events_sample"], [None, 7]],
)
def test_no_truncated_kept_source_gives_no_note(kept: list[Any]) -> None:
    assert read_limit_note(MANIFEST, kept) == (None, None)


@pytest.mark.parametrize(
    "manifest",
    [
        None,
        "manifest",
        [MANIFEST],
        {},
        {"source_reads": "reads"},
        {"source_reads": {PREDICTIONS: {**PREDICTION_READ, "records_read": "2000"}}},
        {"source_reads": {PREDICTIONS: {**PREDICTION_READ, "selection_row_count": 10}}},
        {"source_reads": {PREDICTIONS: {**PREDICTION_READ, "extra": 1}}},
    ],
)
def test_a_missing_or_malformed_manifest_gives_no_note(manifest: Any) -> None:
    assert read_limit_note(manifest, [PREDICTIONS]) == (None, None)


class StaticProvider(LlmProvider):
    """Provider that answers from the one evidence record of these tests."""

    @property
    def provider_name(self) -> str:
        return "static"

    @property
    def model_name(self) -> str:
        return "static-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    def is_available(self) -> bool:
        return True

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=ANSWER_TEXT,
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=25, output_tokens=8),
            latency_ms=4.5,
            metadata={},
        )


def search_record(*, source_id: str, coverage: float = 1.0) -> dict[str, Any]:
    return {
        "document_id": "chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
        "text": "Real-time-personalization-pipeline streaming event record evt_sample_001.",
        "score": 0.91,
        "query_term_coverage": coverage,
        "metadata": {
            "source_id": source_id,
            "source_project": "project1",
            "source_system": "local_file",
            "source_entity": "events_sample",
            "source_record_id": "evt_sample_001",
            "chunk_hash": "a" * 64,
        },
    }


def answer(
    index_dir: Path,
    *,
    source_id: str = PREDICTIONS,
    coverage: float = 1.0,
) -> AnswerResponse:
    output = json.dumps(
        build_search_output(payloads=[search_record(source_id=source_id, coverage=coverage)])
    )

    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(returncode=0, stdout=output, stderr="")

    return answer_with_local_index(
        request=AnswerRequest(query="show Real-time-personalization-pipeline streaming events"),
        context=ApiRequestContext(request_id="req_read_limit", trace_id="trace_read_limit"),
        index_path=index_dir,
        command_runner=fake_runner,
        provider=StaticProvider(),
    )


def index_dir_with(tmp_path: Path, manifest_text: str | None) -> Path:
    index_dir = tmp_path / "vector_index"
    index_dir.mkdir(parents=True)
    if manifest_text is not None:
        (index_dir / "manifest.json").write_text(manifest_text, encoding="utf-8")
    return index_dir


def test_an_ok_answer_from_a_truncated_read_gets_the_paragraph_and_metadata(
    tmp_path: Path,
) -> None:
    response = answer(index_dir_with(tmp_path, json.dumps(MANIFEST)))

    assert response.answer_status == "ok"
    assert response.answer == f"{ANSWER_TEXT}\n\n{sentence(PREDICTION_CLAUSE)}"
    assert response.answer_metadata["read_limit"] == {PREDICTIONS: PREDICTION_READ}
    assert response.citations == ["[1]"]


def test_an_insufficient_evidence_answer_gets_no_note(tmp_path: Path) -> None:
    response = answer(index_dir_with(tmp_path, json.dumps(MANIFEST)), coverage=0.1)

    assert response.answer_status == "insufficient_evidence"
    assert "Read limit" not in response.answer
    assert "read_limit" not in response.answer_metadata


@pytest.mark.parametrize("manifest_text", [None, "{not json", json.dumps({"source_reads": {}})])
def test_without_a_usable_read_the_ok_answer_is_unchanged(
    tmp_path: Path,
    manifest_text: str | None,
) -> None:
    response = answer(index_dir_with(tmp_path, manifest_text))
    reference = answer(index_dir_with(tmp_path / "reference", None))

    assert response.answer_status == "ok"
    assert response.answer == ANSWER_TEXT
    assert "read_limit" not in response.answer_metadata
    assert response.model_dump(mode="json") == reference.model_dump(mode="json")


def test_an_ok_answer_from_an_untruncated_source_is_unchanged(tmp_path: Path) -> None:
    response = answer(index_dir_with(tmp_path, json.dumps(MANIFEST)), source_id=REGISTRY)

    assert response.answer == ANSWER_TEXT
    assert "read_limit" not in response.answer_metadata
