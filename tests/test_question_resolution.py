"""Tests for question resolution: synonyms, the production model, before and after a version.

The model records are written to a documents file in a temporary index folder;
the term check is a fixed set of words.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.question_resolution import model_records, resolve_question
from project5_ai.api.schemas import AnswerRequest
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.retrieval.search_protocol import build_search_output

INDEX_WORDS = {"model", "user", "production", "features", "drift", "music", "city"}


def in_index(term: str) -> bool:
    return term in INDEX_WORDS


def registry(version: str, status: str, promoted_at: str | None) -> str:
    promoted = f" Promoted at: {promoted_at}." if promoted_at else ""
    return (
        f"ML-Pipeline-Anomaly-Detection model registry record isolation_forest:{version} from "
        f"model_metadata. Model isolation_forest version {version}. Status: {status}.{promoted}"
    )


# v005 was promoted before v004 (a rollback put v004 back): the time order is not the number order.
REGISTRY = [
    registry("v001", "retired", "2026-06-10T04:03:12+00:00"),
    registry("v003", "retired", None),
    registry("v004", "archived", "2026-11-16T04:18:54+00:00"),
    registry("v005", "rolled_back", "2026-11-16T04:08:35+00:00"),
    registry("v007", "archived", "2026-11-26T12:11:33+00:00"),
    registry("v008", "production", "2026-11-29T20:10:01+00:00"),
]


@pytest.fixture
def index(tmp_path: Path) -> Path:
    folder = tmp_path / "vector_index"
    folder.mkdir()
    with (folder / "documents.jsonl").open("w", encoding="utf-8") as handle:
        for number, text in enumerate(REGISTRY):
            handle.write(json.dumps({"document_id": f"doc_{number}", "text": text}) + "\n")
        handle.write(json.dumps({"document_id": "other", "text": "User id: 42. Total events: 15."}))
        handle.write("\n")
    return folder


def resolve(question: str, index: Path) -> tuple[str, tuple[str, ...]]:
    resolved = resolve_question(question, index, is_in_index=in_index)
    return resolved.query, resolved.resolutions


def test_model_records_are_read_from_the_documents_file(index: Path) -> None:
    records = {record.version: record for record in model_records(index)}

    assert sorted(records) == ["v001", "v003", "v004", "v005", "v007", "v008"]
    assert records["v008"].status == "production"
    assert records["v003"].promoted_at is None


def test_a_synonym_is_used_only_next_to_a_word_of_its_subject(index: Path) -> None:
    assert resolve("Which model is live right now?", index) == (
        "Which model is production right now?",
        ("live -> production",),
    )
    assert resolve("Show me the profile of user 42.", index) == (
        "Show me the features of user 42.",
        ("profile -> features",),
    )
    assert resolve("Where do I live?", index) == ("Where do I live?", ())
    assert resolve("Which city has the best live music?", index)[1] == ()
    assert resolve("What is my profile picture?", index)[1] == ()


def test_no_synonym_is_used_without_the_term_check(index: Path) -> None:
    resolved = resolve_question("Which model is live?", index, is_in_index=None)

    assert resolved.query == "Which model is live?"


def test_the_production_model_of_other_records_is_put_as_its_version(index: Path) -> None:
    assert resolve("Is there any drift on the production model?", index) == (
        "Is there any drift on model v008?",
        ("production model -> v008",),
    )
    assert resolve("Which predictions did the current model make?", index)[0] == (
        "Which predictions did model v008 make?"
    )


def test_a_question_about_the_production_model_itself_is_not_changed(index: Path) -> None:
    question = "Which feature schema does the production model use?"

    assert resolve(question, index) == (question, ())
    assert resolve("Is there drift on the production model v007?", index)[1] == ()


def test_before_and_after_follow_the_time_of_promotion_not_the_number(index: Path) -> None:
    assert resolve("Which model was in production before v008?", index) == (
        "Which model was in production v007?",
        ("before v008 -> v007",),
    )
    assert resolve("Which model was in production before v005?", index)[0].endswith("v001?")
    assert resolve("What was promoted after v005?", index)[0] == "What was promoted v004?"
    assert resolve("What came after v008?", index)[1] == ()
    assert resolve("What came after v003?", index)[1] == ()


def test_without_a_documents_file_only_synonyms_apply(tmp_path: Path) -> None:
    assert resolve("Is there drift on the production model?", tmp_path)[1] == ()
    assert resolve("Which model is live?", tmp_path)[1] == ("live -> production",)


def test_the_answer_searches_the_resolved_question_and_echoes_the_asked_one(index: Path) -> None:
    searched: list[str] = []
    drift = (
        "ML-Pipeline-Anomaly-Detection observability event e1 from drift_validation_rollback. "
        "Event type: drift. Model isolation_forest version v008. Subject: clicks. Status: normal."
    )

    def runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        prefix = "--query="
        searched.extend(part.removeprefix(prefix) for part in command if part.startswith(prefix))
        payload: dict[str, Any] = {
            "document_id": "chunk_drift",
            "text": drift,
            "score": 0.9,
            "query_term_coverage": 1.0,
            "metadata": {"source_project": "project4", "source_record_id": "e1"},
        }
        return SearchCommandResult(
            returncode=0, stdout=json.dumps(build_search_output(payloads=[payload])), stderr=""
        )

    response = answer_with_local_index(
        request=AnswerRequest(query="Is there any drift on the production model?"),
        context=ApiRequestContext(request_id="req_resolve", trace_id="trace_resolve"),
        index_path=index,
        command_runner=runner,
    )

    assert searched == ["Is there any drift on model v008?"]
    assert response.query == "Is there any drift on the production model?"
    assert response.answer_status == "ok"
    assert response.answer_metadata["question_as_searched"] == "Is there any drift on model v008?"
    assert response.answer_metadata["question_resolutions"] == ["production model -> v008"]


@pytest.mark.parametrize(
    ("question", "searched"),
    [
        ("What did customer id 11 spend?", "What did customer 11 spend?"),
        ("What did customer number 11 spend?", "What did customer 11 spend?"),
        ("What did the customer with id 11 spend?", "What did the customer 11 spend?"),
        ("What did customer (id 11) spend?", "What did customer 11 spend?"),
        ("What did customer 306,274 spend?", "What did customer 306274 spend?"),
        ("What did customer ids 11 and 18 spend?", "What did customers 11 and 18 spend?"),
    ],
)
def test_an_id_is_put_in_its_plain_form(
    index: Path, question: str, searched: str
) -> None:
    query, resolutions = resolve(question, index)

    assert query == searched
    assert len(resolutions) == 1
    assert resolve(searched, index) == (searched, ())


def test_a_question_with_plain_ids_is_not_changed(index: Path) -> None:
    for question in ("customer 11", "customers 11, 57 and 42", "users 306,274", "top products: 5"):
        assert resolve(question, index) == (question, ())
