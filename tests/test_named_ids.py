"""Tests for the named-id check of POST /answer.

A question that names an id (user 3, v008, sku_009) is answered only from kept
records that hold that id. The search is a fake that returns fixed results.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.metrics import ANSWER_REFUSAL_REASONS
from project5_ai.api.named_ids import (
    MAX_NAMED_IDS_NOT_FOUND,
    NAMED_ENTITY_NOT_FOUND_REASON,
    named_ids,
    named_ids_not_in_records,
    record_holds,
)
from project5_ai.api.schemas import AnswerRequest, AnswerResponse
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.retrieval.search_protocol import build_search_output

CONTEXT = ApiRequestContext(request_id="req_named", trace_id="trace_named")
CONSOLE_JS = Path("src/project5_ai/api/static/console.js").read_text(encoding="utf-8")

USER_299 = (
    "Real-time-personalization-pipeline user feature record 299 from user_features. "
    "Domain tag: feature_store. User id: 299. Total events: 18. Page view count: 3. "
    "Product view count: 3. Average event price: 931.75."
)
USER_42 = (
    "Real-time-personalization-pipeline user feature record 42 from user_features. "
    "Domain tag: feature_store. User id: 42. Total events: 15. Purchase count: 1."
)
PREDICTION_USER_22246 = (
    "ML-Pipeline-Anomaly-Detection prediction record 00000fd0 from prediction_outputs. "
    "Model isolation_forest version v008. Entity type: user. Entity id: 22246. "
    "Anomaly score: -0.1377. Anomaly flag: true."
)
PREDICTION_WEB_CUSTOMER = (
    "ML-Pipeline-Anomaly-Detection prediction record fff202f1 from prediction_outputs. "
    "Entity type: web_customer. Entity id: 47366. Anomaly score: -0.1154."
)
REGISTRY_V007 = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v007 from "
    "model_metadata. Model isolation_forest version v007. Status: archived."
)
SAMPLE_EVENT = (
    "Real-time-personalization-pipeline streaming event record evt_sample_002 from "
    "events_sample. User user_002 performed event add_to_cart for product sku_009."
)


@pytest.mark.parametrize(
    ("question", "labels"),
    [
        ("What features does user 3 have?", ["user 3"]),
        ("Is USER 42 anomalous?", ["user 42"]),
        ("users 11 and user 057", ["user 11", "user 57"]),
        ("anomaly score of web customer 47366", ["web customer 47366"]),
        ("web_customer 47366 score", ["web customer 47366"]),
        ("Was customer 100311 flagged?", ["customer 100311"]),
        ("product 107 and campaign 30", ["product 107", "campaign 30"]),
        ("When was v008 promoted?", ["v008"]),
        ("isolation_forest:v008 status", ["v008"]),
        ("Who added sku_009 to the cart?", ["sku_009"]),
        ("What did user_001 do?", ["user_001"]),
        ("feature_schema_v003 models", ["feature_schema_v003"]),
        ("Which model version is active in production?", []),
        ("Show the top 5 users with 2 sessions", []),
        ("rolled_back models from 2026-11-29", []),
        ("", []),
    ],
)
def test_the_ids_a_question_names(question: str, labels: list[str]) -> None:
    assert [named.label for named in named_ids(question)] == labels


def test_a_user_number_counts_only_where_the_record_says_it_is_that_user() -> None:
    user_3 = named_ids("user 3")[0]

    assert "3" in USER_299
    assert record_holds(user_3, USER_299) is False
    assert record_holds(named_ids("user 299")[0], USER_299) is True
    assert record_holds(named_ids("user 22246")[0], PREDICTION_USER_22246) is True
    assert record_holds(named_ids("customer 22246")[0], PREDICTION_USER_22246) is False
    assert record_holds(named_ids("web customer 47366")[0], PREDICTION_WEB_CUSTOMER) is True


def test_a_lakehouse_member_counts_where_the_record_names_its_id() -> None:
    campaign = "Batch-Lakehouse-Marketing-Analytics campaign record 10. Campaign id: 10."
    customer = "Batch-Lakehouse-Marketing-Analytics customer value record 57. Customer id: 57."
    product = "Batch-Lakehouse-Marketing-Analytics product sales record 107. Product id: 107."

    assert named_ids_not_in_records("What is the ROAS of campaign 10?", [campaign]) == []
    assert named_ids_not_in_records("What did customer 57 spend?", [customer]) == []
    assert named_ids_not_in_records("How many units of product 107 sold?", [product]) == []
    assert named_ids_not_in_records("What is the ROAS of campaign 1?", [campaign]) == [
        "campaign 1"
    ]
    # A user is not a lakehouse customer, and a customer id is not a user id.
    assert named_ids_not_in_records("How many events does user 57 have?", [customer]) == [
        "user 57"
    ]
    assert named_ids_not_in_records("What did web customer 57 buy?", [customer]) == [
        "web customer 57"
    ]


def test_versions_and_identifiers_count_as_terms_of_the_record() -> None:
    assert named_ids_not_in_records("When was v008 promoted?", [REGISTRY_V007]) == ["v008"]
    assert named_ids_not_in_records("baseline of v007", [REGISTRY_V007]) == []
    assert named_ids_not_in_records("Who added sku_009?", [SAMPLE_EVENT]) == []
    assert named_ids_not_in_records("Who added sku_010?", [SAMPLE_EVENT]) == ["sku_010"]


def test_one_kept_record_per_id_is_enough_and_a_question_without_ids_is_never_refused() -> None:
    question = "Does user 42 have features and is user 22246 anomalous?"

    assert named_ids_not_in_records(question, [USER_42, PREDICTION_USER_22246]) == []
    assert named_ids_not_in_records(question, [USER_42]) == ["user 22246"]
    assert named_ids_not_in_records("Which model is in production?", []) == []


def test_the_list_of_missing_ids_is_capped() -> None:
    question = " ".join(f"user {number}" for number in range(1, 20))

    assert len(named_ids_not_in_records(question, [USER_42])) == MAX_NAMED_IDS_NOT_FOUND


def record(number: int, text: str) -> dict[str, Any]:
    return {
        "document_id": f"chunk_{number:03d}",
        "text": text,
        "score": 0.9,
        "query_term_coverage": 1.0,
        "metadata": {"source_project": "project1", "source_record_id": f"rec_{number:03d}"},
    }


def runner_for(records: list[dict[str, Any]]) -> Any:
    def fake_runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0, stdout=json.dumps(build_search_output(payloads=records)), stderr=""
        )

    return fake_runner


def answer(tmp_path: Path, records: list[dict[str, Any]], query: str) -> AnswerResponse:
    return answer_with_local_index(
        request=AnswerRequest(query=query, include_evidence=True),
        context=CONTEXT,
        index_path=tmp_path / "no_index",
        command_runner=runner_for(records),
    )


def test_a_named_id_in_no_kept_record_is_refused_before_the_provider(tmp_path: Path) -> None:
    response = answer(tmp_path, [record(1, USER_299)], "What features does user 3 have?")

    assert response.answer_status == "insufficient_evidence"
    assert response.answer_metadata["reason"] == NAMED_ENTITY_NOT_FOUND_REASON
    assert response.answer_metadata["named_ids_not_found"] == ["user 3"]
    assert response.answer_metadata["provider_called"] is False
    assert response.answer_metadata["relevance_gate"]["usable"] == 1
    assert (response.provider_name, response.results, response.evidence_count) == (None, [], 0)


def test_a_named_id_that_a_kept_record_holds_is_answered(tmp_path: Path) -> None:
    response = answer(tmp_path, [record(1, USER_299), record(2, USER_42)], "user 42 purchases")

    assert response.answer_status == "ok"
    assert "named_ids_not_found" not in response.answer_metadata


def test_a_floor_refusal_keeps_its_reason_when_the_question_names_an_id(tmp_path: Path) -> None:
    below_floor = [{**record(1, USER_299), "query_term_coverage": 0.1}]
    response = answer(tmp_path, below_floor, "What features does user 3 have?")

    assert response.answer_metadata["reason"] == "below_relevance_floor"
    assert "named_ids_not_found" not in response.answer_metadata


def test_the_reason_is_a_metric_label_and_the_page_names_the_ids() -> None:
    match = re.search(
        r"function renderNoRecordWords\(metadata\) \{.*?\n  \}\n", CONSOLE_JS, re.DOTALL
    )
    assert match is not None
    body = match.group()

    assert NAMED_ENTITY_NOT_FOUND_REASON in ANSWER_REFUSAL_REASONS
    assert 'metadata.reason === "named_entity_not_found"' in body
    assert "Array.isArray(metadata.named_ids_not_found)" in body
    assert 'No record found for ${namedIds.join(", ")}.' in body


@pytest.mark.parametrize(
    "form",
    [
        "customer id 383212",
        "customer ID: 383212",
        "customer_id=383212",
        "customer-id 383212",
        "customer number 383212",
        "customer no. 383212",
        "the customer with id 383212",
        "the customer with the ID 383212",
        "a customer whose id is 383212",
        "customer #383212",
        "customer: 383212",
        "customer-383212",
        "customer (id 383212)",
        "customer (383212)",
        "customer 0383212",
        "customer 383,212",
        "customer 3,83,212",
    ],
)
def test_an_id_is_seen_in_every_usual_way_to_write_it(form: str) -> None:
    question = f"What is the lifetime value of {form}?"
    other = "customer value record 1021. Customer id: 1021. Lifetime value: INR 0.00."
    own = "customer value record 383212. Customer id: 383212. Lifetime value: INR 5839.65."

    assert [named.label for named in named_ids(question)] == ["customer 383212"]
    assert named_ids_not_in_records(question, [other]) == ["customer 383212"]
    assert named_ids_not_in_records(question, [own, other]) == []


def test_a_number_longer_than_any_id_is_still_a_named_id() -> None:
    assert [named.label for named in named_ids("customer 1234567890123")] == [
        "customer 1234567890123"
    ]


@pytest.mark.parametrize(
    ("question", "labels"),
    [
        ("customers 11 and 383212", ["customer 11", "customer 383212"]),
        ("users 11, 57 and 42", ["user 11", "user 57", "user 42"]),
        ("campaigns 10, 30, or 18?", ["campaign 10", "campaign 30", "campaign 18"]),
        ("customer ids 11 & 12", ["customer 11", "customer 12"]),
        ("users 11 and 57, products 5 and 8", ["user 11", "user 57", "product 5", "product 8"]),
        # Not ids: other things, dates, decimals and shares after the list.
        ("users 11 and 5 products", ["user 11"]),
        ("users 11, 2026-11-29", ["user 11"]),
        ("users 11 and 12.5", ["user 11"]),
        ("users 11 and 20% off", ["user 11"]),
        # A singular names one number.
        ("user 11 and 3 sessions", ["user 11"]),
        ("Show users with 5 orders", []),
        ("top products: 5", []),
        ("How many customers have an id?", []),
    ],
)
def test_the_ids_of_a_list_and_what_is_not_an_id(question: str, labels: list[str]) -> None:
    assert [named.label for named in named_ids(question)] == labels


def test_an_id_written_with_an_id_word_is_refused_before_the_provider(tmp_path: Path) -> None:
    response = answer(tmp_path, [record(1, USER_299)], "What features does user id 3 have?")

    assert response.answer_status == "insufficient_evidence"
    assert response.answer_metadata["reason"] == NAMED_ENTITY_NOT_FOUND_REASON
    assert response.answer_metadata["named_ids_not_found"] == ["user 3"]
    assert response.answer_metadata["provider_called"] is False
