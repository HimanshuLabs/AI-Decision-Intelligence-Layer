"""Tests for the questions the kept records cannot answer (not_answerable_from_records).

The record texts have the form of the generated documents. The rules read only
the question and the kept records' text.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.answer_service import answer_with_local_index
from project5_ai.api.answerability import NOT_ANSWERABLE_REASON, not_answerable_kind
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.metrics import ANSWER_REFUSAL_REASONS
from project5_ai.api.schemas import AnswerRequest
from project5_ai.api.search_service import SearchCommandResult
from project5_ai.retrieval.search_protocol import build_search_output

CONSOLE_JS = Path("src/project5_ai/api/static/console.js").read_text(encoding="utf-8")

REGISTRY_V008 = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v008 from "
    "model_metadata. Model isolation_forest version v008. Status: production. "
    "Approved for production: true."
)
ROLLBACK = (
    "ML-Pipeline-Anomaly-Detection observability event r1 from drift_validation_rollback. "
    "Event type: rollback. Rollback from model version v005 to model version v004. "
    "Status: applied. Triggered by: stage15d."
)
SAMPLE_EVENT = (
    "Real-time-personalization-pipeline streaming event record evt_sample_002 from "
    "events_sample. User user_002 performed event add_to_cart for product sku_009."
)
USER_42 = (
    "Real-time-personalization-pipeline user feature record 42 from user_features. "
    "Domain tag: feature_store. User id: 42. Product view count: 4."
)
PREDICTION = (
    "ML-Pipeline-Anomaly-Detection prediction record p1 from prediction_outputs. "
    "Model isolation_forest version v008. Entity type: user. Entity id: 22246. "
    "Anomaly flag: true. Prediction label: anomaly."
)
CAMPAIGN_PREDICTION = (
    "ML-Pipeline-Anomaly-Detection prediction record p2 from prediction_outputs. "
    "Model isolation_forest version v008. Entity type: campaign. Entity id: 30. "
    "Prediction label: anomaly."
)
CLICKS_RANKING = (
    "Batch-Lakehouse-Marketing-Analytics KPI summary campaign_clicks: campaigns by clicks. "
    "In order of clicks, top first. Rank 1: campaign 39, clicks 8188426."
)


@pytest.mark.parametrize(
    ("question", "texts", "kind"),
    [
        ("Who approved v008 for production?", [REGISTRY_V008], "who"),
        ("Who triggered the rollback?", [ROLLBACK], None),
        ("Who added sku_009 to the cart?", [SAMPLE_EVENT], None),
        ("Show me a user that is not anomalous.", [PREDICTION], "negated_status"),
        ("Show me a non-anomalous user.", [PREDICTION], "negated_status"),
        ("Show me a user that is not anomalous.", [PREDICTION, REGISTRY_V008], None),
        ("Is user 22246 anomalous?", [PREDICTION], None),
        ("Do anomalous users spend more than normal users?", [PREDICTION], "comparison"),
        ("Is v008 better than v007?", [REGISTRY_V008], "comparison"),
        ("v008 compared to v007", [REGISTRY_V008], "comparison"),
        ("Which product did user 42 view?", [USER_42], "which_product"),
        ("Which products are recommended to user 42?", [USER_42], "which_product"),
        ("Which product did user_002 interact with?", [SAMPLE_EVENT], None),
        ("Which campaigns were flagged as anomalies?", [CAMPAIGN_PREDICTION], None),
        ("Which campaign had the most clicks?", [CLICKS_RANKING], None),
        ("Which product category brings the most revenue?", [USER_42], None),
        ("Which users had anomalous predictions?", [PREDICTION], None),
        ("What is the status of v008?", [REGISTRY_V008], None),
        ("Who approved v008 for production?", [], None),
    ],
)
def test_the_kind_of_question_the_records_cannot_answer(
    question: str, texts: list[str], kind: str | None
) -> None:
    assert not_answerable_kind(question, texts) == kind


def runner_for(texts: list[str]) -> Any:
    payloads = [
        {
            "document_id": f"chunk_{number:03d}",
            "text": text,
            "score": 0.9,
            "query_term_coverage": 1.0,
            "metadata": {"source_project": "project4", "source_record_id": f"rec_{number:03d}"},
        }
        for number, text in enumerate(texts, start=1)
    ]

    def runner(command: list[str], timeout_seconds: float) -> SearchCommandResult:
        return SearchCommandResult(
            returncode=0, stdout=json.dumps(build_search_output(payloads=payloads)), stderr=""
        )

    return runner


def test_a_question_the_records_cannot_answer_is_refused_before_the_provider(
    tmp_path: Path,
) -> None:
    response = answer_with_local_index(
        request=AnswerRequest(query="Who approved v008 for production?", include_evidence=True),
        context=ApiRequestContext(request_id="req_who", trace_id="trace_who"),
        index_path=tmp_path / "no_index",
        command_runner=runner_for([REGISTRY_V008]),
    )

    assert response.answer_status == "insufficient_evidence"
    assert response.answer_metadata["reason"] == NOT_ANSWERABLE_REASON
    assert response.answer_metadata["not_answerable"] == "who"
    assert response.answer_metadata["provider_called"] is False
    assert (response.results, response.evidence_count) == ([], 0)


def test_a_question_the_records_answer_is_answered_as_before(tmp_path: Path) -> None:
    response = answer_with_local_index(
        request=AnswerRequest(query="Who triggered the rollback?"),
        context=ApiRequestContext(request_id="req_who_ok", trace_id="trace_who_ok"),
        index_path=tmp_path / "no_index",
        command_runner=runner_for([ROLLBACK]),
    )

    assert response.answer_status == "ok"
    assert "not_answerable" not in response.answer_metadata


def test_the_reason_is_a_refusal_metric_label_and_the_page_explains_it() -> None:
    assert NOT_ANSWERABLE_REASON in ANSWER_REFUSAL_REASONS
    assert 'reason === "not_answerable_from_records"' in CONSOLE_JS
    for kind in ("who:", "negated_status:", "comparison:"):
        assert kind in CONSOLE_JS
