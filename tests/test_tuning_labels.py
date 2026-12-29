"""Tests for the tuning labels: a label accepts the records that answer its
question, and no record that only shares an ID or has another status."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from project5_ai.evaluation.labelled import LabelledCase, load_labelled_cases

LABELLED = Path(__file__).resolve().parents[1] / "evaluation/datasets/labelled"


def tuning_cases() -> dict[str, LabelledCase]:
    return {
        case.case_id: case
        for path in sorted(LABELLED.glob("*.jsonl"))
        for case in load_labelled_cases(path)
    }


def record(entity: str, record_id: str, text: str = "") -> dict[str, Any]:
    return {
        "metadata": {"source_entity": entity, "source_record_id": record_id},
        "text": text,
    }


@pytest.mark.parametrize("user_id", ["57", "66", "77"])
@pytest.mark.parametrize("question", ["spend", "events"])
def test_a_user_case_accepts_the_user_and_nothing_else_with_the_same_id(
    user_id: str, question: str
) -> None:
    case = tuning_cases()[f"USR-{user_id}-{question}"]

    assert case.matches(record("user_features", user_id))
    assert not case.matches(record("mart_customer_360", user_id))
    assert not case.matches(record("mart_product_sales", user_id))
    assert not case.matches(record("user_features", "11"))


def test_the_archived_models_are_recognised_by_their_status() -> None:
    case = tuning_cases()["INF-ON3"]

    for version in ("v002", "v007", "v099"):
        text = f"Model isolation_forest version {version}. Status: archived. Active: false."
        assert case.matches(record("model_metadata", f"isolation_forest:{version}", text))

    for status in ("retired", "rolled_back", "production"):
        text = f"Model isolation_forest version v001. Status: {status}. Active: false."
        assert not case.matches(record("model_metadata", "isolation_forest:v001", text))


def test_a_label_with_a_bare_number_as_record_id_names_its_entity() -> None:
    # Records of different sources share plain numbers: user 57, customer 57.
    for case in tuning_cases().values():
        for matcher in case.expected:
            if matcher.source_record_id is not None and matcher.source_record_id.isdigit():
                assert matcher.source_entity is not None, case.case_id
