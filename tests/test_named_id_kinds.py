"""Tests for the kind of record a named id is asked about (project5_ai.api.named_ids).

"Is user 42 anomalous?" asks about a prediction of user 42. User 42 has a
feature record and no prediction, so nothing may be said: the id is listed as
missing, with the kind. A question that uses no kind word is judged as before.
"""

from __future__ import annotations

import pytest

from project5_ai.api.named_ids import (
    KIND_DRIFT,
    KIND_FEATURES,
    KIND_PREDICTION,
    kinds_asked_for,
    named_ids,
    named_ids_not_in_records,
    record_is_of_kind,
)

USER_42 = (
    "Real-time-personalization-pipeline user feature record 42 from user_features. "
    "User id: 42. Event count: 7."
)
PREDICTION_USER_22246 = (
    "ML-Pipeline-Anomaly-Detection prediction record 00000fd0 from prediction_outputs. "
    "Model isolation_forest version v008. Entity type: user. Entity id: 22246. Label: anomaly."
)
PREDICTION_USER_11 = PREDICTION_USER_22246.replace("22246", "11")
USER_11 = USER_42.replace("42", "11")
REGISTRY_V006 = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v006 from "
    "model_metadata. Model isolation_forest version v006. Status: archived."
)
DRIFT_V008 = (
    "ML-Pipeline-Anomaly-Detection observability event d1 from drift_validation_rollback. "
    "Event type: drift. Model isolation_forest version v008. Status: normal."
)
CUSTOMER_57 = (
    "Batch-Lakehouse-Marketing-Analytics customer value record 57 from mart_customer_360. "
    "Customer id: 57. Lifetime value: INR 5120.00."
)


def kinds(question: str) -> dict[str, tuple[str, ...]]:
    return {named.label: kinds_asked_for(question, named) for named in named_ids(question)}


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Is user 42 anomalous?", {"user 42": (KIND_PREDICTION,)}),
        ("Was customer 100311 flagged?", {"customer 100311": (KIND_PREDICTION,)}),
        ("What features does user 22246 have?", {"user 22246": (KIND_FEATURES,)}),
        ("Is there drift for v006?", {"v006": (KIND_DRIFT,)}),
        ("How engaged is user 42?", {"user 42": ()}),
        ("What is the baseline anomaly rate of v007?", {"v007": ()}),
        ("Did the features of v008 change?", {"v008": ()}),
        ("Who added sku_009 to an anomalous cart?", {"sku_009": ()}),
        (
            "What are the features of the anomalous user 57?",
            {"user 57": (KIND_PREDICTION, KIND_FEATURES)},
        ),
    ],
)
def test_the_kind_a_question_asks_for(question: str, expected: dict[str, tuple[str, ...]]) -> None:
    assert kinds(question) == expected


def test_a_kind_word_belongs_to_the_ids_of_its_own_part_of_the_question() -> None:
    assert kinds("Does user 42 have features and is user 22246 anomalous?") == {
        "user 42": (KIND_FEATURES,),
        "user 22246": (KIND_PREDICTION,),
    }
    # a part without an id gives its kind words to the ids of the part before it
    assert kinds("Does user 11 have features and an anomalous prediction?") == {
        "user 11": (KIND_PREDICTION, KIND_FEATURES),
    }
    # at the start of a question, to the ids of the part after it
    assert kinds("Anomalous, flagged: user 5") == {"user 5": (KIND_PREDICTION,)}


def test_how_a_record_shows_its_kind() -> None:
    assert record_is_of_kind(KIND_PREDICTION, PREDICTION_USER_22246) is True
    assert record_is_of_kind(KIND_PREDICTION, USER_42) is False
    assert record_is_of_kind(KIND_FEATURES, USER_42) is True
    assert record_is_of_kind(KIND_FEATURES, CUSTOMER_57) is False
    assert record_is_of_kind(KIND_DRIFT, DRIFT_V008) is True
    assert record_is_of_kind(KIND_DRIFT, REGISTRY_V006) is False


def test_an_id_held_only_by_a_record_of_another_kind_is_missing_with_its_kind() -> None:
    assert named_ids_not_in_records("Is user 42 anomalous?", [USER_42]) == [
        "user 42 (prediction)"
    ]
    assert named_ids_not_in_records(
        "What features does user 22246 have?", [PREDICTION_USER_22246]
    ) == ["user 22246 (features)"]
    assert named_ids_not_in_records("Is there drift for v006?", [REGISTRY_V006]) == [
        "v006 (drift)"
    ]
    # no record holds the id at all: the label is the plain one, as before
    assert named_ids_not_in_records("Is user 3 anomalous?", [USER_42]) == ["user 3"]


def test_a_record_of_the_asked_kind_is_enough() -> None:
    assert named_ids_not_in_records("Is user 22246 anomalous?", [PREDICTION_USER_22246]) == []
    assert named_ids_not_in_records("Is there drift for v008?", [DRIFT_V008]) == []
    assert named_ids_not_in_records("What features does user 42 have?", [USER_42]) == []
    both = "Does user 11 have features and an anomalous prediction?"
    assert named_ids_not_in_records(both, [USER_11, PREDICTION_USER_11]) == []
    assert named_ids_not_in_records(both, [USER_11]) == ["user 11 (prediction)"]
    assert named_ids_not_in_records(both, [PREDICTION_USER_11]) == ["user 11 (features)"]


def test_a_question_without_a_kind_word_is_judged_as_before() -> None:
    assert named_ids_not_in_records("How engaged is user 42?", [USER_42]) == []
    assert named_ids_not_in_records("What did customer 57 spend?", [CUSTOMER_57]) == []
    assert named_ids_not_in_records("Which model is in production?", []) == []


def test_a_kind_word_belongs_to_every_id_of_a_list() -> None:
    assert kinds("Are users 11, 42 and 57 anomalous?") == {
        "user 11": ("prediction",),
        "user 42": ("prediction",),
        "user 57": ("prediction",),
    }
    assert kinds("Do users 11 and 57 have features and is user id 42 anomalous?") == {
        "user 11": ("features",),
        "user 57": ("features",),
        "user 42": ("prediction",),
    }
