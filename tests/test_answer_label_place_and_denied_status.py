"""Tests for two ways the grounding validator misread a sentence.

A label written behind the full stop was counted for the next sentence, and a
sentence that denies the status of its record was accepted because it holds
the status word.
"""

from __future__ import annotations

import pytest

from project5_ai.llm.answer_validation import (
    labels_before_the_full_stop,
    validate_generated_answer,
)
from project5_ai.llm.prompts import RetrievedEvidenceForPrompt


def record(label: str, version: str, status: str, approved: str) -> RetrievedEvidenceForPrompt:
    return RetrievedEvidenceForPrompt(
        document_id=f"chunk_{version}",
        text=(
            f"ML-Pipeline-Anomaly-Detection model registry record isolation_forest:{version} from "
            f"model_metadata. Model isolation_forest version {version}. Status: {status}. "
            f"Approved for production: {approved}."
        ),
        citation=label,
        metadata={"source_entity": "model_metadata", "source_record_id": version},
    )


EVIDENCE = (record("[1]", "v003", "retired", "false"), record("[2]", "v008", "production", "true"))


def reasons(answer: str) -> tuple[str, ...]:
    return validate_generated_answer(answer=answer, evidence=EVIDENCE).unsupported_reasons


@pytest.mark.parametrize(
    "answer",
    [
        "v003 is retired. [1] v008 is in production. [2]",
        "v003 is retired.[1] v008 is in production.[2]",
        "v003 is retired [1]. v008 is in production [2].",
        "v003 is retired. [1]\nv008 is in production. [2]",
        "[1] shows that v003 is retired. [2] shows that v008 is in production.",
        "v003 was replaced. It is retired. [1] The model v008 is in production. [2]",
    ],
)
def test_a_true_answer_passes_wherever_its_labels_stand(answer: str) -> None:
    assert reasons(answer) == ()


@pytest.mark.parametrize(
    "answer",
    [
        "v003 is in production. [1] v008 is retired. [2]",
        "v003 is in production.[1] v008 is retired.[2]",
        "v008 is retired. [1] v003 is in production. [2]",
        "v008 is retired.[1] v003 is in production.[2]",
        "v003 is in production [1]. v008 is retired [2].",
    ],
)
def test_a_swapped_answer_is_rejected_wherever_its_labels_stand(answer: str) -> None:
    assert reasons(answer)


def test_only_a_label_with_another_behind_it_is_moved() -> None:
    assert labels_before_the_full_stop("A is 1. [1] B is 2. [2]") == "A is 1 [1]. B is 2. [2]"
    assert labels_before_the_full_stop("A is 1.[1][3] B is 2.[2]") == "A is 1 [1][3]. B is 2.[2]"
    for unchanged in (
        "A is 1. [1]",
        "A is 1. [1] B is 2.",
        "A is 1 [1]. [2] says B is 2 [2].",
        "A is so. [1] shows A. [2] shows B.",
        "The rate is 0.0507 [1]. B is 2 [2].",
    ):
        assert labels_before_the_full_stop(unchanged) == unchanged


@pytest.mark.parametrize(
    ("answer", "label"),
    [
        ("v003 is not retired [1].", "[1]"),
        ("v003 isn't retired [1].", "[1]"),
        ("v008 is not in production [2].", "[2]"),
        ("v008 is no longer in production [2].", "[2]"),
        ("v008 was never in production [2].", "[2]"),
    ],
)
def test_a_sentence_that_denies_the_status_of_its_record_is_rejected(
    answer: str, label: str
) -> None:
    assert reasons(answer) == (f"unsupported_polarity:{label}",)


@pytest.mark.parametrize(
    "answer",
    [
        "v003 is retired [1].",
        "v003 is not approved for production [1].",
        "v003 is not active but retired [1].",
        "v003 is not active, retired since long [1].",
        "v008 is in production and not a test [2].",
    ],
)
def test_a_negation_of_something_else_does_not_deny_the_status(answer: str) -> None:
    assert reasons(answer) == ()


def test_a_denied_status_the_record_does_not_have_stays_an_unsupported_status() -> None:
    assert reasons("v008 is not retired [2].") == ("unsupported_status:[2]",)
