"""Tests for two word forms the grounding validator reads in an answer.

A counting number word is read as its digit, and the spaced form of a status
that the record writes with underscores is read as that status. Both are read
on the answer side only, and both must then be in the cited record as before.
"""

from __future__ import annotations

import pytest

from project5_ai.llm.answer_validation import validate_generated_answer
from project5_ai.llm.prompts import RetrievedEvidenceForPrompt

USER_42_TEXT = (
    "Real-time-personalization-pipeline user feature record 42 from user_features. "
    "Domain tag: feature_store. User id: 42. Total events: 15. Page view count: 3. "
    "Purchase count: 1. Search count: 0. Session count: 2."
)
V005_TEXT = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v005 from "
    "model_metadata. Domain tag: ml_model_registry. Model isolation_forest version v005. "
    "Algorithm: IsolationForest. Status: rolled_back. Active: false."
)
V004_TEXT = V005_TEXT.replace("v005", "v004").replace("rolled_back", "production")


def record(text: str, label: str, record_id: str, entity: str) -> RetrievedEvidenceForPrompt:
    return RetrievedEvidenceForPrompt(
        document_id=f"chunk_{entity}_{record_id}_0000",
        text=text,
        citation=label,
        score=0.5,
        metadata={
            "source_project": "project1" if entity == "user_features" else "project4",
            "source_entity": entity,
            "source_record_id": record_id,
        },
    )


USER_42 = record(USER_42_TEXT, "[1]", "42", "user_features")
V005 = record(V005_TEXT, "[1]", "isolation_forest:v005", "model_metadata")
V004 = record(V004_TEXT, "[1]", "isolation_forest:v004", "model_metadata")


def test_a_counting_number_word_is_read_as_its_digit() -> None:
    word = validate_generated_answer(answer="The user has two sessions. [1]", evidence=[USER_42])
    digit = validate_generated_answer(answer="The user has 2 sessions. [1]", evidence=[USER_42])

    assert word.is_supported is True
    assert word.unsupported_reasons == digit.unsupported_reasons == ()


def test_a_number_word_that_the_record_does_not_hold_is_refused_like_its_digit() -> None:
    word = validate_generated_answer(
        answer="The user has made seven purchases. [1]", evidence=[USER_42]
    )
    digit = validate_generated_answer(
        answer="The user has made 7 purchases. [1]", evidence=[USER_42]
    )

    assert word.is_supported is False
    assert "unsupported_number:[1]" in word.unsupported_reasons
    assert word.unsupported_reasons == digit.unsupported_reasons


def test_the_number_of_the_stored_source_value_still_ties_nothing_to_a_record() -> None:
    # 1 is the digit of the stored source value of this record, so it is supported
    # and not specific, as a word and as a digit: the answer names nothing else
    word = validate_generated_answer(
        answer="The user has made one purchase. [1]", evidence=[USER_42]
    )
    digit = validate_generated_answer(
        answer="The user has made 1 purchase. [1]", evidence=[USER_42]
    )

    assert word.unsupported_reasons == digit.unsupported_reasons == ("no_specific_support:[1]",)
    named = validate_generated_answer(
        answer="User 42 has made one purchase. [1]", evidence=[USER_42]
    )
    assert named.is_supported is True


@pytest.mark.parametrize(
    "answer",
    [
        "There is at least one user in the record. [1]",
        "It is the one record of the user. [1]",
        "This is one of the records. [1]",
        "No one else is named. [1]",
    ],
)
def test_one_as_a_pronoun_or_a_vague_amount_is_not_read_as_a_number(answer: str) -> None:
    # nothing in these sentences ties the answer to the record, exactly as before
    result = validate_generated_answer(answer=answer, evidence=[USER_42])

    assert result.unsupported_reasons == ("no_specific_support:[1]",)


def test_the_spaced_form_of_an_underscore_status_is_read_as_that_status() -> None:
    result = validate_generated_answer(
        answer="The model was rolled back. [1]", evidence=[V005]
    )

    assert result.is_supported is True
    assert "rolled_back" in result.matched_evidence_markers


def test_a_spaced_status_must_be_in_the_record_it_cites() -> None:
    both = [V005, record(V004_TEXT, "[2]", "isolation_forest:v004", "model_metadata")]
    result = validate_generated_answer(answer="The model was rolled back. [2]", evidence=both)

    assert result.is_supported is False
    assert "unsupported_identifier:[2]" in result.unsupported_reasons


def test_words_that_form_no_status_of_the_evidence_are_left_alone() -> None:
    # v004 is in production: "rolled back" is in no cited record, so nothing is joined
    result = validate_generated_answer(
        answer="The model was rolled back. [1]", evidence=[V004]
    )

    assert result.is_supported is False
    assert result.unsupported_reasons == ("no_specific_support:[1]",)
