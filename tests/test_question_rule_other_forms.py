"""Tests for the later try of the question rule: the other forms of a word.

It applies only to a question word that is in no record, after its base forms
and before the filler step. The corpora are made up.
"""

from __future__ import annotations

import pytest

from project5_ai.api.relevance import DEFAULT_MIN_QUERY_TERM_COVERAGE
from project5_ai.retrieval.coverage import (
    QUESTION_FILLER_WORDS,
    QUESTION_IRREGULAR_FORMS,
    CorpusTermStatistics,
    derived_form_candidates,
    text_terms,
)
from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

FLOOR = DEFAULT_MIN_QUERY_TERM_COVERAGE

USER = (
    "User feature record {number} from user_features. User id: {number}. "
    "Purchase count: 1. Average engagement score: 20.5. Total spend: 0.0."
)
PREDICTION = (
    "Prediction record p_{number:03d} from prediction_outputs. Entity type: {entity}. "
    "Anomaly flag: true."
)
MODEL_ROLLED_BACK = (
    "Model registry record isolation_forest:v005 from model_metadata. "
    "Model isolation_forest version v005. Status: rolled_back."
)
DRIFT_CAMPAIGN_BUDGET = (
    "Observability event drift_001 from drift_validation_rollback. Event type: drift. "
    "Subject: campaign_budget. Entity type: campaign."
)
CORPUS = (
    *[USER.format(number=number) for number in range(40, 60)],
    *[PREDICTION.format(number=number, entity="funnel_day") for number in range(1, 5)],
    *[PREDICTION.format(number=number, entity="campaign") for number in range(5, 15)],
    MODEL_ROLLED_BACK,
    DRIFT_CAMPAIGN_BUDGET,
)


@pytest.fixture(scope="module")
def statistics() -> CorpusTermStatistics:
    return CorpusTermStatistics.from_texts(CORPUS)


def best(statistics: CorpusTermStatistics, question: str) -> float:
    terms = statistics.question_term_pair(question)
    return max(statistics.guarded_coverage(question=terms, text=text) for text in CORPUS)


@pytest.mark.parametrize(
    ("word", "candidates"),
    [
        ("spent", ("spend",)),
        ("made", ("make",)),
        ("engaged", ("engagement", "engagment", "engageing", "engaging")),
        ("rolled", ("rollement", "rollment", "rolment", "rolleing", "rolling", "roling")),
        ("training", ("trainment", "trainement", "training", "traineing")),
        ("model", ()),
        ("spent2", ()),
        ("zz_spent", ()),
    ],
)
def test_the_other_form_candidates_and_their_order(word: str, candidates: tuple[str, ...]) -> None:
    assert derived_form_candidates(word) == candidates


def test_the_irregular_forms_are_whole_words_of_three_letters_or_more() -> None:
    assert len(QUESTION_IRREGULAR_FORMS) == 16
    for past, verb in QUESTION_IRREGULAR_FORMS.items():
        assert past.isalpha() and verb.isalpha()
        assert len(past) >= 3 and len(verb) >= 3
        assert past not in QUERY_STOPWORDS


def test_an_irregular_past_form_meets_its_verb(statistics: CorpusTermStatistics) -> None:
    assert statistics.is_in_index("spent") is False
    assert statistics.question_terms("spent") == ("spend",)
    assert statistics.plural_question_terms("spent") == ("spent",)
    assert statistics.words_in_no_record("How much has user 42 spent?") == ("much",)


def test_a_base_form_with_ment_meets_the_record_word(statistics: CorpusTermStatistics) -> None:
    assert statistics.is_in_index("engaged") is False
    assert statistics.question_terms("engaged") == ("engagement",)
    assert statistics.words_in_no_record("How engaged is user 42?") == ()


def test_another_form_that_no_record_holds_is_not_used(statistics: CorpusTermStatistics) -> None:
    assert statistics.question_terms("sold") == ("sold",)
    assert statistics.question_terms("jumped") == ("jumped",)
    assert statistics.words_in_no_record("sold jumped") == ("sold", "jumped")


def test_made_meets_make_when_a_record_holds_it_and_is_dropped_otherwise() -> None:
    with_make = CorpusTermStatistics.from_texts(("Make a batch report.", "Batch run: run_001."))
    without_make = CorpusTermStatistics.from_texts(("Batch run: run_001.",))

    assert "made" in QUESTION_FILLER_WORDS
    assert with_make.question_terms("batch made") == ("batch", "make")
    assert without_make.question_terms("batch made") == ("batch",)


def test_neighbouring_words_meet_the_joined_name_the_index_holds(
    statistics: CorpusTermStatistics,
) -> None:
    assert statistics.is_in_index("rolled_back") is True
    assert statistics.is_in_index("funnel_day") is True
    assert statistics.question_terms("rolled back") == ("rolled_back",)
    assert statistics.question_terms("funnel days") == ("funnel_day",)
    assert statistics.question_terms("Did the campaign budget drift?") == (
        "campaign_budget",
        "drift",
    )
    assert statistics.words_in_no_record("Were any funnel days flagged?") == ()
    assert best(statistics, "Were any funnel days flagged?") >= FLOOR
    # words that form no name the index holds stay as they are
    assert statistics.question_terms("purchase count") == ("purchase", "count")
    # the rule before the question rule is unchanged
    assert statistics.plural_question_terms("funnel days") == ("funnel", "day")


def test_the_record_side_is_unchanged_by_the_later_tries() -> None:
    terms = text_terms("Status: rolled_back. Entity type: funnel_day. It spent and engaged.")

    assert {"rolled_back", "funnel_day", "spent", "engaged"} <= terms
    assert terms.isdisjoint({"rolled", "back", "funnel", "day", "spend", "engagement"})
