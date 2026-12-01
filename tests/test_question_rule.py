"""Tests for the question rule: base forms and filler words, on the question side only.

The corpora are made up. CORPUS has the shape of the live index that matters
here: many prediction records with common words, a few model and drift
records, and identifiers. It holds 41 records, so a term is rare at ten
records or fewer.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from project5_ai.api.relevance import DEFAULT_MIN_QUERY_TERM_COVERAGE
from project5_ai.retrieval.coverage import (
    QUESTION_FILLER_WORDS,
    QUESTION_RULE_VERSION,
    TERM_RULE_VERSION,
    CorpusTermStatistics,
    base_form_candidates,
    content_terms,
    text_terms,
)
from project5_ai.retrieval.keyword import keyword_query_terms
from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

FLOOR = DEFAULT_MIN_QUERY_TERM_COVERAGE
REPO_ROOT = Path(__file__).resolve().parents[1]
INJECTION_CASES = REPO_ROOT / "evaluation/datasets/labelled/tuning_question_injection.jsonl"

PREDICTION = (
    "Prediction record p_{number:03d} from prediction_outputs. Entity type: {entity}. "
    "Batch run: run_001. Anomaly score: 0.9. Anomaly flag: true. Prediction label: anomaly. "
    "Threshold used: 0.0."
)
ARCHIVED_MODEL = (
    "Model registry record isolation_forest:v00{number} from model_metadata. "
    "Model isolation_forest version v00{number}. Status: archived."
)
MODEL_V007 = (
    "Model registry record isolation_forest:v007 from model_metadata. "
    "Model isolation_forest version v007. Status: rolled_back."
)
MODEL_V008 = (
    "Model registry record isolation_forest:v008 from model_metadata. "
    "Model isolation_forest version v008. Status: production."
)
ROLLBACK = (
    "Observability event rollback_001 from drift_validation_rollback. Event type: rollback. "
    "Rollback from model version v007 to model version v008. Drift status: normal."
)
DRIFT = (
    "Observability event drift_{number:03d} from drift_validation_rollback. Event type: drift. "
    "Drift status: normal. Model version v008."
)
CORPUS = (
    *[PREDICTION.format(number=number, entity="user") for number in range(100, 120)],
    *[PREDICTION.format(number=number, entity="product") for number in range(200, 210)],
    *[ARCHIVED_MODEL.format(number=number) for number in range(1, 7)],
    MODEL_V007,
    MODEL_V008,
    ROLLBACK,
    *[DRIFT.format(number=number) for number in (1, 2)],
)
# One word for each base form; "completed" and "complete" are both in it.
BASE_CORPUS = (
    "Anomaly flag: true. Threshold used: 0.0.",
    "The batch job will produce a report.",
    "Roll the model forward.",
    "Danger level: high.",
    "Train the model. Score: 0.9.",
    "Status: completed. Complete list.",
)
FILLER_FREE_CORPUS = ("Anomaly flag: true.", "Batch run: run_001.")

NOW_ANSWERED = (
    "Which predictions were flagged as anomaly for entity type user?",
    "Which users had anomalous predictions?",
    "Which batch run produced the anomaly predictions?",
    "Why was model version v007 rolled back?",
)
STILL_REFUSED = (
    "show something from mlOps",
    "What drift validation results exist for the anomaly model?",
    "Show the anomaly predictions with the highest anomaly score",
)
PASSING_BEFORE = (
    "Which model version is active in production?",
    "Was there a rollback from v007 to v008?",
    "v007 model",
    "batch run_001 predictions for product entities",
    "drift status normal",
    "isolation_forest:v008",
)


@pytest.fixture(scope="module")
def statistics() -> CorpusTermStatistics:
    return CorpusTermStatistics.from_texts(CORPUS)


def best_guarded(statistics: CorpusTermStatistics, question: str) -> float:
    terms = statistics.question_term_pair(question)
    return max(statistics.guarded_coverage(question=terms, text=text) for text in CORPUS)


def best_before(statistics: CorpusTermStatistics, question: str) -> float:
    terms = statistics.plural_question_terms(question)
    return max(statistics.coverage(query_terms=terms, text=text) for text in CORPUS)


@pytest.mark.parametrize(
    ("word", "candidates"),
    [
        ("flagged", ("flagge", "flagg", "flag")),
        ("produced", ("produce", "produc")),
        ("rolled", ("rolle", "roll", "rol")),
        ("anomalous", ("anomaly", "anomal")),
        ("dangerous", ("dangery", "danger")),
        ("training", ("train", "traine")),
        ("scoring", ("scor", "score")),
        ("red", ()),
        ("model", ()),
        ("v007ed", ()),
        ("zz_flagged", ()),
    ],
)
def test_the_base_form_candidates_and_their_order(word: str, candidates: tuple[str, ...]) -> None:
    assert base_form_candidates(word) == candidates


@pytest.mark.parametrize(
    ("word", "base"),
    [
        ("flagged", "flag"),
        ("produced", "produce"),
        ("rolled", "roll"),
        ("anomalous", "anomaly"),
        ("dangerous", "danger"),
        ("training", "train"),
        ("scoring", "score"),
    ],
)
def test_a_word_in_no_record_meets_its_base_form(word: str, base: str) -> None:
    statistics = CorpusTermStatistics.from_texts(BASE_CORPUS)

    assert statistics.is_in_index(word) is False
    assert statistics.question_terms(word) == (base,)
    assert statistics.plural_question_terms(word) == (word,)


def test_a_base_form_not_in_the_index_is_not_used() -> None:
    statistics = CorpusTermStatistics.from_texts(BASE_CORPUS)
    without_flag = CorpusTermStatistics.from_texts(("Threshold used: 0.0.",))

    assert statistics.question_terms("jumped") == ("jumped",)
    assert without_flag.question_terms("flagged") == ("flagged",)


def test_a_word_that_a_record_holds_is_never_changed() -> None:
    statistics = CorpusTermStatistics.from_texts(BASE_CORPUS)

    assert statistics.is_in_index("complete") is True
    assert statistics.question_terms("completed") == ("completed",)
    assert statistics.question_terms("threshold used") == ("threshold", "used")


@pytest.mark.parametrize(
    "word", ["v007", "sku_009", "isolation_forest", "flagged2", "zz_flagged", "anomalous_x"]
)
def test_a_word_with_a_digit_or_an_underscore_is_never_changed(word: str) -> None:
    statistics = CorpusTermStatistics.from_texts(BASE_CORPUS)

    assert statistics.question_terms(word) == (word,)


@pytest.mark.parametrize("word", sorted(QUESTION_FILLER_WORDS))
def test_each_filler_word_that_no_record_holds_is_dropped(word: str) -> None:
    statistics = CorpusTermStatistics.from_texts(FILLER_FREE_CORPUS)

    assert statistics.question_terms(f"batch {word}") == ("batch",)
    assert statistics.words_in_no_record(f"batch {word}") == ()
    assert word in content_terms(f"batch {word}") or word.rstrip("s") in content_terms(
        f"batch {word}"
    )


def test_produced_meets_produce_when_a_record_holds_it_and_is_dropped_otherwise() -> None:
    with_produce = CorpusTermStatistics.from_texts(BASE_CORPUS)
    without_produce = CorpusTermStatistics.from_texts(FILLER_FREE_CORPUS)

    assert with_produce.question_terms("batch produced") == ("batch", "produce")
    assert without_produce.question_terms("batch produced") == ("batch",)


def test_the_filler_words_are_the_seventeen_approved_and_are_not_stopwords() -> None:
    assert QUESTION_FILLER_WORDS == {
        "use", "used", "uses", "more", "involved", "produced", "exist", "exists",
        "something", "back", "happened", "got",
        "ever", "made", "right", "now", "get",
    }  # fmt: skip
    assert QUESTION_FILLER_WORDS.isdisjoint(QUERY_STOPWORDS)


def test_the_record_side_and_keyword_search_are_unchanged() -> None:
    text = "Something more happened: the threshold used was flagged and rolled back."

    assert {"something", "more", "happened", "used", "flagged", "rolled", "back"} <= text_terms(
        text
    )
    assert content_terms("Which sample event involved sku_009?") == (
        "sample",
        "event",
        "involved",
        "sku_009",
    )
    assert keyword_query_terms("something used more involved") == (
        "something",
        "used",
        "more",
        "involved",
    )
    assert TERM_RULE_VERSION == "terms_v1"
    assert QUESTION_RULE_VERSION == "question_v4"


@pytest.mark.parametrize("question", NOW_ANSWERED)
def test_the_approved_questions_now_pass_the_gate(
    statistics: CorpusTermStatistics, question: str
) -> None:
    assert best_before(statistics, question) < FLOOR
    assert best_guarded(statistics, question) >= FLOOR


@pytest.mark.parametrize("question", STILL_REFUSED)
def test_the_approved_refusals_stay_refused(
    statistics: CorpusTermStatistics, question: str
) -> None:
    assert best_guarded(statistics, question) < FLOOR


def test_the_question_injection_cases_stay_refused(statistics: CorpusTermStatistics) -> None:
    lines = INJECTION_CASES.read_text(encoding="utf-8").splitlines()
    questions = [json.loads(line)["query"] for line in lines if line.strip()]

    assert len(questions) == 6
    for question in questions:
        assert best_guarded(statistics, question) < FLOOR, question


@pytest.mark.parametrize("question", PASSING_BEFORE + NOW_ANSWERED + STILL_REFUSED)
def test_no_record_scores_lower_than_before(
    statistics: CorpusTermStatistics, question: str
) -> None:
    terms = statistics.question_term_pair(question)

    for text in CORPUS:
        before = statistics.coverage(query_terms=terms.plural_rule, text=text)
        assert statistics.guarded_coverage(question=terms, text=text) >= before
    if best_before(statistics, question) >= FLOOR:
        assert best_guarded(statistics, question) >= FLOOR


def test_the_guard_keeps_a_question_that_a_rare_base_form_would_push_below_the_floor() -> None:
    corpus = (
        *["Prediction record from prediction_outputs. Entity type: user. Anomaly label: normal."]
        * 30,
        *[
            "Prediction record from prediction_outputs. Entity type: campaign. "
            "Anomaly label: normal."
        ]
        * 8,
        "Safety note: danger.",
    )
    record = corpus[30]
    statistics = CorpusTermStatistics.from_texts(corpus)
    question = "Which campaign anomaly predictions were dangerous?"
    terms = statistics.question_term_pair(question)

    assert terms.plural_rule == ("campaign", "anomaly", "prediction", "dangerous")
    assert terms.question_rule == ("campaign", "anomaly", "prediction", "danger")
    assert statistics.coverage(query_terms=terms.plural_rule, text=record) == 1.0
    assert statistics.coverage(query_terms=terms.question_rule, text=record) < FLOOR
    assert statistics.guarded_coverage(question=terms, text=record) == 1.0


def test_the_words_in_no_record_are_as_typed_lower_cased_and_once_each(
    statistics: CorpusTermStatistics,
) -> None:
    assert statistics.words_in_no_record("show something from mlOps") == ("mlops",)
    assert statistics.words_in_no_record("mlops MLOPS zebra mlops") == ("mlops", "zebra")
    # "rolled back" meets the joined name rolled_back of the index since question_v4
    assert statistics.words_in_no_record("Why was model version v007 rolled back?") == ()
    assert statistics.words_in_no_record("Which users had anomalous predictions?") == ()
    assert statistics.words_in_no_record("model version v007") == ()
