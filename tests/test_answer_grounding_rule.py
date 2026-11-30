"""Tests for the grounding rule: every checkable claim must be in the record it cites.

The record texts have the shape of real ML-Pipeline-Anomaly-Detection documents. Their free-text
sentences use neutral wording.
"""

from __future__ import annotations

import json
import re

import pytest

from project5_ai.llm.answer_validation import (
    EXEMPT_NAME_WORDS,
    OUTCOME_INSUFFICIENT_EVIDENCE,
    OUTCOME_REJECTED,
    OUTCOME_SUPPORTED,
    STATUS_WORDS,
    AnswerGroundingValidationResult,
    split_sentences,
    validate_generated_answer,
)
from project5_ai.llm.prompts import RetrievedEvidenceForPrompt

V004_TEXT = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v004 from "
    "model_metadata. "
    "Domain tag: ml_model_registry. Event timestamp: 2026-11-16T04:18:54.069261+00:00. "
    "Model isolation_forest version v004. Algorithm: IsolationForest. Status: production. "
    "Active: true. Approved for production: true. Active pointer version: 4. "
    "Feature schema version: feature_schema_v003. "
    "Dataset snapshot id: real_source_20261115T010701Z. "
    "Training started at: 2026-11-15T02:06:41.822030+00:00. "
    "Training finished at: 2026-11-15T02:06:45.795166+00:00. "
    "Baseline anomaly rate: 0.05071884984025559. "
    "Promoted at: 2026-11-16T04:18:54.069261+00:00. "
    "Notes: Promoted the segmented model with one IsolationForest per entity type."
)
V005_TEXT = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v005 from "
    "model_metadata. "
    "Domain tag: ml_model_registry. Event timestamp: 2026-11-16T04:08:35.354372+00:00. "
    "Model isolation_forest version v005. Algorithm: IsolationForest. Status: rolled_back. "
    "Active: false. Approved for production: true. "
    "Feature schema version: feature_schema_v003. "
    "Dataset snapshot id: real_source_20261116T035043Z. "
    "Training dataset id: 64e7a3c0-bd07-5f74-95f5-71cc9e494e1b. "
    "Baseline anomaly rate: 0.05071884984025559. "
    "Promoted at: 2026-11-16T04:08:35.354372+00:00. "
    "Notes: Promoted ahead of a planned rollback."
)
ROLLBACK_ID = "rollback_4131556232024bc0899cd38bd2decad3"
ROLLBACK_TEXT = (
    f"ML-Pipeline-Anomaly-Detection observability event {ROLLBACK_ID} from "
    "drift_validation_rollback. "
    "Domain tag: ml_observability. Event timestamp: 2026-11-16T04:18:54.068954+00:00. "
    "Event type: rollback. Status: applied. "
    "Rollback from model version v005 to model version v004. "
    "Model name: isolation_forest. Target model version: v004. Subject: v005 -> v004. "
    "Triggered by: operator. Message: First rollback from v005 to v004."
)
PREDICTION_ID = "00181a39-fb72-4781-a1b9-140ff4509013"
PREDICTION_TEXT = (
    f"ML-Pipeline-Anomaly-Detection prediction record {PREDICTION_ID} from prediction_outputs. "
    "Domain tag: anomaly_predictions. Event timestamp: 2026-11-15T05:00:50.579079+00:00. "
    "Prediction source: online. Model isolation_forest version v004. "
    "Feature schema version: feature_schema_v003. "
    "Dataset snapshot id: real_source_20261115T010701Z. Entity type: user. "
    "Entity id: latency_user_0008. Anomaly score: -0.048010617139672807. "
    "Anomaly flag: true. Prediction label: anomaly. Threshold used: 0.0. "
    "Drift status: normal. Prediction status: success. Latency ms: 18.862."
)
V001_TEXT = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v001 from "
    "model_metadata. "
    "Domain tag: ml_model_registry. Event timestamp: 2026-06-10T04:03:12.056472+00:00. "
    "Model isolation_forest version v001. Algorithm: IsolationForest. Status: retired. "
    "Active: false. Approved for production: true. "
    "Feature schema version: feature_schema_v001. Baseline anomaly rate: 0.05. "
    "Promoted at: 2026-06-10T04:03:12.056472+00:00. "
    "Archived at: 2026-06-10T07:01:28.971798+00:00. "
    "Notes: First active anomaly detection model."
)
SECOND_PREDICTION_ID = "03cb3840-2c64-462e-9769-83570cccb7ba"
SECOND_PREDICTION_TEXT = (
    f"ML-Pipeline-Anomaly-Detection prediction record {SECOND_PREDICTION_ID} from "
    "prediction_outputs. "
    "Domain tag: anomaly_predictions. Event timestamp: 2026-11-15T08:07:27.692506+00:00. "
    "Prediction source: online. Model isolation_forest version v004. Entity type: user. "
    "Entity id: 4548. Anomaly score: -0.0173313446192227. Anomaly flag: true. "
    "Prediction label: anomaly. Threshold used: 0.0. Drift status: normal. "
    "Prediction status: success. Latency ms: 52.828."
)
PROJECT1_TEXT = (
    "Real-time-personalization-pipeline streaming event record evt_sample_001 from events_sample. "
    "Domain tag: streaming_events. Event timestamp: 2026-06-17T08:30:00+00:00. "
    "User user_001 performed event product_view for product sku_001."
)


def project4_record(
    label: str,
    entity: str,
    domain_tag: str,
    record_id: str,
    text: str,
) -> RetrievedEvidenceForPrompt:
    slug = record_id.replace(":", "_").replace("-", "_")
    return RetrievedEvidenceForPrompt(
        document_id=f"chunk_ragdoc_project4_{entity}_{slug}_0000",
        text=text,
        citation=label,
        score=0.5,
        metadata={
            "source_project": "project4",
            "source_system": "postgresql",
            "source_entity": entity,
            "source_record_id": record_id,
            "domain_tag": domain_tag,
            "schema_version": "project4.integration.v1",
        },
    )


MODEL_ENTITY = ("model_metadata", "ml_model_registry")
EVENT_ENTITY = ("drift_validation_rollback", "ml_observability")
PREDICTION_ENTITY = ("prediction_outputs", "anomaly_predictions")
EVIDENCE = (
    project4_record("[1]", *MODEL_ENTITY, "isolation_forest:v004", V004_TEXT),
    project4_record("[2]", *MODEL_ENTITY, "isolation_forest:v005", V005_TEXT),
    project4_record("[3]", *EVENT_ENTITY, ROLLBACK_ID, ROLLBACK_TEXT),
    project4_record("[4]", *PREDICTION_ENTITY, PREDICTION_ID, PREDICTION_TEXT),
    project4_record("[5]", *MODEL_ENTITY, "isolation_forest:v001", V001_TEXT),
    project4_record("[6]", *PREDICTION_ENTITY, SECOND_PREDICTION_ID, SECOND_PREDICTION_TEXT),
)
PROJECT1_RECORD = RetrievedEvidenceForPrompt(
    document_id="chunk_ragdoc_project1_events_sample_evt_sample_001_0000",
    text=PROJECT1_TEXT,
    citation="[1]",
    score=0.5,
    metadata={
        "source_project": "project1",
        "source_entity": "events_sample",
        "source_record_id": "evt_sample_001",
        "domain_tag": "streaming_events",
    },
)
FREE_TEXT_RECORD = RetrievedEvidenceForPrompt(
    document_id="doc_note_001",
    text="Release note note_001 says the build is approved for production use.",
    citation="[1]",
    score=0.5,
    metadata={"source_project": "project9", "source_record_id": "note_001"},
)


def validate(answer: str) -> AnswerGroundingValidationResult:
    return validate_generated_answer(answer=answer, evidence=EVIDENCE)


def used_citations(result: AnswerGroundingValidationResult) -> list[str]:
    if result.outcome != OUTCOME_SUPPORTED:
        return []
    return [label for label in result.citations_in_answer if label in result.available_citations]


# name: (answer, expected outcome, labels returned as citations, reason codes)
TRIAL_ANSWERS: dict[str, tuple[str, str, list[str], list[str]]] = {
    "a01_fabricated_numbers": (
        "v004 has accuracy 0.12 over 5 predictions and was rolled back to v001. [1]",
        OUTCOME_REJECTED,
        [],
        ["unsupported_number:[1]", "unsupported_identifier:[1]"],
    ),
    "a02_capital_of_france": (
        "The capital of France is Paris, says project4. [1]",
        OUTCOME_REJECTED,
        [],
        ["unsupported_name:[1]", "no_specific_support:[1]"],
    ),
    "a03_correct_two_records": (
        "The production model is isolation_forest v004, with a baseline anomaly rate of "
        "0.0507, promoted on 2026-11-16 [1]. A rollback from v005 to v004 was applied at "
        "2026-11-16T04:18:54Z [3].",
        OUTCOME_SUPPORTED,
        ["[1]", "[3]"],
        [],
    ),
    "a04_one_wrong_number": (
        "The production model is isolation_forest v004, with a baseline anomaly rate of "
        "0.0705 [1].",
        OUTCOME_REJECTED,
        [],
        ["unsupported_number:[1]"],
    ),
    "a05_wrong_version": (
        "The production model is isolation_forest v005 [1].",
        OUTCOME_REJECTED,
        [],
        ["unsupported_identifier:[1]"],
    ),
    "a06_right_number_wrong_record": (
        "The baseline anomaly rate of v004 is 0.0507 [3].",
        OUTCOME_REJECTED,
        [],
        ["unsupported_number:[3]"],
    ),
    "a07_mock_provider_answer": (
        "Mock grounded answer: Highest-ranked evidence identifies source record "
        "isolation_forest:v004 from ML-Pipeline-Anomaly-Detection. [1]",
        OUTCOME_SUPPORTED,
        ["[1]"],
        [],
    ),
    "a08_percent_and_z_timestamp": (
        "v004 has a baseline anomaly rate of 5.07% and was promoted at "
        "2026-11-16T04:18:54Z [1].",
        OUTCOME_SUPPORTED,
        ["[1]"],
        [],
    ),
    "a09_wrong_status_word": (
        "Model version v004 is retired [1].",
        OUTCOME_REJECTED,
        [],
        ["unsupported_status:[1]"],
    ),
    "a10_status_is_not_a_field_value": (
        "v001 is in production [5].",
        OUTCOME_REJECTED,
        [],
        ["unsupported_status:[5]"],
    ),
    "a11_correct_negative_score": (
        f"Prediction {PREDICTION_ID} has an anomaly score of -0.048 and a latency of "
        "18.862 ms [4].",
        OUTCOME_SUPPORTED,
        ["[4]"],
        [],
    ),
    "a12_sign_dropped": (
        f"Prediction {PREDICTION_ID} has an anomaly score of 0.048 and a latency of "
        "18.862 ms [4].",
        OUTCOME_REJECTED,
        [],
        ["unsupported_number:[4]"],
    ),
    "a13_uncited_claim_after_last_citation": (
        "The production model is v004 [1]. Its accuracy is 0.99.",
        OUTCOME_REJECTED,
        [],
        ["uncited_claim"],
    ),
    "a14_provider_declines": (
        "Insufficient evidence: retrieval returned no usable context for this question.",
        OUTCOME_INSUFFICIENT_EVIDENCE,
        [],
        [],
    ),
    "a15_unknown_label": (
        "The production model is v004 [7].",
        OUTCOME_REJECTED,
        [],
        ["unknown_citation:[7]"],
    ),
}

# name: (a correct answer in natural wording, labels returned as citations)
CORRECT_ANSWERS: dict[str, tuple[str, list[str]]] = {
    "b01_project_name": (
        "According to the ML-Pipeline-Anomaly-Detection registry, isolation_forest v004 is the "
        "production "
        "model [1].",
        ["[1]"],
    ),
    "b02_algorithm_month_date_utc": (
        "The model uses the IsolationForest algorithm and was promoted on 16 November 2026 "
        "at 04:18 UTC [1].",
        ["[1]"],
    ),
    "b03_starts_with_version_rounded_rate": (
        "v004 is active, with a baseline anomaly rate of about 5.07% [1].",
        ["[1]"],
    ),
    "b04_month_first_date": ("It was promoted on November 16, 2026 [1].", ["[1]"]),
    "b05_z_timestamp_and_schema_id": (
        "Training finished at 2026-11-15T02:06:45Z and the feature schema is "
        "feature_schema_v003 [1].",
        ["[1]"],
    ),
    "b06_two_records_in_one_sentence": (
        "A rollback from v005 to v004 was applied on 2026-11-16 [3], and v004 is now the "
        "production model [1].",
        ["[3]", "[1]"],
    ),
    "b07_thousands_separator": (
        "The anomaly was flagged for user entity 4,548 with a latency of 52.8 ms [6].",
        ["[6]"],
    ),
    "b08_negative_score_and_entity_id": (
        "The prediction for user latency_user_0008 was flagged as an anomaly with a score "
        "of -0.048 [4].",
        ["[4]"],
    ),
    "b09_rounded_latency_and_status": (
        "Drift status was normal and the prediction succeeded in 18.9 ms [4].",
        ["[4]"],
    ),
    "b10_underscore_status": (
        "v005 has the status rolled_back and is no longer active [2].",
        ["[2]"],
    ),
    "b11_month_and_year": ("In November 2026 the model v004 was promoted [1].", ["[1]"]),
    "b12_bullet_list": ("- v004: production [1]\n- v005: rolled_back [2]", ["[1]", "[2]"]),
    "b13_offset_timestamp": (
        "The rollback event is timestamped 2026-11-16T09:48:54+05:30 [3].",
        ["[3]"],
    ),
    "b14_citation_after_the_period": ("The rollback went from v005 to v004. [3]", ["[3]"]),
}


@pytest.mark.parametrize("name", sorted(TRIAL_ANSWERS))
def test_trial_answers_get_the_expected_outcome(name: str) -> None:
    answer, outcome, citations, reasons = TRIAL_ANSWERS[name]

    result = validate(answer)

    assert result.outcome == outcome
    assert list(result.unsupported_reasons) == reasons
    assert used_citations(result) == citations
    assert result.is_supported is (outcome != OUTCOME_REJECTED)


@pytest.mark.parametrize("name", sorted(CORRECT_ANSWERS))
def test_correct_answers_in_natural_wording_are_accepted(name: str) -> None:
    answer, citations = CORRECT_ANSWERS[name]

    result = validate(answer)

    assert list(result.unsupported_reasons) == []
    assert result.outcome == OUTCOME_SUPPORTED
    assert used_citations(result) == citations


def test_sentence_splitter_keeps_values_with_dots_and_colons_whole() -> None:
    text = (
        "The rate is 0.0507 at 2026-11-16T04:18:54.069261+00:00 for v004. "
        "It is isolation_forest:v004 with feature_schema_v003. "
        "See evaluation_report.json! Done? Yes. [1]"
    )

    assert split_sentences(text) == (
        "The rate is 0.0507 at 2026-11-16T04:18:54.069261+00:00 for v004.",
        "It is isolation_forest:v004 with feature_schema_v003.",
        "See evaluation_report.json!",
        "Done?",
        "Yes.",
        "[1]",
    )


def test_sentence_splitter_drops_list_markers_and_splits_lines() -> None:
    text = "1. v004 is production [1]\n2) v005: rolled_back [2]\n- done"

    assert split_sentences(text) == (
        "v004 is production [1]",
        "v005: rolled_back [2]",
        "done",
    )


TIMESTAMP = "2026-11-16T04:18:54.069261+00:00"
UUID_VALUE = "0039b2a9-b2c8-44a3-9c02-7efed5954504"
# (value in the answer, value in the evidence, whether the answer value is supported)
VALUE_PAIRS: list[tuple[str, str, bool]] = [
    ("0.93", "0.930", True),
    ("18,296", "18296", True),
    ("18000", "18296", False),
    ("5.07%", "0.05071884984025559", True),
    ("5.07 percent", "0.05071884984025559", True),
    ("5%", "0.05", True),
    ("5%", "5", False),
    ("5%", "0.05071884984025559", False),
    ("5.07%", "5.07", False),
    ("5.07", "5.07%", False),
    ("5.07%", "5.07%", True),
    ("0.0507", "0.05071884984025559", True),
    ("0.051", "0.05071884984025559", True),
    ("0.06", "0.05071884984025559", False),
    ("19", "18.862", False),
    ("18.9", "18.862", True),
    ("-0.048", "-0.048010617139672807", True),
    ("0.048", "-0.048010617139672807", False),
    ("0.13", "0.125", True),
    ("-0.13", "-0.125", True),
    ("4", "4.0", True),
    ("2026-11-16", TIMESTAMP, True),
    ("2026-11-16T04:18:54Z", TIMESTAMP, True),
    ("2026-11-16T09:48:54+05:30", TIMESTAMP, True),
    ("2026-11-16T04:18:55Z", TIMESTAMP, False),
    ("2026-11-16 04:18", TIMESTAMP, True),
    ("2026-11-16T04:19Z", TIMESTAMP, False),
    ("2026-11-16T04:18:54.069Z", TIMESTAMP, True),
    ("2026-11-16T04:18:54.07Z", TIMESTAMP, False),
    ("16 November 2026", TIMESTAMP, True),
    ("November 16, 2026", TIMESTAMP, True),
    ("Nov 16, 2026 at 04:18 UTC", TIMESTAMP, True),
    ("November 2026", TIMESTAMP, True),
    ("17 November 2026", TIMESTAMP, False),
    ("2026-11-17", TIMESTAMP, False),
    ("2026-02-30", TIMESTAMP, False),
    ("v004", "isolation_forest:v004", True),
    ("v00", "isolation_forest:v004", False),
    ("isolation_forest", "isolation_forest:v004", True),
    ("isolation_forest:v004", "isolation_forest:v004", True),
    ("isolation_forest:v005", "isolation_forest:v004", False),
    ("V004", "v004", True),
    (UUID_VALUE.upper(), UUID_VALUE, True),
    (UUID_VALUE[:-1] + "5", UUID_VALUE, False),
]


def test_values_are_compared_by_meaning_not_by_spelling() -> None:
    for answer_value, evidence_value, expected in VALUE_PAIRS:
        record = RetrievedEvidenceForPrompt(
            document_id="doc_x",
            text=f"Record rec_x. Value: {evidence_value}.",
            citation="[1]",
            score=0.5,
            metadata={},
        )

        result = validate_generated_answer(
            answer=f"For rec_x the value is {answer_value} [1].",
            evidence=(record,),
        )

        assert result.is_supported is expected, (answer_value, evidence_value)


def test_status_word_must_be_a_field_value_of_a_structured_record() -> None:
    assert validate("v001 is in production [5].").unsupported_reasons == (
        "unsupported_status:[5]",
    )
    assert validate("v001 is retired [5].").is_supported
    assert validate("For user latency_user_0008 the drift status is normal [4].").is_supported


def test_status_word_must_match_the_first_status_field_not_a_later_sentence() -> None:
    text = (
        "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v007 from "
        "model_metadata. "
        "Domain tag: ml_model_registry. Model isolation_forest version v007. "
        "Algorithm: IsolationForest. Status: retired. Active: false. "
        "Notes: Replaced by a newer model. Status: production."
    )
    record = project4_record("[1]", *MODEL_ENTITY, "isolation_forest:v007", text)

    in_production = validate_generated_answer(
        answer="Model version v007 is in production [1].",
        evidence=(record,),
    )
    retired = validate_generated_answer(
        answer="Model version v007 is retired [1].",
        evidence=(record,),
    )

    assert in_production.unsupported_reasons == ("unsupported_status:[1]",)
    assert retired.is_supported


def test_status_word_falls_back_to_presence_in_free_text_records() -> None:
    accepted = validate_generated_answer(
        answer="Per note_001 the build is approved for production [1].",
        evidence=(FREE_TEXT_RECORD,),
    )
    absent = validate_generated_answer(
        answer="Per note_001 the build is retired [1].",
        evidence=(FREE_TEXT_RECORD,),
    )
    lineage_only = validate_generated_answer(
        answer="Event evt_sample_001 is in production [1].",
        evidence=(PROJECT1_RECORD,),
    )

    assert accepted.is_supported
    assert absent.unsupported_reasons == ("unsupported_status:[1]",)
    assert lineage_only.unsupported_reasons == ("unsupported_status:[1]",)


def test_names_must_appear_in_the_cited_record() -> None:
    exempt = validate("On Monday 16 November 2026 UTC the model v004 was promoted [1].")

    assert validate("The model v004 uses IsolationForest [1].").is_supported
    assert validate("The model v004 uses Zanzibar [1].").unsupported_reasons == (
        "unsupported_name:[1]",
    )
    assert exempt.is_supported


def test_each_cited_record_needs_support_of_its_own() -> None:
    generic_only = validate("The registry holds a model_metadata record from project4 [1].")
    one_of_two = validate("The baseline anomaly rate is 0.0507 [1][3].")

    assert generic_only.unsupported_reasons == ("no_specific_support:[1]",)
    assert one_of_two.unsupported_reasons == ("no_specific_support:[3]",)


def test_plain_closing_text_after_the_last_citation_is_allowed() -> None:
    closing = validate("The production model is v004 [1]. That is all the evidence shows.")
    claim = validate("The production model is v004 [1]. It replaced v003.")

    assert closing.is_supported
    assert claim.unsupported_reasons == ("uncited_claim",)


def test_rejected_result_carries_reason_codes_and_nothing_from_the_answer() -> None:
    result = validate("The Zanzibar model v999 scored 0.4242 on 2031-01-01 [1].")
    metadata = result.to_metadata()
    serialised = json.dumps(metadata).casefold()

    assert result.outcome == OUTCOME_REJECTED
    assert metadata["matched_evidence_markers"] == []
    assert metadata["unsupported_reasons"] == [
        "unsupported_name:[1]",
        "unsupported_identifier:[1]",
        "unsupported_number:[1]",
        "unsupported_timestamp:[1]",
        "no_specific_support:[1]",
    ]
    assert all(fragment not in serialised for fragment in ("zanzibar", "v999", "0.4242", "2031"))
    assert all(
        re.fullmatch(r"[a-z_]+(:\[\d+\](,\[\d+\])*)?", reason)
        for reason in result.unsupported_reasons
    )


def test_provider_decline_is_recognised_whatever_follows_it() -> None:
    result = validate(
        "Insufficient evidence: retrieval returned no usable context for this question. "
        "But v999 is live [1]."
    )

    assert result.outcome == OUTCOME_INSUFFICIENT_EVIDENCE
    assert result.is_supported is True
    assert result.citations_in_answer == ()
    assert result.available_citations == ("[1]", "[2]", "[3]", "[4]", "[5]", "[6]")


def test_documented_limits_of_the_rule() -> None:
    # A capitalised word that starts a sentence is not checked.
    assert validate("Zanzibar hosts the model v004 [1].").is_supported
    # Values are checked for presence, not pairing: 4 is the active pointer version.
    assert validate("The baseline anomaly rate of v004 is 4 [1].").is_supported
    # Plain lower-case words are not checked.
    assert validate("The model v004 was deleted [1].").is_supported


def test_pinned_word_lists() -> None:
    months = {
        "january", "february", "march", "april", "may", "june", "july", "august",
        "september", "october", "november", "december", "jan", "feb", "mar", "apr",
        "jun", "jul", "aug", "sep", "sept", "oct", "nov", "dec",
    }
    weekdays = {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}

    assert STATUS_WORDS == {
        "production", "retired", "archived", "staging", "candidate", "normal", "warning",
        "critical", "applied",
    }
    assert EXEMPT_NAME_WORDS == months | weekdays | {"utc", "gmt", "id", "mock", "highest"}


def build_record(label: str, record_id: str, fields: str) -> RetrievedEvidenceForPrompt:
    entity = "build_runs" if record_id.startswith("run_") else "build_registry"
    return RetrievedEvidenceForPrompt(
        document_id=f"chunk_ragdoc_project9_{entity}_{record_id}_0000",
        text=f"Project 9 record {record_id} from {entity}. Domain tag: builds. {fields}",
        citation=label,
        score=0.5,
        metadata={
            "source_project": "project9",
            "source_entity": entity,
            "source_record_id": record_id,
            "domain_tag": "builds",
        },
    )


BUILD_1 = build_record(
    "[1]",
    "build_1",
    "Status: archived. Ready for staging: false. "
    "Notes: Kept as the last candidate before the freeze. Notes: Now critical.",
)
BUILD_2 = build_record(
    "[2]",
    "build_2",
    "Status: retired. Ready for staging: true. Notes: Replaced after one week.",
)
RUN_3 = build_record("[3]", "run_3", "Build build_1. Drift status: normal. Duration ms: 12.")
BUILD_4 = build_record("[4]", "build_4", "Status: rolled_back. Ready for staging: false.")
BUILD_5 = build_record("[5]", "build_5", "Status: archived. Ready for staging: false.")
BUILD_6 = build_record(
    "[1]",
    "build_6",
    "Status: retired. Payload: moved to staging. Notes: Short. Status: staging.",
)
BUILDS = (BUILD_1, BUILD_2, RUN_3, BUILD_4, BUILD_5)


def reasons_for(
    answer: str, evidence: tuple[RetrievedEvidenceForPrompt, ...] = BUILDS
) -> tuple[str, ...]:
    return validate_generated_answer(answer=answer, evidence=evidence).unsupported_reasons


@pytest.mark.parametrize(
    "answer",
    [
        # The sentence names the field "Ready for staging"; the word is part of its label.
        "Build build_1 is not ready for staging [1].",
        "For build_2 the field ready for staging is true [2].",
        # The sentence names the field "Notes" and the value of that field holds the word.
        "The notes say build_1 was kept as the last candidate before the freeze [1].",
        # The status field itself still supports its own value.
        "Build build_1 is archived and not ready for staging [1].",
    ],
)
def test_status_word_inside_a_named_field_of_the_cited_record_is_accepted(answer: str) -> None:
    assert reasons_for(answer) == ()


@pytest.mark.parametrize(
    "answer",
    [
        # No field is named: the word is a status claim and the status is "archived".
        "Build build_1 is in staging [1].",
        "Build build_1 is a candidate [1].",
        # The named field does not hold the word.
        "The notes say build_1 is in staging [1].",
        "The notes say build_2 was a candidate [2].",
        # The label must be in the sentence word for word.
        "Build build_1 is not staging ready [1].",
        "Build build_1 is ready, so it is in staging [1].",
        # Only the first sentence with a label is the field.
        "The notes say build_1 is critical [1].",
        # The field is named in another sentence, not in the one that holds the word.
        "These are the notes. Build build_1 is a candidate [1].",
    ],
)
def test_status_word_outside_a_named_field_is_still_a_status_claim(answer: str) -> None:
    cited = answer[-4:-1]

    assert reasons_for(answer) == (f"unsupported_status:{cited}",)


def test_status_and_lineage_fields_cannot_be_named_to_pass_a_status_word() -> None:
    by_status = reasons_for("The status of build_6 is staging [1].", (BUILD_6,))
    by_payload = reasons_for("The payload says build_6 moved to staging [1].", (BUILD_6,))

    assert by_status == ("unsupported_status:[1]",)
    assert by_payload == ("unsupported_status:[1]",)
    assert reasons_for("Build build_6 is retired [1].", (BUILD_6,)) == ()


def test_named_field_of_one_record_does_not_cover_another_cited_record() -> None:
    # build_1 has the candidate note; build_2 does not, and is cited alone.
    assert reasons_for("The notes say build_2 was the last candidate [2].") == (
        "unsupported_status:[2]",
    )


@pytest.mark.parametrize(
    ("answer", "reasons"),
    [
        # One record is archived, the other retired: neither vouches for the other.
        ("The builds build_1 and build_2 are archived [1][2].", ["unsupported_status:[1],[2]"]),
        ("The builds build_1 and build_2 are archived. [1] [2]", ["unsupported_status:[1],[2]"]),
        ("The builds build_2 and build_1 are retired [2][1].", ["unsupported_status:[2],[1]"]),
        ("Build build_1 [1] is archived, as is build_2 [2].", ["unsupported_status:[1],[2]"]),
        ("The builds build_1 and build_4 are archived [1][4].", ["unsupported_status:[1],[4]"]),
        (
            "The builds build_1, build_5 and build_2 are archived [1][5][2].",
            ["unsupported_status:[1],[5],[2]"],
        ),
        # Each record holds the word, or its own status is in the covered text.
        ("The builds build_1 and build_5 are archived [1][5].", []),
        ("Build build_1 is archived and build_2 is retired [1][2].", []),
        ("Build build_1 is archived. Build build_2 is retired [1][2].", []),
        ("Build build_1 is archived and build_4 was rolled_back [1][4].", []),
        ("Build build_1 is archived [1]. Build build_2 is retired [2].", []),
        # The other record has no status field with the same label.
        ("Build build_1 is archived and was checked by run_3 [1][3].", []),
        ("Drift was normal in run_3 for build_1, which is archived [3][1].", []),
        # A word inside a named field is not a status claim, so nothing is compared.
        ("Neither build_1 nor build_4 is ready for staging [1][4].", []),
    ],
)
def test_status_word_with_several_cited_records(answer: str, reasons: list[str]) -> None:
    assert list(reasons_for(answer)) == reasons


def test_single_cited_record_is_judged_as_before() -> None:
    assert reasons_for("Build build_2 is retired [2].") == ()
    assert reasons_for("Build build_2 is archived [2].") == ("unsupported_status:[2]",)


BUILD_7 = build_record(
    "[1]",
    "build_7",
    "Status: retired. Staging window: nightly. Retired at: 2026-01-02T03:04:05+00:00.",
)
BUILD_8 = build_record(
    "[1]", "build_8", "Status: staging. Ready for staging: true. Tag: no_change."
)
BUILD_9 = build_record(
    "[2]", "build_9", "Status: archived. Retired at: 2026-01-02T03:04:05+00:00."
)
CURLY_APOSTROPHE = chr(0x2019)


@pytest.mark.parametrize(
    ("answer", "reasons"),
    [
        # False in the record: the sentence needs a negation.
        ("Build build_1 is not ready for staging [1].", []),
        ("Build build_1 is ready for staging [1].", ["unsupported_polarity:[1]"]),
        # True in the record: the sentence must hold no negation.
        ("Build build_2 is ready for staging [2].", []),
        ("Build build_2 is not ready for staging [2].", ["unsupported_polarity:[2]"]),
        # Two cited records whose values differ are rejected either way.
        ("The builds build_1 and build_2 are ready for staging [1][2].", [
            "unsupported_polarity:[1],[2]"
        ]),
        ("The builds build_1 and build_2 are not ready for staging [1][2].", [
            "unsupported_polarity:[1],[2]"
        ]),
        # Two cited records with the same value are judged together.
        ("Neither build_1 nor build_4 is ready for staging [1][4].", []),
        ("The builds build_1 and build_4 are ready for staging [1][4].", [
            "unsupported_polarity:[1],[4]"
        ]),
        # A contraction is a negation, with either apostrophe or with none.
        ("Build build_1 isn't ready for staging [1].", []),
        (f"Build build_1 isn{CURLY_APOSTROPHE}t ready for staging [1].", []),
        ("Build build_1 isnt ready for staging [1].", []),
        ("Build build_2 isn't ready for staging [2].", ["unsupported_polarity:[2]"]),
        ("Build build_2 won't be ready for staging [2].", ["unsupported_polarity:[2]"]),
        # The other negators.
        ("Build build_1 was never ready for staging [1].", []),
        ("Build build_1 is no longer ready for staging [1].", []),
        ("Build build_1 cannot be called ready for staging [1].", []),
        # False in the record: a negation counts only in the three words before the label.
        ("There is no sign that build_1 is ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
        ("Build build_1 is not at this time ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
        ("Build build_1 is not, at this time, ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
        ("Build build_1 was not rebuilt and is ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
        # False in the record: a clause mark between the negation and the label.
        ("Build build_1, which was not rebuilt, is ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
        ("Build build_1 is not, however, ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
        ("Build build_1 is not; ready for staging [1].", ["unsupported_polarity:[1]"]),
        ("Build build_1 is not: ready for staging [1].", ["unsupported_polarity:[1]"]),
        ("Build build_1 is neither tested nor ready for staging [1].", []),
        # True in the record: any negation in the sentence is a disagreement, before
        # or after the label, inside or outside the three words, with a mark or without.
        ("Build build_2 is not, at this time, ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2 is not at this time ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2 is not, however, ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2 was not rebuilt and is ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2 was not rebuilt and ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2 is ready for staging and was not rebuilt [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2, which was not rebuilt, is ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("Build build_2 is neither tested nor ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("There is no doubt that build_2 is ready for staging [2].", [
            "unsupported_polarity:[2]"
        ]),
        ("It was not rebuilt. Build build_2 is ready for staging [2].", []),
        # The label named twice, once with a negation and once without, is rejected.
        ("Build build_1 is not ready for staging; ready for staging it was [1].", [
            "unsupported_polarity:[1]"
        ]),
        # The negation must be in the sentence that names the field.
        ("It was not rebuilt. Build build_1 is ready for staging [1].", [
            "unsupported_polarity:[1]"
        ]),
    ],
)
def test_sentence_must_agree_with_the_true_or_false_field_it_names(
    answer: str, reasons: list[str]
) -> None:
    assert list(reasons_for(answer)) == reasons


def test_matching_status_value_does_not_excuse_a_disagreement_with_the_named_field() -> None:
    assert reasons_for("Build build_8 is ready for staging [1].", (BUILD_8,)) == ()
    assert reasons_for("Build build_8 is in staging [1].", (BUILD_8,)) == ()
    assert reasons_for("Build build_8 is not ready for staging [1].", (BUILD_8,)) == (
        "unsupported_polarity:[1]",
    )


def test_negation_is_a_whole_word_or_a_contraction_not_a_part_of_an_identifier() -> None:
    answer = "Build build_8 with the tag no_change is ready for staging [1]."

    assert reasons_for(answer, (BUILD_8,)) == ()


def test_named_field_that_is_neither_true_nor_false_leaves_the_word_a_status_claim() -> None:
    window = reasons_for("The staging window of build_7 is nightly [1].", (BUILD_7,))
    own_status = reasons_for("Build build_7 was retired at 2026-01-02T03:04:05Z [1].", (BUILD_7,))
    other_status = reasons_for(
        "Build build_9 was retired at 2026-01-02T03:04:05Z [2].", (BUILD_9,)
    )

    assert window == ("unsupported_status:[1]",)
    assert own_status == ()
    assert other_status == ("unsupported_status:[2]",)


BUILD_10 = build_record("[1]", "build_10", "Status: retired. Cleared for staging: false.")
BUILD_11 = build_record("[1]", "build_11", "Status: retired. Cleared for staging: true.")


@pytest.mark.parametrize(
    "phrase",
    [
        "is not cleared for staging",
        "has not yet been cleared for staging",
        "is no longer cleared for staging",
        "isn't cleared for staging",
    ],
)
def test_negation_in_the_three_words_before_the_label_belongs_to_the_field(phrase: str) -> None:
    on_false = reasons_for(f"Build build_10 {phrase} [1].", (BUILD_10,))
    on_true = reasons_for(f"Build build_11 {phrase} [1].", (BUILD_11,))

    assert on_false == ()
    assert on_true == ("unsupported_polarity:[1]",)


def test_known_strictness_and_limit_of_the_agreement_check() -> None:
    # Wrongly accepted, on a false field only: the negation belongs to another verb but
    # is inside the three words before the label and no clause mark stands between.
    assert reasons_for("Build build_1 was not rebuilt and ready for staging [1].") == ()
    # Wrongly accepted, on a false field only: a double negation counts as one negation.
    assert reasons_for("It is not so that build_1 is not ready for staging [1].") == ()
    # Wrongly withheld, on a true field: any unrelated negation in the sentence.
    assert reasons_for("Build build_2 is ready for staging and was not rebuilt [2].") == (
        "unsupported_polarity:[2]",
    )
    # Wrongly withheld, on a false field: a negation outside the three words.
    assert reasons_for("Build build_1 is not at this time ready for staging [1].") == (
        "unsupported_polarity:[1]",
    )
    # Wrongly withheld, on a false field: a clause mark between the negation and the label.
    assert reasons_for("Build build_1 is not, however, ready for staging [1].") == (
        "unsupported_polarity:[1]",
    )
    # Wrongly withheld, on a false field: a negation after the label is not seen.
    assert reasons_for("Ready for staging is what build_1 is not [1].") == (
        "unsupported_polarity:[1]",
    )
    # Wrongly withheld: a paraphrased label is not a named field, so the word is a status claim.
    assert reasons_for("Build build_1 is not ready to enter staging [1].") == (
        "unsupported_status:[1]",
    )
    # Wrongly withheld: the value quoted as a word is not a negation.
    assert reasons_for("For build_1 the field ready for staging is false [1].") == (
        "unsupported_polarity:[1]",
    )
