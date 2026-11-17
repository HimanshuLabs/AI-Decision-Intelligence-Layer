"""Tests for the grounding rule: every checkable claim must be in the record it cites.

The record texts have the shape of real Project 4 documents. Their free-text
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
    "Project 4 model registry record isolation_forest:v004 from model_metadata. "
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
    "Project 4 model registry record isolation_forest:v005 from model_metadata. "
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
    f"Project 4 observability event {ROLLBACK_ID} from drift_validation_rollback. "
    "Domain tag: ml_observability. Event timestamp: 2026-11-16T04:18:54.068954+00:00. "
    "Event type: rollback. Status: applied. "
    "Rollback from model version v005 to model version v004. "
    "Model name: isolation_forest. Target model version: v004. Subject: v005 -> v004. "
    "Triggered by: operator. Message: First rollback from v005 to v004."
)
PREDICTION_ID = "00181a39-fb72-4781-a1b9-140ff4509013"
PREDICTION_TEXT = (
    f"Project 4 prediction record {PREDICTION_ID} from prediction_outputs. "
    "Domain tag: anomaly_predictions. Event timestamp: 2026-11-15T05:00:50.579079+00:00. "
    "Prediction source: online. Model isolation_forest version v004. "
    "Feature schema version: feature_schema_v003. "
    "Dataset snapshot id: real_source_20261115T010701Z. Entity type: user. "
    "Entity id: latency_user_0008. Anomaly score: -0.048010617139672807. "
    "Anomaly flag: true. Prediction label: anomaly. Threshold used: 0.0. "
    "Drift status: normal. Prediction status: success. Latency ms: 18.862."
)
V001_TEXT = (
    "Project 4 model registry record isolation_forest:v001 from model_metadata. "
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
    f"Project 4 prediction record {SECOND_PREDICTION_ID} from prediction_outputs. "
    "Domain tag: anomaly_predictions. Event timestamp: 2026-11-15T08:07:27.692506+00:00. "
    "Prediction source: online. Model isolation_forest version v004. Entity type: user. "
    "Entity id: 4548. Anomaly score: -0.0173313446192227. Anomaly flag: true. "
    "Prediction label: anomaly. Threshold used: 0.0. Drift status: normal. "
    "Prediction status: success. Latency ms: 52.828."
)
PROJECT1_TEXT = (
    "Project 1 streaming event record evt_sample_001 from events_sample. "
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
        "isolation_forest:v004 from project4. [1]",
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
        "According to the Project 4 registry, isolation_forest v004 is the production "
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
        "Project 4 model registry record isolation_forest:v007 from model_metadata. "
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
