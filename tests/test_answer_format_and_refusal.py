"""Tests for the answer format: plain labels, one line per claim, and the refusal sentence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.schemas import ApiCitation, RetrievedDocument, RetrieveResponse
from project5_ai.llm import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmTokenUsage,
    RetrievedEvidenceForPrompt,
    load_prompt_template,
)
from project5_ai.llm.answer_service import (
    WITHHELD_ANSWER_MESSAGE,
    GroundedAnswerStatus,
    generate_grounded_answer,
)
from project5_ai.llm.answer_validation import (
    OUTCOME_INSUFFICIENT_EVIDENCE,
    OUTCOME_REJECTED,
    OUTCOME_SUPPORTED,
    split_lines_into_sentences,
    split_sentences,
    validate_generated_answer,
)
from project5_ai.llm.prompts import DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE

PROMPT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "config" / "prompts.yaml"
REFUSAL = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
MODEL_TEXT = (
    "ML-Pipeline-Anomaly-Detection model registry record isolation_forest:v004 from "
    "model_metadata. "
    "Domain tag: ml_model_registry. Model isolation_forest version v004. "
    "Algorithm: IsolationForest. Status: production. Active: true. "
    "Baseline anomaly rate: 0.0507. Promoted at: 2026-11-16T04:18:54+00:00. "
    "Notes: One model per entity type."
)
PREDICTION_ID = "59ccde72-986e-4d22-a3d1-2c0397a4b63a"
PREDICTION_TEXT = (
    f"ML-Pipeline-Anomaly-Detection prediction record {PREDICTION_ID} from prediction_outputs. "
    "Domain tag: anomaly_predictions. Entity type: product. Entity id: 32. "
    "Anomaly score: -0.0116. Anomaly flag: true."
)
CORRECT_ANSWER = "Model isolation_forest version v004 is in production [1]."
SCORE_SENTENCE = "The anomaly score is -0.0116"
BLOCK_LINE_ECHO = "[evidence label=\"[2]\"]"

REFUSAL_CASES: dict[str, tuple[str, str, list[str]]] = {
    "the_sentence_alone": (REFUSAL, OUTCOME_INSUFFICIENT_EVIDENCE, []),
    "the_sentence_in_quotes": (f"\"{REFUSAL}\"", OUTCOME_INSUFFICIENT_EVIDENCE, []),
    "prose_then_the_sentence_and_no_label": (
        f"I could not find the latency of product entities in the blocks.\n\n{REFUSAL}",
        OUTCOME_INSUFFICIENT_EVIDENCE,
        [],
    ),
    "the_sentence_first_then_a_cited_claim": (
        f"{REFUSAL} But version v004 is in production [1].",
        OUTCOME_INSUFFICIENT_EVIDENCE,
        [],
    ),
    "a_correct_answer_then_the_sentence": (
        f"{CORRECT_ANSWER}\n\n{REFUSAL}",
        OUTCOME_REJECTED,
        ["refusal_with_citation"],
    ),
    "a_correct_answer_then_the_sentence_on_the_same_line": (
        f"{CORRECT_ANSWER} {REFUSAL}",
        OUTCOME_REJECTED,
        ["refusal_with_citation"],
    ),
    "a_cited_claim_then_a_short_form_of_the_sentence": (
        f"{CORRECT_ANSWER}\nInsufficient evidence for anything else.",
        OUTCOME_REJECTED,
        ["refusal_with_citation"],
    ),
    "a_cited_negative_statement_then_the_sentence": (
        f"The blocks do not give a latency for product entities [2].\n\n{REFUSAL}",
        OUTCOME_REJECTED,
        ["refusal_with_citation", "no_specific_support:[2]"],
    ),
}

LINE_CASES: dict[str, tuple[str, str, list[str]]] = {
    "label_at_the_end_of_the_sentence": (
        f"{SCORE_SENTENCE} [2].",
        OUTCOME_SUPPORTED,
        [],
    ),
    "label_after_the_full_stop_on_the_same_line": (
        f"{SCORE_SENTENCE}. [2]",
        OUTCOME_SUPPORTED,
        [],
    ),
    "an_uncited_sentence_before_a_cited_one_on_the_same_line": (
        f"{SCORE_SENTENCE}. The entity id is 32 [2].",
        OUTCOME_SUPPORTED,
        [],
    ),
    "a_heading_without_a_claim_then_cited_list_lines": (
        f"The record says:\n- {SCORE_SENTENCE} [2].\n- The entity id is 32 [2].",
        OUTCOME_SUPPORTED,
        [],
    ),
    "a_claim_whose_label_is_in_the_next_paragraph": (
        f"{SCORE_SENTENCE}.\n\nThis is supported by [2].",
        OUTCOME_REJECTED,
        ["uncited_claim", "no_specific_support:[2]"],
    ),
    "a_claim_whose_label_is_on_the_next_line": (
        f"{SCORE_SENTENCE}.\n[2]",
        OUTCOME_REJECTED,
        ["uncited_claim", "no_specific_support:[2]"],
    ),
    "a_claim_followed_by_a_copied_block_line_in_the_next_paragraph": (
        f"{SCORE_SENTENCE}.\n\n{BLOCK_LINE_ECHO} This score is from prediction record "
        f"{PREDICTION_ID}.",
        OUTCOME_REJECTED,
        ["uncited_claim"],
    ),
    "a_claim_after_the_last_cited_line": (
        f"{SCORE_SENTENCE} [2].\nThe entity id is 32.",
        OUTCOME_REJECTED,
        ["uncited_claim"],
    ),
    "no_label_anywhere": (
        f"{SCORE_SENTENCE}.\nThe entity id is 32.",
        OUTCOME_REJECTED,
        ["missing_citation"],
    ),
}


def evidence() -> list[RetrievedEvidenceForPrompt]:
    return [
        RetrievedEvidenceForPrompt(
            document_id="chunk_model_v004",
            text=MODEL_TEXT,
            citation="[1]",
            score=0.8,
            metadata={
                "source_project": "project4",
                "source_entity": "model_metadata",
                "source_record_id": "isolation_forest:v004",
            },
        ),
        RetrievedEvidenceForPrompt(
            document_id="chunk_prediction_32",
            text=PREDICTION_TEXT,
            citation="[2]",
            score=0.4,
            metadata={
                "source_project": "project4",
                "source_entity": "prediction_outputs",
                "source_record_id": PREDICTION_ID,
            },
        ),
    ]


def validate(answer: str) -> Any:
    return validate_generated_answer(answer=answer, evidence=evidence())


class FixedTextProvider(LlmProvider):
    """Provider that returns one fixed text and records what it was sent."""

    def __init__(self, content: str) -> None:
        self.content = content
        self.requests: list[LlmGenerationRequest] = []

    @property
    def provider_name(self) -> str:
        return "fixed-text"

    @property
    def model_name(self) -> str:
        return "fixed-text-model"

    @property
    def model_version(self) -> str:
        return "test-v001"

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        self.requests.append(request)
        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=self.content,
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(input_tokens=20, output_tokens=8),
            latency_ms=1.0,
        )


def retrieval() -> RetrieveResponse:
    documents = [
        RetrievedDocument(
            document_id=record.document_id,
            text=record.text,
            score=record.score or 0.0,
            metadata=dict(record.metadata),
            citation=ApiCitation(document_id=record.document_id),
            query_term_coverage=1.0,
        )
        for record in evidence()
    ]
    return RetrieveResponse(
        status="ok",
        query="Which model version is in production?",
        request_id="req_format",
        trace_id="trace_format",
        total_results=len(documents),
        results=documents,
    )


def answer_from(content: str) -> tuple[Any, FixedTextProvider]:
    provider = FixedTextProvider(content)
    result = generate_grounded_answer(retrieval_response=retrieval(), provider=provider)
    return result, provider


def test_a_plain_cited_answer_is_supported() -> None:
    result = validate(CORRECT_ANSWER)

    assert result.outcome == OUTCOME_SUPPORTED
    assert result.unsupported_reasons == ()
    assert result.citations_in_answer == ("[1]",)


@pytest.mark.parametrize("name", sorted(REFUSAL_CASES))
def test_refusal_sentence_cases(name: str) -> None:
    answer, outcome, reasons = REFUSAL_CASES[name]

    result = validate(answer)

    assert result.outcome == outcome
    assert list(result.unsupported_reasons) == reasons
    assert result.is_supported is (outcome != OUTCOME_REJECTED)
    if outcome == OUTCOME_INSUFFICIENT_EVIDENCE:
        assert result.citations_in_answer == ()
        assert result.matched_evidence_markers == ()


def test_an_answer_that_also_declines_is_never_supported() -> None:
    answers = (
        f"{CORRECT_ANSWER}\n\n{REFUSAL}",
        f"{CORRECT_ANSWER} Therefore, {REFUSAL}",
        f"{SCORE_SENTENCE} [2].\n\n{REFUSAL.upper()}",
        f"{CORRECT_ANSWER}\n\n  Insufficient   evidence: retrieval returned no usable\n"
        "context for this question.",
    )

    for answer in answers:
        result = validate(answer)

        assert result.outcome == OUTCOME_REJECTED, answer
        assert "refusal_with_citation" in result.unsupported_reasons, answer
        assert result.matched_evidence_markers == ()


def test_the_word_insufficient_inside_a_cited_sentence_is_not_the_refusal_sentence() -> None:
    result = validate("The notes give insufficient detail, but version v004 is in production [1].")

    assert result.outcome == OUTCOME_SUPPORTED


@pytest.mark.parametrize("name", sorted(LINE_CASES))
def test_a_label_covers_its_own_line_only(name: str) -> None:
    answer, outcome, reasons = LINE_CASES[name]

    result = validate(answer)

    assert result.outcome == outcome
    assert list(result.unsupported_reasons) == reasons


def test_lines_and_sentences_agree() -> None:
    texts = (
        f"{SCORE_SENTENCE}. [2]",
        f"{SCORE_SENTENCE}.\n\nThis is supported by [2].",
        "The record says:\n- one [1].\n- two [2].\n\n3. three. Four? Five!",
        "  \n\nOnly one line.  \n",
        "",
    )

    for text in texts:
        lines = split_lines_into_sentences(text)

        assert [sentence for line in lines for sentence in line] == list(split_sentences(text))
        assert all(line for line in lines)

    assert split_lines_into_sentences("A is 1. B is 2.\nC is 3.") == (
        ("A is 1.", "B is 2."),
        ("C is 3.",),
    )


def test_a_mixed_answer_from_a_provider_is_withheld() -> None:
    result, provider = answer_from(f"{CORRECT_ANSWER}\n\n{REFUSAL}")
    validation = result.metadata["grounding_validation"]

    assert len(provider.requests) == 1
    assert result.status is GroundedAnswerStatus.ERROR
    assert result.answer == WITHHELD_ANSWER_MESSAGE
    assert result.citations == ()
    assert result.metadata["reason"] == "grounding_rejected"
    assert validation["unsupported_reasons"] == ["refusal_with_citation"]
    assert "v004" not in result.answer


def test_a_prose_decline_from_a_provider_is_insufficient_evidence() -> None:
    result, provider = answer_from(
        f"Based on the blocks, I was unable to find the latency of product entities.\n\n{REFUSAL}"
    )

    assert len(provider.requests) == 1
    assert result.status is GroundedAnswerStatus.INSUFFICIENT_EVIDENCE
    assert result.answer == DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE
    assert result.citations == ()
    assert result.metadata["reason"] == "provider_declined"
    assert result.metadata["provider_called"] is True
    assert "latency" not in result.answer


def test_an_answer_whose_label_is_in_the_next_paragraph_is_withheld() -> None:
    result, _ = answer_from(f"{SCORE_SENTENCE}.\n\n{BLOCK_LINE_ECHO} This score is from [2].")

    assert result.status is GroundedAnswerStatus.ERROR
    assert result.answer == WITHHELD_ANSWER_MESSAGE
    assert "uncited_claim" in result.metadata["grounding_validation"]["unsupported_reasons"]


def test_system_text_describes_a_block_without_showing_its_lines() -> None:
    template = load_prompt_template(PROMPT_CONFIG_PATH)
    system = template.system_template

    assert "<evidence" not in system
    assert "</evidence>" not in system
    assert "label=" not in system
    assert "A citation is the label alone, written as [1]." in system
    assert "Answer only what the question asks. Do not add other facts from the blocks." in system
    assert "Do not write an introduction, a conclusion, a note" in system
    assert "End every sentence with the label of the block the fact comes from." in system
    assert "reply with exactly this one sentence and nothing else:" in system
    assert "Never write that sentence together with an answer." in system
    assert system.count("{insufficient_evidence_message}") == 1


def test_user_message_carries_no_label_and_no_refusal_sentence() -> None:
    prompt = load_prompt_template(PROMPT_CONFIG_PATH).build_prompt(
        request_id="req_format",
        question="Which model version is in production?",
        evidence=evidence(),
    )
    system, user = (message.content for message in prompt.messages)
    outside_blocks = [
        line for line in user.splitlines() if not line.startswith(("<evidence", "</evidence>"))
    ]

    assert DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE not in user
    assert system.count(DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE) == 1
    assert all("[" not in line or line.startswith(("text: ", "source_")) for line in outside_blocks)
    assert user.splitlines()[-1] == (
        "Answer only what the question asks, in as few sentences as possible. End every "
        "sentence with the citation label of the block it comes from."
    )


def test_a_block_holds_the_source_fields_and_the_text_only() -> None:
    block = evidence()[1].to_context_block()
    names = [line.split(": ", 1)[0] for line in block.splitlines()[1:-1]]

    assert names == ["source_project", "source_entity", "source_record_id", "text"]
    assert "chunk_prediction_32" not in block
    assert "0.400000" not in block
    assert "score" not in names
