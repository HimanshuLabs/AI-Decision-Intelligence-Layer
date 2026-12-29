"""Tests for the console's state: results belong to their request, a failure
leaves nothing old on the page, and every refusal and error says why."""

from __future__ import annotations

import re
from pathlib import Path

from project5_ai.api.answer_service import BELOW_MIN_SCORE_REASON
from project5_ai.llm.answer_service import (
    EMPTY_RETRIEVAL_REASON,
    EVIDENCE_TOO_LARGE_REASON,
    GROUNDING_REJECTED_REASON,
    PROVIDER_DECLINED_REASON,
)

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "src/project5_ai/api/static"
CONSOLE_CSS = (STATIC / "console.css").read_text(encoding="utf-8")
CONSOLE_JS = (STATIC / "console.js").read_text(encoding="utf-8")


def function_body(name: str) -> str:
    match = re.search(
        rf"(?:async )?function {name}\(.*?\)\s*\{{(?P<body>.*?)\n  \}}\n",
        CONSOLE_JS,
        re.DOTALL,
    )
    assert match, name
    return match.group("body")


def test_the_search_settings_are_locked_while_a_request_runs() -> None:
    settings = re.search(r"const settingInputs = \[(.*?)\n  \];", CONSOLE_JS, re.DOTALL)
    assert settings is not None

    for name in ("modeSelect", "topKInput", "minScoreInput", "rerankInput", "filterNames"):
        assert name in settings.group(1)

    assert re.search(
        r"of settingInputs\) \{\s*input\.disabled = state\.busy;",
        function_body("updateControls"),
    )


def test_a_changed_setting_discards_the_shown_results() -> None:
    assert re.search(
        r'of settingInputs\) \{\s*input\.addEventListener\("input".*?'
        r'discardShownResults\("The search settings changed\.',
        CONSOLE_JS,
        re.DOTALL,
    )
    body = function_body("discardShownResults")

    for step in (
        "state.lastSuccessfulRetrieval = null;",
        "clearEvidence();",
        "clearAnswer();",
        "updateControls();",
    ):
        assert step in body


def test_an_earlier_answer_is_cleared_before_the_next_request() -> None:
    body = function_body("generateAnswer")
    request = body.index("await fetchJson(ANSWER_ENDPOINT")

    assert body.index("if (state.evidenceFromAnswer) {") < request
    assert body.index("clearAnswer();") < request


def test_a_failed_request_is_what_the_summary_describes() -> None:
    assert 'renderFailedRequestSummary(requestPayload, error, "answer");' in function_body(
        "generateAnswer"
    )
    assert 'renderFailedRequestSummary(requestPayload, error, "retrieve");' in function_body(
        "runRetrieval"
    )


def test_an_error_shows_the_message_and_the_request_id_of_the_service() -> None:
    body = function_body("apiErrorMessage")

    assert "payload.detail.message" in body
    assert "payload.detail.request_id" in body


def test_every_other_refusal_reason_of_the_service_is_explained() -> None:
    hints = re.search(r"const REASON_HINTS = Object\.freeze\(\{(.*?)\}\);", CONSOLE_JS, re.DOTALL)
    assert hints is not None

    for reason in (BELOW_MIN_SCORE_REASON, EVIDENCE_TOO_LARGE_REASON, EMPTY_RETRIEVAL_REASON):
        assert re.search(rf"\b{reason}:", hints.group(1)), reason

    body = function_body("renderAnswer")
    assert f'reason === "{PROVIDER_DECLINED_REASON}"' in body
    assert f'reason === "{GROUNDING_REJECTED_REASON}"' in body


def test_the_state_points_to_a_note_only_when_there_is_one() -> None:
    body = function_body("renderAnswer")

    assert re.search(
        r"if \(!answerHint\.hidden\) \{\s*"
        r'answerState\.textContent \+= " The note below says why\."',
        body,
    )
    assert body.index("renderNoRecordWords(") < body.index("answerHint.hidden")


def test_the_summary_holds_the_reason_code() -> None:
    assert "reason: payload.response.answer_metadata?.reason ?? null," in CONSOLE_JS


def test_a_refusal_before_the_provider_names_no_provider_and_no_prompt() -> None:
    body = function_body("renderAnswerMetadata")

    assert '"not called"' in body
    assert body.count('"not used"') == 2


def test_numbers_are_read_whole_and_a_missing_score_is_a_dash() -> None:
    assert "parseInt(topKInput" not in CONSOLE_JS
    assert "Number(topKInput.value)" in CONSOLE_JS
    assert 'Number.isFinite(score) ? score.toFixed(4) : "—"' in function_body("formatScore")


def test_a_citation_is_not_as_tall_as_a_button() -> None:
    assert re.search(r"(?m)^\.citation-link \{[^}]*min-height: 0;", CONSOLE_CSS)


def test_the_documents_list_the_three_repositories_of_the_filter() -> None:
    for name in ("README.md", "docs/retrieval_api_operations.md"):
        text = " ".join((ROOT / name).read_text(encoding="utf-8").split())
        passage = text[text.index("The source repository filter is a dropdown") :][:200]

        assert "Batch-Lakehouse-Marketing-Analytics" in passage, name
