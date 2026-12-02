"""Tests for the console page polish: styles that apply, one request per Ask,
an answer that always belongs to the question in the box, and the wording."""

from __future__ import annotations

import re
from pathlib import Path

STATIC = Path("src/project5_ai/api/static")
CONSOLE_CSS = (STATIC / "console.css").read_text(encoding="utf-8")
CONSOLE_JS = (STATIC / "console.js").read_text(encoding="utf-8")
CONSOLE_HTML = (STATIC / "console.html").read_text(encoding="utf-8")

# Classes the script puts on elements from a value: badge and message kinds,
# an opened card and a card a citation points to.
CLASSES_SET_FROM_VALUES = frozenset(
    {"neutral", "success", "warning", "error", "is-open", "evidence-highlight"}
)


def function_body(name: str) -> str:
    match = re.search(
        rf"(?:async )?function {name}\(.*?\)\s*\{{(?P<body>.*?)\n  \}}\n",
        CONSOLE_JS,
        re.DOTALL,
    )
    assert match, name
    return match.group("body")


def test_every_css_variable_used_is_defined() -> None:
    used = set(re.findall(r"var\((--[\w-]+)\)", CONSOLE_CSS))
    defined = set(re.findall(r"(--[\w-]+)\s*:", CONSOLE_CSS))

    assert used
    assert used <= defined, sorted(used - defined)


def test_every_css_class_selector_matches_the_page_or_the_script() -> None:
    selectors = re.sub(r"\{[^}]*\}", " ", re.sub(r"/\*.*?\*/", " ", CONSOLE_CSS, flags=re.DOTALL))
    classes = set(re.findall(r"\.([a-z][\w-]*)", selectors))
    page_and_script = CONSOLE_HTML + CONSOLE_JS
    unused = {
        name
        for name in classes - CLASSES_SET_FROM_VALUES
        if not re.search(rf"(?<![\w-]){re.escape(name)}(?![\w-])", page_and_script)
    }

    assert not unused, sorted(unused)


def test_the_score_chips_of_the_evidence_cards_are_styled() -> None:
    assert '"score-chip"' in CONSOLE_JS
    assert re.search(r"(?m)^\.count-chip,\n\.score-chip \{[^}]*display: inline-flex;", CONSOLE_CSS)


def test_message_colours_use_the_kinds_the_script_sets() -> None:
    assert 'consoleMessage.className = `console-message ${kind || ""}`' in CONSOLE_JS

    for kind in ("error", "warning", "success"):
        assert re.search(rf'setMessage\(\s*"{kind}"', CONSOLE_JS)
        assert re.search(rf"(?m)^\.console-message\.{kind} \{{", CONSOLE_CSS)

    assert "message-error" not in CONSOLE_CSS
    assert "message-success" not in CONSOLE_CSS


def test_each_badge_kind_has_one_rule() -> None:
    for kind in ("success", "warning", "error"):
        assert len(re.findall(rf"(?m)^\.status-badge\.{kind} \{{", CONSOLE_CSS)) == 1


def test_the_question_box_is_read_only_while_a_request_runs() -> None:
    assert "queryInput.readOnly = state.busy;" in function_body("updateControls")


def test_ask_sends_one_answer_request_and_no_separate_search() -> None:
    body = function_body("askQuestion")

    assert "runRetrieval" not in body
    assert "RETRIEVE_ENDPOINT" not in body
    assert "await generateAnswer();" in body
    assert body.index("buildRetrievalPayload()") < body.index("await generateAnswer();")
    assert "state.shownQuery = queryInput.value.trim();" in body


def test_show_evidence_only_still_searches_without_an_answer() -> None:
    body = function_body("runRetrieval")

    assert re.search(r"fetchJson\(\s*RETRIEVE_ENDPOINT", body)
    assert "generateAnswer" not in body


def test_an_answer_that_kept_no_record_points_to_its_reason() -> None:
    assert "renderEvidence(responsePayload, responsePayload.citations, true);" in CONSOLE_JS
    assert "No record was kept for this question. The answer panel says why." in CONSOLE_JS
    assert "Retrieval evidence remains available" not in CONSOLE_JS
    assert "Retrieving evidence again" not in CONSOLE_JS


def test_the_page_wording() -> None:
    assert 'placeholder="Example: Which model version is active in production?"' in CONSOLE_HTML
    assert '<h2 id="grounded-answer-title">Answer</h2>' in CONSOLE_HTML
    assert '<h2 id="index-inspector-title">Index summary</h2>' in CONSOLE_HTML
    assert "Ollama: a local model writes the answer (about 15 s)" in CONSOLE_HTML

    for old in (
        "Generation after evidence",
        "Safe index summary",
        "about 30 s",
        "streaming events",
    ):
        assert old not in CONSOLE_HTML


def test_the_answer_details_name_the_engine_and_no_prompt_for_record_quoting() -> None:
    body = function_body("renderAnswerMetadata")

    assert '"Answer engine"' in body
    assert '"Engine version"' in body
    assert '"Model"' not in body
    assert '"Model version"' not in body
    assert re.search(
        r'"Prompt version",\s*payload\.provider_name === "extractive"\s*\?\s*"not used"',
        body,
    )
