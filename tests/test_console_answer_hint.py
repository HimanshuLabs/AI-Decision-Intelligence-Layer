"""Tests for the refusal hint on the console answer panel."""

from __future__ import annotations

import re
from pathlib import Path

STATIC = Path("src/project5_ai/api/static")
CONSOLE_HTML = (STATIC / "console.html").read_text(encoding="utf-8")
CONSOLE_JS = (STATIC / "console.js").read_text(encoding="utf-8")


def hint_function() -> str:
    match = re.search(
        r"function renderNoRecordWords\(metadata\) \{.*?\n  \}\n", CONSOLE_JS, re.DOTALL
    )
    assert match is not None
    return match.group()


def test_the_answer_panel_has_a_hidden_hint_element() -> None:
    assert '<p id="answer-hint" class="answer-hint" hidden></p>' in CONSOLE_HTML
    assert 'document.getElementById("answer-hint")' in CONSOLE_JS


def test_the_hint_is_shown_only_for_a_floor_refusal_with_words() -> None:
    body = hint_function()

    assert 'metadata.reason === "below_relevance_floor"' in body
    assert "Array.isArray(metadata.words_in_no_record)" in body
    assert "These words appear in no record: ${words.join(\", \")}" in body
    assert "answerHint.hidden = true;" in body
    assert "answerHint.hidden = false;" in body


def test_the_hint_leaves_out_stored_source_values_and_writes_text_only() -> None:
    body = hint_function()

    assert "displayIdentifier(word) === word" in body
    assert "answerHint.textContent" in body
    assert "innerHTML" not in CONSOLE_JS


def test_the_hint_follows_every_answer_and_is_cleared_with_it() -> None:
    assert "renderNoRecordWords(payload.answer_metadata);" in CONSOLE_JS
    assert "renderNoRecordWords(null);" in CONSOLE_JS
