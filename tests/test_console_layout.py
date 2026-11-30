"""Tests for the layout of the evidence cards: lineage labels, values and the wide item."""

from __future__ import annotations

import re
from pathlib import Path

STATIC = Path("src/project5_ai/api/static")
CONSOLE_CSS = (STATIC / "console.css").read_text(encoding="utf-8")
CONSOLE_JS = (STATIC / "console.js").read_text(encoding="utf-8")


def css_rule(selector: str) -> str:
    """Return the body of the one top-level rule with exactly this selector."""
    pattern = rf"(?m)^{re.escape(selector)} \{{(?P<body>[^}}]*)\}}"
    bodies = re.findall(pattern, CONSOLE_CSS)
    assert len(bodies) == 1, selector
    return bodies[0]


def test_lineage_labels_are_small_muted_blocks() -> None:
    body = css_rule(".lineage-label")

    for declaration in (
        "display: block;",
        "color: var(--muted);",
        "font-size: 0.68rem;",
        "text-transform: uppercase;",
    ):
        assert declaration in body


def test_lineage_values_wrap_anywhere_and_are_blocks() -> None:
    body = css_rule(".lineage-value")

    assert "display: block;" in body
    assert "overflow-wrap: anywhere;" in body
    assert "font-family: var(--mono);" in body


def test_the_dead_definition_list_rules_of_the_lineage_grid_are_gone() -> None:
    assert ".lineage-grid dt" not in CONSOLE_CSS
    assert ".lineage-grid dd" not in CONSOLE_CSS


def test_the_wide_item_spans_the_whole_row_at_every_width() -> None:
    body = css_rule(".lineage-grid .lineage-item-wide")

    assert "grid-column: 1 / -1;" in body
    assert CONSOLE_CSS.count("lineage-item-wide") == 1


def test_only_rerank_details_use_the_wide_item() -> None:
    calls = re.findall(r"appendLineageItem\((.*?)\);", CONSOLE_JS, re.DOTALL)
    wide = [call for call in calls if '"lineage-item-wide"' in call]

    assert len(wide) == 1
    assert '"Rerank details"' in wide[0]
    assert CONSOLE_JS.count('"lineage-item-wide"') == 1
    assert "innerHTML" not in CONSOLE_JS
