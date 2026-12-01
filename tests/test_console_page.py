"""Tests for the repository names, the source reads block and the assets of the console."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from project5_ai.api.app import create_app
from project5_ai.display_names import IDENTIFIER_SEPARATORS, REPOSITORY_NAMES

STATIC = Path("src/project5_ai/api/static")
CONSOLE_HTML = (STATIC / "console.html").read_text(encoding="utf-8")
CONSOLE_JS = (STATIC / "console.js").read_text(encoding="utf-8")

JS_TABLE_PATTERN = re.compile(
    r"const REPOSITORY_NAMES = Object\.freeze\(\{(?P<body>[^}]*)\}\);", re.DOTALL
)
JS_ENTRY_PATTERN = re.compile(r'^\s*(?P<key>\w+): "(?P<name>[^"]*)",\s*$', re.MULTILINE)
JS_SEPARATORS_PATTERN = re.compile(r'const IDENTIFIER_SEPARATORS = "(?P<value>[^"]*)";')
SELECT_PATTERN = re.compile(
    r'<select id="source_project" name="source_project">(?P<body>.*?)</select>', re.DOTALL
)
OPTION_PATTERN = re.compile(
    r'<option value="(?P<value>[^"]*)"(?P<selected> selected)?>(?P<label>[^<]*)</option>'
)


def get(app: FastAPI, path: str) -> httpx.Response:
    """Execute an ASGI GET request from a synchronous test."""

    async def run() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get(path)

    return asyncio.run(run())


def test_the_javascript_name_table_equals_the_python_table() -> None:
    tables = JS_TABLE_PATTERN.findall(CONSOLE_JS)
    assert len(tables) == 1
    entries = JS_ENTRY_PATTERN.findall(tables[0])

    assert dict(entries) == dict(REPOSITORY_NAMES)
    assert len(entries) == len(REPOSITORY_NAMES)


def test_the_javascript_separators_equal_the_python_separators() -> None:
    assert JS_SEPARATORS_PATTERN.findall(CONSOLE_JS) == [IDENTIFIER_SEPARATORS]


def test_the_javascript_uses_no_regex_lookbehind() -> None:
    assert "(?<" not in CONSOLE_JS


def test_the_source_repository_filter_is_a_select_of_single_valued_names() -> None:
    selects = SELECT_PATTERN.findall(CONSOLE_HTML)
    assert len(selects) == 1
    options = [match.groupdict() for match in OPTION_PATTERN.finditer(selects[0])]

    assert options == [
        {"value": "", "selected": " selected", "label": "Any"},
        {"value": "project1", "selected": None, "label": REPOSITORY_NAMES["project1"]},
        {"value": "project3", "selected": None, "label": REPOSITORY_NAMES["project3"]},
        {"value": "project4", "selected": None, "label": REPOSITORY_NAMES["project4"]},
    ]
    assert 'id="source_project" name="source_project" type="text"' not in CONSOLE_HTML


def test_the_page_says_source_repository_and_not_source_project() -> None:
    assert "Source repository" in CONSOLE_HTML
    assert "Source repository" in CONSOLE_JS
    assert "Source project" not in CONSOLE_HTML
    assert "Source project" not in CONSOLE_JS


def test_both_timestamp_filters_show_the_format_as_placeholder() -> None:
    assert CONSOLE_HTML.count('placeholder="YYYY-MM-DDThh:mm:ss+00:00"') == 2
    for name in ("event_timestamp_start", "event_timestamp_end"):
        field = re.search(rf'<input\s+id="{name}"[^>]*>', CONSOLE_HTML)
        assert field is not None
        assert 'placeholder="YYYY-MM-DDThh:mm:ss+00:00"' in field.group()


def test_the_index_panel_has_a_source_reads_block_that_never_guesses() -> None:
    assert '"Source reads"' in CONSOLE_JS
    assert "payload.source_reads" in CONSOLE_JS
    assert (
        "Source reads are not known: this index was built before reads were recorded."
        in CONSOLE_JS
    )
    assert '"Source reads are not known."' in CONSOLE_JS
    assert "function renderSourceReads(sourceReads, status)" in CONSOLE_JS
    assert 'status === "ok"' in CONSOLE_JS
    assert "renderSourceReads(payload.source_reads, payload.status)" in CONSOLE_JS
    assert '"no limit"' in CONSOLE_JS
    assert "not truncated" not in CONSOLE_JS
    assert "not truncated" not in CONSOLE_HTML


def test_the_page_keeps_stored_values_in_requests_and_writes_text_only() -> None:
    assert "card.dataset.evidenceDocumentId = String(" in CONSOLE_JS
    assert 'key === "matched_keywords"' in CONSOLE_JS
    assert "storedIdentifier(value)" in CONSOLE_JS
    assert "innerHTML" not in CONSOLE_JS
    assert "http://" not in CONSOLE_JS
    assert "https://" not in CONSOLE_JS


@pytest.mark.parametrize("path", ["/console/assets/console.css", "/console/assets/console.js"])
def test_the_two_console_assets_are_served(path: str) -> None:
    assert get(create_app(), path).status_code == 200


@pytest.mark.parametrize(
    "path",
    ["/console/assets/console.html", "/console/assets/", "/console/assets/missing.js"],
)
def test_no_other_file_of_the_static_directory_is_served(path: str) -> None:
    assert get(create_app(), path).status_code == 404


def test_the_page_itself_is_still_served_at_console() -> None:
    response = get(create_app(), "/console")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
