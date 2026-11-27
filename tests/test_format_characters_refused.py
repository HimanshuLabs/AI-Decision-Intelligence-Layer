"""Invisible format characters (Unicode category Cf) are refused in queries and filters.

A zero-width space inside "active" would split it into "ac" and "tive", and a
bidirectional override can make a query display differently from what it is.
They are refused with the same message as control characters, before any
search runs.
"""

from __future__ import annotations

import asyncio
import unicodedata
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from pydantic import ValidationError

from project5_ai.api.app import create_app
from project5_ai.api.schemas import AnswerRequest, ApiMetadataFilters, DocumentSearchRequest

FORMAT_CHARACTERS = {
    "soft_hyphen": "­",
    "zero_width_space": "​",
    "zero_width_non_joiner": "‌",
    "zero_width_joiner": "‍",
    "left_to_right_mark": "‎",
    "right_to_left_mark": "‏",
    "left_to_right_embedding": "‪",
    "right_to_left_embedding": "‫",
    "pop_directional_formatting": "‬",
    "left_to_right_override": "‭",
    "right_to_left_override": "‮",
    "word_joiner": "⁠",
    "left_to_right_isolate": "⁦",
    "right_to_left_isolate": "⁧",
    "first_strong_isolate": "⁨",
    "pop_directional_isolate": "⁩",
    "byte_order_mark": "﻿",
}
QUERY_MESSAGE = "query must not contain control characters"
FILTER_MESSAGE = "metadata filter must not contain control characters"
QUERY_422_MESSAGE = f"Value error, {QUERY_MESSAGE}."
FILTER_422_MESSAGE = f"Value error, {FILTER_MESSAGE}."
SEARCH_ENDPOINTS = ("/documents/search", "/retrieve", "/answer")


def test_every_listed_character_is_a_format_character() -> None:
    assert {unicodedata.category(c) for c in FORMAT_CHARACTERS.values()} == {"Cf"}


@pytest.mark.parametrize("name", sorted(FORMAT_CHARACTERS))
def test_a_format_character_in_a_query_is_refused(name: str) -> None:
    character = FORMAT_CHARACTERS[name]

    with pytest.raises(ValidationError, match=QUERY_MESSAGE):
        DocumentSearchRequest(query=f"ac{character}tive model")
    with pytest.raises(ValidationError, match=QUERY_MESSAGE):
        AnswerRequest(query=f"isolation_forest:v00{character}4")


@pytest.mark.parametrize("name", sorted(FORMAT_CHARACTERS))
def test_a_format_character_in_a_filter_is_refused(name: str) -> None:
    character = FORMAT_CHARACTERS[name]

    with pytest.raises(ValidationError, match=FILTER_MESSAGE):
        ApiMetadataFilters(source_project=f"project{character}4")


def test_an_emoji_sequence_with_a_joiner_is_refused() -> None:
    with pytest.raises(ValidationError, match=QUERY_MESSAGE):
        DocumentSearchRequest(query="model \U0001f468‍\U0001f4bb drift")


@pytest.mark.parametrize(
    "query",
    ["café drift", "naïve rollback", "über model", "drift \U0001f4c8"],
)
def test_ordinary_non_ascii_text_is_still_accepted(query: str) -> None:
    assert DocumentSearchRequest(query=query).query == query
    assert ApiMetadataFilters(source_project=query).source_project == query


def _never_called(*_: Any) -> Any:
    raise AssertionError("a refused request must not reach a handler")


@pytest.fixture
def app(tmp_path: Path) -> FastAPI:
    return create_app(
        index_path=tmp_path / "no_index",
        document_search_handler=_never_called,
        retrieve_handler=_never_called,
        answer_handler=_never_called,
    )


async def _post(app: FastAPI, path: str, payload: dict[str, Any]) -> httpx.Response:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        return await client.post(path, json=payload)


def post(app: FastAPI, path: str, payload: dict[str, Any]) -> httpx.Response:
    return asyncio.run(_post(app, path, payload))


@pytest.mark.parametrize("name", ["zero_width_space", "right_to_left_override", "byte_order_mark"])
def test_a_format_character_is_a_422_on_every_search_endpoint(app: FastAPI, name: str) -> None:
    character = FORMAT_CHARACTERS[name]
    cases = (
        ({"query": f"ac{character}tive"}, ["body", "query"], QUERY_422_MESSAGE),
        (
            {"query": "active", "filters": {"source_project": f"project{character}4"}},
            ["body", "filters", "source_project"],
            FILTER_422_MESSAGE,
        ),
    )

    for path in SEARCH_ENDPOINTS:
        for payload, loc, message in cases:
            response = post(app, path, payload)

            assert response.status_code == 422, (path, response.status_code)
            assert response.json()["detail"] == [
                {"type": "value_error", "loc": loc, "msg": message}
            ], path
