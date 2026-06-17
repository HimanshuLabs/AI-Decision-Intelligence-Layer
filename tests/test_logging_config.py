from __future__ import annotations

import json
import logging
import os
from io import StringIO

import pytest

from project5_ai.config.settings import get_settings
from project5_ai.logging_config import (
    configure_logging,
    get_logger,
    get_request_id,
    request_context,
    set_request_id,
)


@pytest.fixture(autouse=True)
def reset_logging_state(monkeypatch: pytest.MonkeyPatch) -> None:
    get_settings.cache_clear()

    for key in list(os.environ):
        if key.startswith("PROJECT5_"):
            monkeypatch.delenv(key, raising=False)

    root_logger = logging.getLogger()
    original_handlers = root_logger.handlers[:]
    original_level = root_logger.level

    set_request_id(None)

    yield

    root_logger.handlers.clear()
    root_logger.handlers.extend(original_handlers)
    root_logger.setLevel(original_level)

    set_request_id(None)
    get_settings.cache_clear()


def test_configure_logging_emits_json_with_request_id() -> None:
    stream = StringIO()

    configure_logging(stream=stream)

    logger = get_logger("project5_ai.test")
    with request_context("req-001"):
        logger.info("settings loaded", extra={"component": "config"})

    payload = json.loads(stream.getvalue().strip())

    assert payload["level"] == "INFO"
    assert payload["logger"] == "project5_ai.test"
    assert payload["message"] == "settings loaded"
    assert payload["request_id"] == "req-001"
    assert payload["extra"]["component"] == "config"


def test_request_context_restores_previous_request_id() -> None:
    set_request_id("outer-request")

    with request_context("inner-request"):
        assert get_request_id() == "inner-request"

    assert get_request_id() == "outer-request"


def test_set_request_id_strips_empty_values() -> None:
    set_request_id("   ")
    assert get_request_id() is None

    set_request_id("manual-request")
    assert get_request_id() == "manual-request"


def test_configure_logging_respects_settings_log_level(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("PROJECT5_LOG_LEVEL", "WARNING")
    get_settings.cache_clear()

    stream = StringIO()
    configure_logging(stream=stream)

    logger = get_logger("project5_ai.level")
    logger.info("hidden")
    logger.warning("shown")

    lines = stream.getvalue().strip().splitlines()

    assert len(lines) == 1

    payload = json.loads(lines[0])
    assert payload["level"] == "WARNING"
    assert payload["message"] == "shown"


def test_get_logger_defaults_to_project_namespace() -> None:
    assert get_logger().name == "project5_ai"
