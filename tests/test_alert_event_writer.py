"""Tests for local alert event writers."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import pytest

from project5_ai.alerts import (
    AlertEvent,
    AlertEventWriter,
    AlertSeverity,
    AlertStatus,
    AlertType,
    InMemoryAlertEventWriter,
    JsonlAlertEventWriter,
)


def build_alert(alert_id: str = "alert_001") -> AlertEvent:
    return AlertEvent(
        alert_id=alert_id,
        alert_type=AlertType.LLM_PROVIDER_FAILURE,
        severity=AlertSeverity.CRITICAL,
        component="answer_api",
        message="LLM provider failed during grounded answer generation.",
        status=AlertStatus.OPEN,
        created_at=datetime(2026, 6, 19, 13, 0, tzinfo=UTC),
        source="project5_answer_endpoint",
        details={
            "provider": "ollama",
            "error_code": "ANSWER_GENERATION_FAILED",
        },
    )


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_in_memory_writer_satisfies_writer_protocol() -> None:
    writer = InMemoryAlertEventWriter()

    assert isinstance(writer, AlertEventWriter)


def test_in_memory_writer_records_single_event() -> None:
    writer = InMemoryAlertEventWriter()
    alert = build_alert()

    written = writer.write(alert)

    assert written is alert
    assert writer.events == (alert,)


def test_in_memory_writer_records_many_events_in_order() -> None:
    writer = InMemoryAlertEventWriter()
    first = build_alert("alert_001")
    second = build_alert("alert_002")

    written = writer.write_many(event for event in (first, second))

    assert written == (first, second)
    assert writer.events == (first, second)


def test_in_memory_writer_events_returns_immutable_snapshot() -> None:
    writer = InMemoryAlertEventWriter()
    alert = build_alert()

    writer.write(alert)
    snapshot = writer.events

    assert isinstance(snapshot, tuple)
    assert snapshot == (alert,)


def test_in_memory_writer_can_clear_events() -> None:
    writer = InMemoryAlertEventWriter()
    writer.write(build_alert())

    writer.clear()

    assert writer.events == ()


def test_writer_rejects_non_alert_event() -> None:
    writer = InMemoryAlertEventWriter()

    with pytest.raises(TypeError, match="event must be an AlertEvent"):
        writer.write("not-an-alert")  # type: ignore[arg-type]


def test_jsonl_writer_satisfies_writer_protocol(tmp_path: Path) -> None:
    writer = JsonlAlertEventWriter(tmp_path / "alerts.jsonl")

    assert isinstance(writer, AlertEventWriter)


def test_jsonl_writer_appends_single_event(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "alerts.jsonl"
    writer = JsonlAlertEventWriter(path)
    alert = build_alert()

    written = writer.write(alert)

    assert written is alert
    rows = read_jsonl(path)
    assert rows == [alert.to_dict()]


def test_jsonl_writer_appends_many_events_in_order(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    writer = JsonlAlertEventWriter(path)
    first = build_alert("alert_001")
    second = build_alert("alert_002")

    written = writer.write_many([first, second])

    assert written == (first, second)
    rows = read_jsonl(path)
    assert rows == [first.to_dict(), second.to_dict()]


def test_jsonl_writer_appends_without_overwriting_existing_file(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    writer = JsonlAlertEventWriter(path)
    first = build_alert("alert_001")
    second = build_alert("alert_002")

    writer.write(first)
    writer.write(second)

    rows = read_jsonl(path)
    assert rows == [first.to_dict(), second.to_dict()]


def test_jsonl_writer_accepts_string_path(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    writer = JsonlAlertEventWriter(str(path))

    writer.write(build_alert())

    assert path.exists()


def test_jsonl_writer_does_not_create_file_for_empty_batch(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    writer = JsonlAlertEventWriter(path)

    written = writer.write_many([])

    assert written == ()
    assert not path.exists()


def test_jsonl_writer_rejects_invalid_batch_before_writing(tmp_path: Path) -> None:
    path = tmp_path / "alerts.jsonl"
    writer = JsonlAlertEventWriter(path)
    events: Iterable[AlertEvent] = (event for event in [build_alert(), "bad"])  # type: ignore[list-item]

    with pytest.raises(TypeError, match="event must be an AlertEvent"):
        writer.write_many(events)

    assert not path.exists()


def test_alert_writer_exports_are_available_from_package() -> None:
    assert AlertEventWriter.__name__ == "AlertEventWriter"
    assert InMemoryAlertEventWriter.__name__ == "InMemoryAlertEventWriter"
    assert JsonlAlertEventWriter.__name__ == "JsonlAlertEventWriter"
