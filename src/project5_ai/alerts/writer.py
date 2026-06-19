"""Local alert event writer contracts.

This module records alert events locally only. It does not send Slack/email
notifications and does not persist to PostgreSQL.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol, runtime_checkable

from project5_ai.alerts.models import AlertEvent


@runtime_checkable
class AlertEventWriter(Protocol):
    """Protocol for writing local alert events."""

    def write(self, event: AlertEvent) -> AlertEvent:
        """Write one alert event and return the written event."""

    def write_many(self, events: Iterable[AlertEvent]) -> tuple[AlertEvent, ...]:
        """Write multiple alert events and return the written events."""


def _require_alert_event(event: AlertEvent) -> AlertEvent:
    if not isinstance(event, AlertEvent):
        raise TypeError("event must be an AlertEvent.")
    return event


@dataclass(slots=True)
class InMemoryAlertEventWriter:
    """In-memory alert event writer for tests and local orchestration."""

    _events: list[AlertEvent] = field(default_factory=list)

    def write(self, event: AlertEvent) -> AlertEvent:
        """Record one alert event in memory."""
        validated_event = _require_alert_event(event)
        self._events.append(validated_event)
        return validated_event

    def write_many(self, events: Iterable[AlertEvent]) -> tuple[AlertEvent, ...]:
        """Record multiple alert events in memory."""
        validated_events = tuple(_require_alert_event(event) for event in events)
        self._events.extend(validated_events)
        return validated_events

    @property
    def events(self) -> tuple[AlertEvent, ...]:
        """Return recorded alert events in insertion order."""
        return tuple(self._events)

    def clear(self) -> None:
        """Remove all recorded alert events."""
        self._events.clear()


@dataclass(frozen=True, slots=True)
class JsonlAlertEventWriter:
    """Append alert events to a local JSONL file."""

    path: Path | str

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

    def write(self, event: AlertEvent) -> AlertEvent:
        """Append one alert event to the JSONL file."""
        written_events = self.write_many((event,))
        return written_events[0]

    def write_many(self, events: Iterable[AlertEvent]) -> tuple[AlertEvent, ...]:
        """Append multiple alert events to the JSONL file."""
        validated_events = tuple(_require_alert_event(event) for event in events)

        if not validated_events:
            return ()

        self.path.parent.mkdir(parents=True, exist_ok=True)

        with self.path.open("a", encoding="utf-8") as handle:
            for event in validated_events:
                payload = event.to_dict()
                handle.write(json.dumps(payload, sort_keys=True))
                handle.write("\n")

        return validated_events
