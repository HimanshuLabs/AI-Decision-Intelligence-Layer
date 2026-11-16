"""The one place that turns non-JSON Python values into text.

Source records cross pipeline stages as JSON lines, feed content hashes, and
are rendered into document text. All three use the functions below, so a value
looks the same in the extract file, in a hash input, and in a document.

Rules:

- datetime: ISO-8601. A timezone-aware value is first converted to UTC, so the
  text does not depend on the time zone of the database session. Microseconds
  are written with six digits when they are not zero and left out when they are.
- date: ISO-8601.
- Decimal: fixed-point text with every digit the value carries, never
  scientific notation. It is text, not a JSON number, so no digit is lost.
- UUID: lower-case text with hyphens.
- bool, int, float, str and None are JSON values already and are not changed.
"""

from __future__ import annotations

from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID


def scalar_to_text(value: Any) -> str | None:
    """Return the canonical text of a datetime, date, Decimal, or UUID.

    Returns None for any other value, so callers can keep their own handling.
    """
    if isinstance(value, datetime):
        if value.tzinfo is not None and value.utcoffset() is not None:
            value = value.astimezone(UTC)
        return value.isoformat()

    if isinstance(value, date):
        return value.isoformat()

    if isinstance(value, Decimal):
        return format(value, "f") if value.is_finite() else str(value)

    if isinstance(value, UUID):
        return str(value)

    return None


def json_default(value: Any) -> str:
    """Convert a value that json.dumps cannot write. Use it as the default hook."""
    text = scalar_to_text(value)
    return text if text is not None else str(value)
