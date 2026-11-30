"""The names the console and the mock answer show for stored source values.

The index, the API contracts and every stored value keep the stored form, such
as project4 or project4.postgres.model_metadata. Only what a person reads is
shown with the repository name. console.js holds a copy of REPOSITORY_NAMES
and of the separators; tests/test_console_page.py checks that both copies are
equal.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

REPOSITORY_NAMES: Final[Mapping[str, str]] = MappingProxyType(
    {
        "project1": "Real-time-personalization-pipeline",
        "project2": "Batch-Lakehouse-Marketing-Analytics",
        "project3": "Batch-Lakehouse-Marketing-Analytics",
        "project4": "ML-Pipeline-Anomaly-Detection",
    }
)

# The characters that separate the parts of an identifier. A stored value is
# replaced only where it is a whole part: at the start or end of the
# identifier, or next to one of these.
IDENTIFIER_SEPARATORS: Final[str] = "_.:-/"

_SEPARATOR_CLASS = "[^" + re.escape(IDENTIFIER_SEPARATORS) + "]"
_STORED_VALUE_PATTERN = re.compile(
    "(?<!"
    + _SEPARATOR_CLASS
    + ")("
    + "|".join(re.escape(value) for value in sorted(REPOSITORY_NAMES, key=len, reverse=True))
    + ")(?!"
    + _SEPARATOR_CLASS
    + ")"
)


def repository_name(source_project: str) -> str:
    """Return the repository name of a stored source_project value, or the value unchanged."""
    return REPOSITORY_NAMES.get(source_project, source_project)


def display_identifier(identifier: str) -> str:
    """Return an identifier with each stored value that is a whole part of it shown by name.

    project4.postgres.model_metadata gives
    ML-Pipeline-Anomaly-Detection.postgres.model_metadata; project40 and
    xproject4 are unchanged, because there project4 is inside a longer part.
    """
    return _STORED_VALUE_PATTERN.sub(lambda match: REPOSITORY_NAMES[match.group(1)], identifier)
