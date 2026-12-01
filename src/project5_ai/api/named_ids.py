"""Named-id check for answer generation: an id the question names must be in a kept record.

A question that names one thing ("What features does user 3 have?") must be
answered from a record about that thing. The relevance gate cannot see this:
the number 3 is a term of many records ("Page view count: 3."), so a record
about user 299 can cover the question. With such a record a model answered
"User 3 has 18 events" from user 299's figures, and the validator accepted it.

The rule: every id the question names must appear, as that id, in at least one
record kept for the answer. If one does not, the answer is refused before the
provider is called, with the reason named_entity_not_found, and the response
lists the ids that no kept record holds.

What counts as a named id (the words are matched case-insensitively):

- an entity word followed by a number: "user 3", "users 11", "customer 100311",
  "web customer 47366" (also "web_customer 47366"), "product 107",
  "campaign 30". A record holds it only when the record says that entity is
  that number: "User id: 3." or "user feature record 3 from" for a user,
  "Campaign id: 30.", "Product id: 107." or "Customer id: 100311." for a
  record of the lakehouse marts, or "Entity type: <type>. Entity id: <number>."
  for every type. Any other place where the number occurs does not count.
- a model version such as "v008" or "isolation_forest:v008": a record holds it
  when the version is one of the record's terms.
- an identifier with a letter, a digit and an underscore, such as "sku_009",
  "user_001" or "evt_sample_001": a record holds it when it is one of the
  record's terms.

Only these forms are checked. A number on its own ("top 5"), a date, a score
or a word without a digit is never a named id, so the rule cannot refuse a
question that names nothing. The rule changes nothing that was retrieved or
ranked; it only decides whether the kept records may be used for this answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Final

from project5_ai.retrieval.coverage import text_terms

NAMED_ENTITY_NOT_FOUND_REASON: Final[str] = "named_entity_not_found"
# The most ids listed in the response.
MAX_NAMED_IDS_NOT_FOUND: Final[int] = 10

# Entity words of a question and the entity type a record writes for them.
_ENTITY_PATTERN = re.compile(
    r"\b(web[ _]customers?|customers?|users?|products?|campaigns?)\s+(\d{1,12})\b",
    re.IGNORECASE,
)
_VERSION_PATTERN = re.compile(r"(?<![a-z0-9_])v\d{1,6}(?![a-z0-9_])", re.IGNORECASE)
# Entity types the lakehouse mart records name as "<Type> id: <number>.".
_MART_ENTITY_TYPES = frozenset({"campaign", "product", "customer"})
_IDENTIFIER_PATTERN = re.compile(r"\b(?=\w*[a-z])(?=\w*\d)\w+_\w+\b", re.IGNORECASE)


@dataclass(frozen=True, slots=True)
class NamedId:
    """One id a question names, as shown to the client, and how a record must hold it."""

    label: str
    entity_type: str | None
    value: str


def _entity_type(word: str) -> str:
    word = word.casefold().replace(" ", "_")
    return word[:-1] if word.endswith("s") else word


def named_ids(query: str) -> tuple[NamedId, ...]:
    """Return the ids a question names, in order of appearance, once each."""
    found: dict[str, NamedId] = {}
    for match in _ENTITY_PATTERN.finditer(query):
        entity_type = _entity_type(match.group(1))
        value = str(int(match.group(2)))
        label = f"{entity_type.replace('_', ' ')} {value}"
        found.setdefault(label, NamedId(label=label, entity_type=entity_type, value=value))
    for match in _VERSION_PATTERN.finditer(query):
        value = match.group().casefold()
        found.setdefault(value, NamedId(label=value, entity_type=None, value=value))
    for match in _IDENTIFIER_PATTERN.finditer(query):
        value = match.group().casefold()
        if value.startswith("web_customer"):
            continue
        found.setdefault(value, NamedId(label=value, entity_type=None, value=value))
    return tuple(found.values())


def record_holds(named: NamedId, text: str) -> bool:
    """Return whether a record text holds a named id, by the rules of the module text."""
    if named.entity_type is None:
        return named.value in text_terms(text)
    value = re.escape(named.value)
    entity_type = re.escape(named.entity_type)
    patterns = [rf"Entity type: {entity_type}\. Entity id: {value}\."]
    if named.entity_type == "user":
        patterns += [rf"\bUser id: {value}\.", rf"\buser feature record {value} from\b"]
    if named.entity_type in _MART_ENTITY_TYPES:
        patterns.append(rf"\b{named.entity_type.capitalize()} id: {value}\.")
    return any(re.search(pattern, text) for pattern in patterns)


def named_ids_not_in_records(query: str, texts: Iterable[str]) -> list[str]:
    """Return the labels of the ids a question names that no given record holds, at most ten.

    A question that names no id gives an empty list, whatever the records.
    """
    names = named_ids(query)
    if not names:
        return []
    record_texts: Sequence[str] = list(texts)
    missing = [
        named.label
        for named in names
        if not any(record_holds(named, text) for text in record_texts)
    ]
    return missing[:MAX_NAMED_IDS_NOT_FOUND]
