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
  "campaign 30". The number may also follow an id word or a sign: "customer id
  11", "customer number 11", "customer with id 11", "customer_id=11", "user #11",
  "user: 11", "user-11", "customer (id 11)". After a plural, every number of a list
  is an id: "customers 11, 57 and 383212". After a singular, "customer 306,274"
  is the one number 306274. A record holds it only when the record says that entity is
  that number: "User id: 3." or "user feature record 3 from" for a user,
  "Campaign id: 30.", "Product id: 107." or "Customer id: 100311." for a
  record of the lakehouse marts, or "Entity type: <type>. Entity id: <number>."
  for every type. Any other place where the number occurs does not count.
- a model version such as "v008" or "isolation_forest:v008": a record holds it
  when the version is one of the record's terms.
- an identifier with a letter, a digit and an underscore, such as "sku_009",
  "user_001" or "evt_sample_001": a record holds it when it is one of the
  record's terms.

A named entity can also need a record of one kind. The question says which:

- "anomalous", "anomaly", "flagged" or "prediction" next to an entity and its
  number ("Is user 42 anomalous?") asks about a prediction, so a prediction
  record must hold the id ("Entity type: user. Entity id: 42.");
- "feature" or "features" ("What features does user 22246 have?") asks about a
  user feature record, so a record "user feature record 22246 from" must hold it;
- "drift", "drifted" or "drifting" next to a model version ("Is there drift for
  v006?") asks about a drift check, so a drift record ("Event type: drift.")
  must hold the version.

A record of another kind that holds the id does not count for that kind: user
42 has a feature record and no prediction, so nothing may be said about whether
user 42 is anomalous. The label of such a missing id names the kind:
"user 42 (prediction)". A question that uses none of these words asks for no
kind, and any record that holds the id counts, as before.

Only these forms are checked. A number on its own ("top 5"), a date, a score
or a word without a digit is never a named id, so the rule cannot refuse a
question that names nothing. The rule changes nothing that was retrieved or
ranked; it only decides whether the kept records may be used for this answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from typing import Final

from project5_ai.retrieval.coverage import text_terms

NAMED_ENTITY_NOT_FOUND_REASON: Final[str] = "named_entity_not_found"
# The most ids listed in the response.
MAX_NAMED_IDS_NOT_FOUND: Final[int] = 10

# Entity words of a question and the entity type a record writes for them.
_ENTITY_WORDS = r"web[ _]customers?|customers?|users?|products?|campaigns?"
# What may stand between the entity word and its number: an id word ("id",
# "number", "with id", "(id"), a sign, or a space. A plural takes no colon,
# equals sign or hyphen, so "products: 5" names no product.
_ID_LINK = (
    r"(?:\s+(?:with|whose|having|has)(?:\s+(?:the|an))?)?[\s_(-]+"
    r"(?P<id_word>ids?|identifiers?|numbers?|nos?\.)"
    r"(?:\s+(?:is|are|of|equals))?(?:\s*[:=#]\s*|\s+)"
    r"|\s*[#(]\s*|(?<!s)(?:\s*[:=]\s*|-)|\s+"
)
_ENTITY_PATTERN = re.compile(
    rf"\b(?P<entity>{_ENTITY_WORDS})(?:{_ID_LINK})(?P<number>\d+)\b", re.IGNORECASE
)
_PLURAL_ID_WORDS = frozenset({"ids", "identifiers", "numbers"})
# A further number of a list after a plural. A date, a time, a decimal, a
# percentage or a number of other things ("and 5 products") is not one.
_NEXT_NUMBER_PATTERN = re.compile(
    r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or|&)\s+)(?P<number>\d+)\b"
    rf"(?![-:/.]\d|\s*%|\s+(?:{_ENTITY_WORDS})\b)",
    re.IGNORECASE,
)
# One number written with digit groups: "306,274" or "3,06,274".
_GROUPED_NUMBER_PATTERN = re.compile(r"\d{1,3}(?:,\d{2,3})*,\d{3}(?![\d,])")
_VERSION_PATTERN = re.compile(r"(?<![a-z0-9_])v\d{1,6}(?![a-z0-9_])", re.IGNORECASE)
# Entity types the lakehouse mart records name as "<Type> id: <number>.".
_MART_ENTITY_TYPES = frozenset({"campaign", "product", "customer"})
# Where a question is split into parts for the kind words.
_PART_PATTERN = re.compile(r"\band\b|[,;]", re.IGNORECASE)
_IDENTIFIER_PATTERN = re.compile(r"\b(?=\w*[a-z])(?=\w*\d)\w+_\w+\b", re.IGNORECASE)


# The kinds of record a question can ask for, and the question terms that ask for each.
KIND_PREDICTION: Final[str] = "prediction"
KIND_FEATURES: Final[str] = "features"
KIND_DRIFT: Final[str] = "drift"
_ENTITY_KIND_TERMS: Final[dict[str, frozenset[str]]] = {
    KIND_PREDICTION: frozenset({"anomalous", "anomaly", "flagged", "prediction"}),
    KIND_FEATURES: frozenset({"feature"}),
}
_VERSION_KIND_TERMS: Final[dict[str, frozenset[str]]] = {
    KIND_DRIFT: frozenset({"drift", "drifted", "drifting"}),
}
# How the text of a record shows its kind.
_KIND_PATTERNS: Final[dict[str, re.Pattern[str]]] = {
    KIND_PREDICTION: re.compile(r"\bprediction record\b"),
    KIND_FEATURES: re.compile(r"\buser feature record\b"),
    KIND_DRIFT: re.compile(r"\bEvent type: drift\."),
}


@dataclass(frozen=True, slots=True)
class NamedId:
    """One id a question names, as shown to the client, and how a record must hold it."""

    label: str
    entity_type: str | None
    value: str


def _entity_type(word: str) -> str:
    word = word.casefold().replace(" ", "_")
    return word[:-1] if word.endswith("s") else word


def _plain_number(digits: str) -> str:
    """Return a number as a record writes it: ASCII digits and no leading zero."""
    return "".join(str(int(digit)) for digit in digits).lstrip("0") or "0"


def _is_plural(match: re.Match[str]) -> bool:
    """Return whether a mention can name several ids: "customers 11", "customer ids 11"."""
    id_word = (match["id_word"] or "").casefold()
    return match["entity"].casefold().endswith("s") or id_word in _PLURAL_ID_WORDS


def _entity_mentions(query: str) -> Iterator[tuple[str, tuple[str, ...], tuple[int, int]]]:
    """Yield each entity type with the numbers it names and the span of the mention."""
    for match in _ENTITY_PATTERN.finditer(query):
        numbers = [match["number"]]
        end = match.end()
        if _is_plural(match):
            while following := _NEXT_NUMBER_PATTERN.match(query, end):
                numbers.append(following["number"])
                end = following.end()
        elif grouped := _GROUPED_NUMBER_PATTERN.match(query, match.start("number")):
            numbers = [grouped.group().replace(",", "")]
            end = grouped.end()
        values = tuple(_plain_number(number) for number in numbers)
        yield _entity_type(match["entity"]), values, (match.start(), end)


def named_ids(query: str) -> tuple[NamedId, ...]:
    """Return the ids a question names, in order of appearance, once each."""
    found: dict[str, NamedId] = {}
    for entity_type, values, _ in _entity_mentions(query):
        for value in values:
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


def with_plain_ids(query: str) -> tuple[str, tuple[str, ...]]:
    """Return the question with every id in its plain form, and the changes.

    "customer id 11", "customer #11" and "customer (id 11)" become "customer
    11", and "customer 306,274" becomes "customer 306274". The word "number" or
    "id" of such a form says nothing about a record, but it would count as a word
    of the question that the right record does not hold. A question whose ids are
    already written that way is returned as it is.
    """
    changes: list[str] = []
    pieces: list[str] = []
    done = 0
    for match in _ENTITY_PATTERN.finditer(query):
        number, end = match["number"], match.end()
        is_list = _is_plural(match)
        grouped = _GROUPED_NUMBER_PATTERN.match(query, match.start("number"))
        if grouped and not is_list:
            number, end = grouped.group().replace(",", ""), grouped.end()
        link = query[match.end("entity") : match.start("number")]
        if not link.strip() and number == match["number"]:
            continue
        if "(" in link and query[end : end + 1] == ")":
            end += 1
        entity = match["entity"]
        if is_list and not entity.casefold().endswith("s"):
            entity += "s"  # "customer ids 11 and 18" stays a list
        plain = f"{entity} {number}"
        changes.append(f"{query[match.start() : end]} -> {plain}")
        pieces += [query[done : match.start()], plain]
        done = end
    return "".join([*pieces, query[done:]]), tuple(changes)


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


def _kinds_in(text: str, kind_terms: dict[str, frozenset[str]]) -> list[str]:
    terms = text_terms(text)
    return [kind for kind, words in kind_terms.items() if terms & words]


def _question_parts(query: str) -> list[str]:
    """Split a question at "and", "," and ";", but never inside a list of ids."""
    spans = [span for _, _, span in _entity_mentions(query)]
    parts: list[str] = []
    start = 0
    for match in _PART_PATTERN.finditer(query):
        if any(first <= match.start() < last for first, last in spans):
            continue
        parts.append(query[start : match.start()])
        start = match.end()
    return [*parts, query[start:]]


def kinds_asked_for(query: str, named: NamedId) -> tuple[str, ...]:
    """Return the kinds of record a question asks for about one named id, in a fixed order.

    An entity with a number can be asked about as a prediction or as features;
    a model version as drift. An identifier such as "sku_009" is asked for no kind.

    A kind word belongs to the ids of its own part of the question; the parts
    are split at "and", "," and ";", but not inside a list of ids. A part with
    a kind word and no id of its own gives the word to the ids of the part
    before it, or, at the start of a question, to those of the part after it.
    So "Does user 42 have features and is user 22246 anomalous?" asks for
    features of user 42 and for a prediction of user 22246, and "Does user 11
    have features and an anomalous prediction?" asks for both about user 11.
    """
    if named.entity_type is not None:
        kind_terms = _ENTITY_KIND_TERMS
    elif _VERSION_PATTERN.fullmatch(named.value):
        kind_terms = _VERSION_KIND_TERMS
    else:
        return ()
    asked: list[str] = []
    waiting: list[str] = []
    in_last_part_with_ids = False
    for part in _question_parts(query):
        kinds = _kinds_in(part, kind_terms)
        part_ids = named_ids(part)
        if part_ids:
            in_last_part_with_ids = any(other.label == named.label for other in part_ids)
            if in_last_part_with_ids:
                asked.extend([*waiting, *kinds])
            waiting = []
        elif in_last_part_with_ids:
            asked.extend(kinds)
        else:
            waiting.extend(kinds)
    return tuple(kind for kind in kind_terms if kind in asked)


def kind_words(kind: str) -> frozenset[str]:
    """Return the question words that ask for a kind of record."""
    return {**_ENTITY_KIND_TERMS, **_VERSION_KIND_TERMS}[kind]


def record_is_of_kind(kind: str, text: str) -> bool:
    """Return whether a record text is a record of the given kind."""
    return _KIND_PATTERNS[kind].search(text) is not None


def named_ids_not_in_records(query: str, texts: Iterable[str]) -> list[str]:
    """Return the labels of the ids a question names that no given record holds, at most ten.

    A question that names no id gives an empty list, whatever the records. An
    id the question asks about as one kind of record (kinds_asked_for) must be
    held by a record of that kind; when only records of another kind hold it,
    the label names the kind: "user 42 (prediction)".
    """
    names = named_ids(query)
    if not names:
        return []
    record_texts: Sequence[str] = list(texts)
    missing: list[str] = []
    for named in names:
        holders = [text for text in record_texts if record_holds(named, text)]
        if not holders:
            missing.append(named.label)
            continue
        missing.extend(
            f"{named.label} ({kind})"
            for kind in kinds_asked_for(query, named)
            if not any(record_is_of_kind(kind, text) for text in holders)
        )
    return missing[:MAX_NAMED_IDS_NOT_FOUND]
