"""Deterministic validation for grounded LLM answers.

This module is a post-generation guardrail. Prompt instructions reduce risk,
but they do not prove that provider output is grounded.

The rule
--------
The answer is split into lines and each line into sentences. A citation label
such as [1] covers its own sentence and the uncited sentences before it on the
same line, back to the previous cited sentence. A line break ends that: a
checkable claim that has no label by the end of its line is an uncited claim,
whatever the next line cites. Every checkable claim must be found in the record
or records cited for it, never in another record.

Checkable claims are timestamps and dates, UUIDs, identifiers and versions,
numbers, status words, and names. Each cited record must also be matched by at
least one claim from its own text or record id; the project name, entity name
and domain tag do not count.

The insufficient-evidence sentence
----------------------------------
An answer that starts with the insufficient-evidence sentence is a decline,
whatever follows it. An answer that holds that sentence anywhere else is a
decline when it cites nothing, and is rejected with refusal_with_citation when
it cites a record. So an answer that both answers and declines is never
supported, and nothing of it is repaired or cut out.

What the rule does NOT prove
----------------------------
It checks that values are present in the cited record, not that they are
paired correctly: an answer that attaches the right date to the wrong event of
the same record passes. It does not check plain lower-case words, so it cannot
tell "promoted" from "deleted". A capitalised word that starts a sentence is
not checked. It is not semantic entailment, and it does not show that the
cited record is itself correct.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

from project5_ai.llm.base import LlmValidationError
from project5_ai.llm.prompts import (
    DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
    RetrievedEvidenceForPrompt,
)

CITATION_LABEL_PATTERN = re.compile(r"\[\d+\]")

OUTCOME_SUPPORTED = "supported"
OUTCOME_REJECTED = "rejected"
OUTCOME_INSUFFICIENT_EVIDENCE = "insufficient_evidence"

STATUS_WORDS = frozenset(
    {
        "production",
        "retired",
        "archived",
        "staging",
        "candidate",
        "normal",
        "warning",
        "critical",
        "applied",
    }
)

_MONTH_NUMBERS = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
    "jan": 1,
    "feb": 2,
    "mar": 3,
    "apr": 4,
    "jun": 6,
    "jul": 7,
    "aug": 8,
    "sep": 9,
    "sept": 9,
    "oct": 10,
    "nov": 11,
    "dec": 12,
}
_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")

# Capitalised words that are never treated as names.
EXEMPT_NAME_WORDS = frozenset(
    {*_MONTH_NUMBERS, *_WEEKDAYS, "utc", "gmt", "id", "mock", "highest"}
)

# Labels of the sentences every document template writes. A record that has
# no other "Label: value." sentence is treated as free text.
LINEAGE_FIELD_LABELS = frozenset(
    {"domain tag", "event timestamp", "extracted source text", "payload"}
)
GENERIC_METADATA_KEYS = (
    "source_project",
    "source_entity",
    "source_table",
    "domain_tag",
    "source_system",
    "schema_version",
)
RECORD_ID_METADATA_KEYS = ("document_id", "source_record_id")

KIND_TIMESTAMP = "timestamp"
KIND_UUID = "uuid"
KIND_IDENTIFIER = "identifier"
KIND_NUMBER = "number"
KIND_STATUS = "status"
KIND_NAME = "name"

_PRECISION_MONTH = 0
_PRECISION_DATE = 1
_PRECISION_MINUTE = 2
_PRECISION_SECOND = 3
_PRECISION_FRACTION = 4

_LIST_MARKER_PATTERN = re.compile(r"(?m)^[ \t]*(?:[-*\u2022]|\d{1,2}[.)])[ \t]+")
_SENTENCE_BREAK_PATTERN = re.compile(r"(?<=[.!?])[\")\]\u201d]*\s+|\s*\n+\s*")
_LINE_BREAK_PATTERN = re.compile(r"\n+")
_UUID_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_-])[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}(?![A-Za-z0-9_-])"
)
_MONTH_ALTERNATION = "|".join(sorted(_MONTH_NUMBERS, key=len, reverse=True))
_TIME_TAIL = (
    r"(?:(?:T|\s+at\s+|,?\s+)(?P<hour>\d{1,2}):(?P<minute>\d{2})"
    r"(?::(?P<second>\d{2})(?:\.(?P<fraction>\d{1,9}))?)?)?"
    r"(?:\s*(?P<zone>Z|UTC|GMT|[+-]\d{2}:?\d{2}))?(?![A-Za-z0-9_])"
)
_DATE_PATTERNS = (
    re.compile(
        r"(?<![A-Za-z0-9_])(?P<year>\d{4})-(?P<month>\d{2})-(?P<day>\d{2})" + _TIME_TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![A-Za-z0-9_])(?P<day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<monthname>"
        + _MONTH_ALTERNATION
        + r")\.?,?\s+(?P<year>\d{4})"
        + _TIME_TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![A-Za-z0-9_])(?P<monthname>"
        + _MONTH_ALTERNATION
        + r")\.?\s+(?P<day>\d{1,2})(?:st|nd|rd|th)?,?\s+(?P<year>\d{4})"
        + _TIME_TAIL,
        re.IGNORECASE,
    ),
    re.compile(
        r"(?<![A-Za-z0-9_])(?P<monthname>"
        + _MONTH_ALTERNATION
        + r")\.?,?\s+(?P<year>\d{4})(?![A-Za-z0-9_])",
        re.IGNORECASE,
    ),
)
_NUMBER_PATTERN = re.compile(
    r"(?<![A-Za-z0-9_])(?<![A-Za-z0-9_][.:])(?P<sign>[-+\u2212])?"
    r"(?P<whole>\d{1,3}(?:,\d{3})+|\d+)(?P<decimals>\.\d+)?"
    r"(?P<unit>\s?%|\s?percent\b|\s?ms\b)?(?![A-Za-z0-9_]|[.:]\d)"
)
_WORD_PATTERN = re.compile(r"\w+(?::\w+)*")
_ORDINAL_PATTERN = re.compile(r"\d+(?:st|nd|rd|th)")
_DIGITS_PATTERN = re.compile(r"\d+")
_FIELD_PATTERN = re.compile(r"(?P<label>[A-Z][A-Za-z ]{0,40}?):\s+(?P<value>\S.*)", re.DOTALL)


class AnswerGroundingValidationError(RuntimeError):
    """Raised when provider output fails deterministic grounding checks."""


@dataclass(frozen=True, slots=True)
class AnswerGroundingValidationResult:
    """Deterministic grounding validation result.

    The reasons are codes such as unsupported_number:[1]. They never carry text
    from the answer. The matched markers are empty unless the answer is
    supported.
    """

    is_supported: bool
    citations_in_answer: Sequence[str]
    available_citations: Sequence[str]
    matched_evidence_markers: Sequence[str]
    unsupported_reasons: Sequence[str]
    outcome: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "citations_in_answer", tuple(self.citations_in_answer))
        object.__setattr__(self, "available_citations", tuple(self.available_citations))
        object.__setattr__(
            self,
            "matched_evidence_markers",
            tuple(self.matched_evidence_markers),
        )
        object.__setattr__(self, "unsupported_reasons", tuple(self.unsupported_reasons))
        if not self.outcome:
            object.__setattr__(
                self,
                "outcome",
                OUTCOME_SUPPORTED if self.is_supported else OUTCOME_REJECTED,
            )

    def to_metadata(self) -> dict[str, Any]:
        """Return JSON-serializable validation metadata."""
        return {
            "is_supported": self.is_supported,
            "outcome": self.outcome,
            "citations_in_answer": list(self.citations_in_answer),
            "available_citations": list(self.available_citations),
            "matched_evidence_markers": list(self.matched_evidence_markers),
            "unsupported_reasons": list(self.unsupported_reasons),
        }


@dataclass(frozen=True, slots=True)
class _Instant:
    value: datetime
    precision: int
    fraction: str = ""


@dataclass(frozen=True, slots=True)
class _Number:
    value: Decimal
    places: int
    is_percent: bool


@dataclass(frozen=True, slots=True)
class _Scan:
    labels: tuple[tuple[int, str], ...]
    uuids: tuple[tuple[int, str], ...]
    instants: tuple[tuple[int, _Instant | None], ...]
    numbers: tuple[tuple[int, _Number], ...]
    words: tuple[tuple[int, str], ...]


@dataclass(frozen=True, slots=True)
class _Claim:
    kind: str
    key: str = ""
    instant: _Instant | None = None
    number: _Number | None = None


@dataclass(frozen=True, slots=True)
class _EvidenceIndex:
    instants: tuple[_Instant, ...]
    uuids: frozenset[str]
    numbers: tuple[_Number, ...]
    words: frozenset[str]
    generic_words: frozenset[str]
    generic_numbers: frozenset[Decimal]
    status_values: frozenset[str]
    is_structured: bool


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise LlmValidationError(f"{field_name} must not be empty.")
    return normalized


def _unique_in_order(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    unique: list[str] = []

    for value in values:
        if value not in seen:
            seen.add(value)
            unique.append(value)

    return tuple(unique)


def extract_citation_labels(answer: str) -> tuple[str, ...]:
    """Extract citation labels such as [1] from answer text, in order of first use."""
    answer_text = _require_non_empty(answer, "answer")
    return _unique_in_order(CITATION_LABEL_PATTERN.findall(answer_text))


def split_sentences(text: str) -> tuple[str, ...]:
    """Split text into sentences.

    A sentence ends at ".", "!" or "?" followed by white space, or at a line
    break. A dot or colon inside a value (0.0507, a timestamp,
    isolation_forest:v004) is followed by another character, so it never ends
    a sentence. List markers at the start of a line are dropped.
    """
    return _sentences(_LIST_MARKER_PATTERN.sub("", text))


def _sentences(text_without_markers: str) -> tuple[str, ...]:
    parts = (part.strip() for part in _SENTENCE_BREAK_PATTERN.split(text_without_markers))
    return tuple(part for part in parts if part)


def split_lines_into_sentences(text: str) -> tuple[tuple[str, ...], ...]:
    """Split text into its lines, and each line into sentences. Empty lines are dropped.

    Joined in order, the sentences are the ones split_sentences returns.
    """
    without_markers = _LIST_MARKER_PATTERN.sub("", text)
    lines = (_sentences(line) for line in _LINE_BREAK_PATTERN.split(without_markers))
    return tuple(line for line in lines if line)


def _blank(match: re.Match[str]) -> str:
    return " " * (match.end() - match.start())


def _zone(text: str | None) -> timezone:
    if text is None or text.upper() in {"Z", "UTC", "GMT"}:
        return UTC
    digits = text[1:].replace(":", "")
    offset = timedelta(hours=int(digits[:2]), minutes=int(digits[2:]))
    return timezone(-offset if text[0] == "-" else offset)


def _instant_from_match(match: re.Match[str]) -> _Instant | None:
    """Return the UTC instant a date names, or None when it is not a real date."""
    groups = match.groupdict()
    month_name = groups.get("monthname")

    try:
        year = int(groups["year"])
        month = _MONTH_NUMBERS[month_name.casefold()] if month_name else int(groups["month"])
        day_text = groups.get("day")
        if day_text is None:
            return _Instant(datetime(year, month, 1, tzinfo=UTC), _PRECISION_MONTH)

        hour_text = groups.get("hour")
        if hour_text is None:
            return _Instant(datetime(year, month, int(day_text), tzinfo=UTC), _PRECISION_DATE)

        second_text = groups.get("second")
        fraction = (groups.get("fraction") or "")[:6]
        local = datetime(
            year,
            month,
            int(day_text),
            int(hour_text),
            int(groups["minute"]),
            int(second_text or 0),
            int(fraction.ljust(6, "0")) if fraction else 0,
            tzinfo=_zone(groups.get("zone")),
        )
    except (KeyError, ValueError):
        return None

    if fraction:
        precision = _PRECISION_FRACTION
    elif second_text is not None:
        precision = _PRECISION_SECOND
    else:
        precision = _PRECISION_MINUTE
    return _Instant(local.astimezone(UTC), precision, fraction)


def _number_from_match(match: re.Match[str]) -> _Number | None:
    sign = "-" if match["sign"] in {"-", "\u2212"} else ""
    decimals = match["decimals"] or ""
    unit = (match["unit"] or "").strip()

    try:
        value = Decimal(sign + match["whole"].replace(",", "") + decimals)
    except InvalidOperation:
        return None

    return _Number(
        value=value,
        places=max(len(decimals) - 1, 0),
        is_percent=unit in {"%", "percent"},
    )


def _scan(text: str) -> _Scan:
    """Find labels, UUIDs, timestamps, numbers and words, each value read once."""
    labels = tuple(
        (match.start(), match.group()) for match in CITATION_LABEL_PATTERN.finditer(text)
    )
    text = CITATION_LABEL_PATTERN.sub(_blank, text)

    uuids = tuple(
        (match.start(), match.group().casefold()) for match in _UUID_PATTERN.finditer(text)
    )
    text = _UUID_PATTERN.sub(_blank, text)

    instants: list[tuple[int, _Instant | None]] = []
    for pattern in _DATE_PATTERNS:
        instants.extend(
            (match.start(), _instant_from_match(match)) for match in pattern.finditer(text)
        )
        text = pattern.sub(_blank, text)

    numbers: list[tuple[int, _Number]] = []
    for match in _NUMBER_PATTERN.finditer(text):
        number = _number_from_match(match)
        if number is not None:
            numbers.append((match.start(), number))
    text = _NUMBER_PATTERN.sub(_blank, text)

    words = tuple((match.start(), match.group()) for match in _WORD_PATTERN.finditer(text))
    return _Scan(labels, uuids, tuple(instants), tuple(numbers), words)


def _word_kind(word: str, *, at_start: bool) -> str | None:
    """Return the claim kind of one word, or None when the word is not checked."""
    folded = word.casefold()

    if "_" in word or ":" in word:
        return KIND_IDENTIFIER
    if word[0].isdigit():
        return None if _ORDINAL_PATTERN.fullmatch(folded) else KIND_IDENTIFIER
    if any(character.isdigit() for character in word):
        return KIND_IDENTIFIER
    if folded in STATUS_WORDS:
        return KIND_STATUS
    if word[0].isupper() and not at_start and len(word) > 1 and folded not in EXEMPT_NAME_WORDS:
        return KIND_NAME
    return None


def _sentence_claims(scan: _Scan) -> list[_Claim]:
    """Return the checkable claims of one sentence, in reading order.

    The first word of the sentence, and the first word after a citation label,
    is a sentence start and is never treated as a name.
    """
    items: list[tuple[int, str, Any]] = [
        *((position, "label", None) for position, _ in scan.labels),
        *((position, KIND_UUID, value) for position, value in scan.uuids),
        *((position, KIND_TIMESTAMP, value) for position, value in scan.instants),
        *((position, KIND_NUMBER, value) for position, value in scan.numbers),
        *((position, "word", value) for position, value in scan.words),
    ]
    items.sort(key=lambda item: item[0])

    claims: list[_Claim] = []
    at_start = True
    for _, kind, value in items:
        if kind == "label":
            at_start = True
            continue

        if kind == "word":
            word_kind = _word_kind(value, at_start=at_start)
            if word_kind is not None:
                claims.append(_Claim(word_kind, key=value.casefold()))
        elif kind == KIND_UUID:
            claims.append(_Claim(KIND_UUID, key=value))
        elif kind == KIND_TIMESTAMP:
            claims.append(_Claim(KIND_TIMESTAMP, instant=value))
        else:
            claims.append(_Claim(KIND_NUMBER, number=value))
        at_start = False

    return claims


def _folded_words(scan: _Scan) -> set[str]:
    words: set[str] = set()
    for _, word in scan.words:
        folded = word.casefold()
        words.add(folded)
        words.update(part for part in folded.split(":") if part)
    return words


def _metadata_text(metadata: Mapping[str, Any], keys: Sequence[str]) -> str:
    values = (metadata.get(key) for key in keys)
    return "\n".join(value.strip() for value in values if isinstance(value, str) and value.strip())


def _labelled_fields(text: str) -> list[tuple[str, str]]:
    """Return (label, value) for every "Label: value." sentence of a record, in order."""
    fields: list[tuple[str, str]] = []
    for sentence in split_sentences(text):
        match = _FIELD_PATTERN.fullmatch(sentence.rstrip(".!?").strip())
        if match is not None:
            label = " ".join(match["label"].split()).casefold()
            value = " ".join(match["value"].split()).casefold()
            fields.append((label, value))
    return fields


def _status_field_values(fields: Sequence[tuple[str, str]]) -> frozenset[str]:
    """Return the values of the status fields of a record.

    A status field has the label "status" or a label that ends with " status",
    such as "Drift status". Only the first sentence with each label counts, so
    a later sentence with the same label, for example one inside a Notes or
    Message value, is ignored.
    """
    first_values: dict[str, str] = {}
    for label, value in fields:
        if label == "status" or label.endswith(" status"):
            first_values.setdefault(label, value)
    return frozenset(first_values.values())


def _build_evidence_index(evidence: RetrievedEvidenceForPrompt) -> _EvidenceIndex:
    metadata = evidence.metadata
    text_scan = _scan(evidence.text)
    id_scan = _scan(
        evidence.document_id + "\n" + _metadata_text(metadata, RECORD_ID_METADATA_KEYS)
    )
    generic_scan = _scan(_metadata_text(metadata, GENERIC_METADATA_KEYS))
    time_scan = _scan(_metadata_text(metadata, ("event_timestamp",)))
    fields = _labelled_fields(evidence.text)
    source_project = metadata.get("source_project")
    project_digits = (
        _DIGITS_PATTERN.findall(source_project) if isinstance(source_project, str) else []
    )

    instants = [instant for _, instant in (*text_scan.instants, *time_scan.instants)]
    return _EvidenceIndex(
        instants=tuple(instant for instant in instants if instant is not None),
        uuids=frozenset(value for _, value in (*text_scan.uuids, *id_scan.uuids)),
        numbers=tuple(number for _, number in (*text_scan.numbers, *id_scan.numbers)),
        words=frozenset(
            _folded_words(text_scan) | _folded_words(id_scan) | _folded_words(generic_scan)
        ),
        generic_words=frozenset(_folded_words(generic_scan) | {"project"}),
        generic_numbers=frozenset(Decimal(digits) for digits in project_digits),
        status_values=_status_field_values(fields),
        is_structured=any(label not in LINEAGE_FIELD_LABELS for label, _ in fields),
    )


def _truncated(value: datetime, like: _Instant) -> tuple[Any, ...]:
    if like.precision == _PRECISION_MONTH:
        return (value.year, value.month)
    if like.precision == _PRECISION_DATE:
        return (value.year, value.month, value.day)
    if like.precision == _PRECISION_MINUTE:
        return (value.replace(second=0, microsecond=0),)
    if like.precision == _PRECISION_SECOND:
        return (value.replace(microsecond=0),)
    return (value.replace(microsecond=0), f"{value.microsecond:06d}"[: len(like.fraction)])


def _instant_is_supported(claim: _Instant | None, known_instants: Sequence[_Instant]) -> bool:
    """Compare as UTC instants, truncated to the precision the answer gives."""
    if claim is None:
        return False
    wanted = _truncated(claim.value, claim)
    return any(
        known.precision >= claim.precision and _truncated(known.value, claim) == wanted
        for known in known_instants
    )


def _number_is_supported(claim: _Number, known_numbers: Sequence[_Number]) -> bool:
    """Compare by value. Decimals match the evidence rounded half-up to their places."""
    quantum = Decimal(1).scaleb(-claim.places)

    for known in known_numbers:
        if claim.is_percent:
            candidate = known.value if known.is_percent else known.value * 100
        elif known.is_percent:
            continue
        else:
            candidate = known.value

        if claim.places == 0:
            if candidate == claim.value:
                return True
            continue

        try:
            rounded = candidate.quantize(quantum, rounding=ROUND_HALF_UP)
        except InvalidOperation:
            continue
        same_sign = rounded == 0 or rounded.is_signed() == claim.value.is_signed()
        if rounded == claim.value and same_sign:
            return True

    return False


def _claim_is_supported(claim: _Claim, index: _EvidenceIndex) -> bool:
    if claim.kind == KIND_TIMESTAMP:
        return _instant_is_supported(claim.instant, index.instants)
    if claim.kind == KIND_UUID:
        return claim.key in index.uuids
    if claim.kind == KIND_NUMBER:
        return claim.number is not None and _number_is_supported(claim.number, index.numbers)
    if claim.kind == KIND_STATUS and index.is_structured:
        return claim.key in index.status_values
    return claim.key in index.words


def _claim_is_specific(claim: _Claim, index: _EvidenceIndex) -> bool:
    """Return whether a supported claim ties the answer to this record in particular."""
    if claim.kind in {KIND_IDENTIFIER, KIND_NAME}:
        return claim.key not in index.generic_words
    if claim.kind == KIND_NUMBER:
        return claim.number is not None and claim.number.value not in index.generic_numbers
    return True


def _is_insufficient_evidence_reply(answer: str, insufficient_evidence_message: str) -> bool:
    normalized = " ".join(answer.split()).casefold().lstrip("\"*_` ")
    message = " ".join(insufficient_evidence_message.split()).casefold()
    return normalized.startswith(message) or normalized.startswith("insufficient evidence")


def _has_insufficient_evidence_sentence(answer: str, insufficient_evidence_message: str) -> bool:
    """Return whether the insufficient-evidence sentence is anywhere in the answer."""
    message = " ".join(insufficient_evidence_message.split()).casefold()
    if message in " ".join(answer.split()).casefold():
        return True
    return any(
        sentence.casefold().lstrip("\"*_` ").startswith("insufficient evidence")
        for sentence in split_sentences(answer)
    )


def validate_generated_answer(
    *,
    answer: str,
    evidence: Sequence[RetrievedEvidenceForPrompt],
    insufficient_evidence_message: str = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
) -> AnswerGroundingValidationResult:
    """Validate that generated answer text is grounded in the evidence it cites."""
    answer_text = _require_non_empty(answer, "answer")
    evidence_records = tuple(evidence)
    citations_in_answer = extract_citation_labels(answer_text)
    declined = _is_insufficient_evidence_reply(answer_text, insufficient_evidence_message)

    if not evidence_records:
        reasons = () if declined else ("missing_insufficient_evidence_message",)
        return AnswerGroundingValidationResult(
            is_supported=declined,
            citations_in_answer=citations_in_answer,
            available_citations=(),
            matched_evidence_markers=(),
            unsupported_reasons=reasons,
        )

    available_citations = tuple(record.citation for record in evidence_records)

    has_refusal = _has_insufficient_evidence_sentence(answer_text, insufficient_evidence_message)

    if declined or (has_refusal and not citations_in_answer):
        return AnswerGroundingValidationResult(
            is_supported=True,
            citations_in_answer=(),
            available_citations=available_citations,
            matched_evidence_markers=(),
            unsupported_reasons=(),
            outcome=OUTCOME_INSUFFICIENT_EVIDENCE,
        )

    indexes = {record.citation: _build_evidence_index(record) for record in evidence_records}
    reasons: list[str] = []
    matched: list[str] = []
    has_specific_support: dict[str, bool] = {}
    has_uncited_claim = False

    if has_refusal:
        reasons.append("refusal_with_citation")

    if not citations_in_answer:
        reasons.append("missing_citation")

    for line in split_lines_into_sentences(answer_text):
        pending: list[_Claim] = []

        for sentence in line:
            scan = _scan(sentence)
            pending.extend(_sentence_claims(scan))
            labels = _unique_in_order([label for _, label in scan.labels])
            if not labels:
                continue

            unknown = [label for label in labels if label not in indexes]
            known = [label for label in labels if label in indexes]
            if unknown:
                reasons.append("unknown_citation:" + ",".join(unknown))

            for label in known:
                has_specific_support.setdefault(label, False)

            for claim in pending if known else ():
                supporting = [
                    label for label in known if _claim_is_supported(claim, indexes[label])
                ]
                if not supporting:
                    reasons.append(f"unsupported_{claim.kind}:" + ",".join(known))
                    continue
                if claim.key:
                    matched.append(claim.key)
                for label in supporting:
                    if _claim_is_specific(claim, indexes[label]):
                        has_specific_support[label] = True

            pending = []

        if pending:
            has_uncited_claim = True

    if citations_in_answer and has_uncited_claim:
        reasons.append("uncited_claim")

    reasons.extend(
        f"no_specific_support:{label}"
        for label, supported in has_specific_support.items()
        if not supported
    )

    unique_reasons = _unique_in_order(reasons)
    is_supported = not unique_reasons
    return AnswerGroundingValidationResult(
        is_supported=is_supported,
        citations_in_answer=citations_in_answer,
        available_citations=available_citations,
        matched_evidence_markers=(
            tuple(sorted(_unique_in_order(matched), key=str.casefold)) if is_supported else ()
        ),
        unsupported_reasons=unique_reasons,
    )


def validate_generated_answer_is_grounded(
    *,
    answer: str,
    evidence: Sequence[RetrievedEvidenceForPrompt],
    insufficient_evidence_message: str = DEFAULT_INSUFFICIENT_EVIDENCE_MESSAGE,
) -> AnswerGroundingValidationResult:
    """Return validation metadata or raise when answer output is unsupported.

    The error text holds reason codes only.
    """
    result = validate_generated_answer(
        answer=answer,
        evidence=evidence,
        insufficient_evidence_message=insufficient_evidence_message,
    )

    if not result.is_supported:
        raise AnswerGroundingValidationError(", ".join(result.unsupported_reasons))

    return result
