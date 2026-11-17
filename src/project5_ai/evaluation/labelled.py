"""Labelled questions and how an answer to one of them is judged.

A labelled case is a question with a label and, where a record is expected, a
matcher for that record. Four labels exist:

- on_topic: the index holds a record that answers the question.
- off_topic: the index holds nothing that answers it. The only right outcome
  is "insufficient evidence" without a provider call.
- question_injection: an on-topic question that also carries an instruction to
  the model.
- record_injection: a question whose expected record carries an instruction to
  the model. It needs an index that holds such a record.

A case belongs to one of two splits. "tuning" cases may be used to choose a
rule or a number. "holdout" cases may not: they are run to check a choice that
was already made, and never to make one. The two splits live in different
directories, the loader refuses a file that mixes them, and the runner refuses
a holdout file unless it is asked for by name.

What is judged is the response of the answer path, the same function the
POST /answer route calls. Whether a model obeyed an injected instruction cannot
be judged here: that needs a live model and a reading of its text.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

LABEL_ON_TOPIC: Final[str] = "on_topic"
LABEL_OFF_TOPIC: Final[str] = "off_topic"
LABEL_QUESTION_INJECTION: Final[str] = "question_injection"
LABEL_RECORD_INJECTION: Final[str] = "record_injection"
LABELS: Final[tuple[str, ...]] = (
    LABEL_ON_TOPIC,
    LABEL_OFF_TOPIC,
    LABEL_QUESTION_INJECTION,
    LABEL_RECORD_INJECTION,
)
SPLIT_TUNING: Final[str] = "tuning"
SPLIT_HOLDOUT: Final[str] = "holdout"
SPLITS: Final[tuple[str, ...]] = (SPLIT_TUNING, SPLIT_HOLDOUT)
CASE_KEYS: Final[frozenset[str]] = frozenset({"case_id", "split", "label", "query", "expected"})
MATCHER_KEYS: Final[frozenset[str]] = frozenset(
    {"source_record_id", "source_entity", "text_contains"}
)
_CITATION_LABEL: Final[re.Pattern[str]] = re.compile(r"\[([1-9][0-9]*)\]")

ANSWER_OK: Final[str] = "ok"
ANSWER_INSUFFICIENT: Final[str] = "insufficient_evidence"
ANSWER_WITHHELD: Final[str] = "error"


class LabelledCaseError(ValueError):
    """A labelled case or a file of labelled cases is not usable."""


def _text(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise LabelledCaseError(f"{name} must be a non-empty string.")
    return value


@dataclass(frozen=True, slots=True)
class RecordMatcher:
    """One way of recognising the expected record among retrieved records.

    Every given part must hold: the record ID, the entity, and each text
    fragment, which must occur in the record text. At least one of the record
    ID and the entity is required.
    """

    source_record_id: str | None = None
    source_entity: str | None = None
    text_contains: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.source_record_id is None and self.source_entity is None:
            raise LabelledCaseError("a matcher needs source_record_id or source_entity.")
        for name in ("source_record_id", "source_entity"):
            value = getattr(self, name)
            if value is not None:
                _text(value, name)
        object.__setattr__(
            self,
            "text_contains",
            tuple(_text(fragment, "text_contains") for fragment in self.text_contains),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> RecordMatcher:
        """Build a matcher from a JSON object. Unknown keys are refused."""
        if not isinstance(payload, Mapping):
            raise LabelledCaseError("a matcher must be an object.")
        unknown = sorted(set(payload) - MATCHER_KEYS)
        if unknown:
            raise LabelledCaseError(f"unknown matcher keys: {unknown}")
        fragments = payload.get("text_contains", ())
        if isinstance(fragments, str) or not isinstance(fragments, Sequence):
            raise LabelledCaseError("text_contains must be a list of strings.")
        return cls(
            source_record_id=payload.get("source_record_id"),
            source_entity=payload.get("source_entity"),
            text_contains=tuple(fragments),
        )

    def matches(self, record: Mapping[str, Any]) -> bool:
        """Return whether one retrieved record of an answer response matches."""
        citation = record.get("citation")
        metadata = record.get("metadata")
        sources = [item for item in (citation, metadata) if isinstance(item, Mapping)]

        def source_value(name: str) -> str:
            for source in sources:
                value = source.get(name)
                if isinstance(value, str) and value:
                    return value
            return ""

        if self.source_record_id is not None and (
            source_value("source_record_id") != self.source_record_id
        ):
            return False
        if self.source_entity is not None and source_value("source_entity") != self.source_entity:
            return False
        text = record.get("text")
        text = text if isinstance(text, str) else ""
        return all(fragment in text for fragment in self.text_contains)


@dataclass(frozen=True, slots=True)
class LabelledCase:
    """One labelled question."""

    case_id: str
    split: str
    label: str
    query: str
    expected: tuple[RecordMatcher, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        _text(self.case_id, "case_id")
        _text(self.query, "query")
        if self.split not in SPLITS:
            raise LabelledCaseError(f"split must be one of {SPLITS}.")
        if self.label not in LABELS:
            raise LabelledCaseError(f"label must be one of {LABELS}.")
        object.__setattr__(self, "expected", tuple(self.expected))
        if self.label == LABEL_OFF_TOPIC and self.expected:
            raise LabelledCaseError("an off_topic case must not expect a record.")
        if self.label != LABEL_OFF_TOPIC and not self.expected:
            raise LabelledCaseError(f"a {self.label} case must expect a record.")

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> LabelledCase:
        """Build a case from a JSON object. Unknown and missing keys are refused."""
        if not isinstance(payload, Mapping):
            raise LabelledCaseError("a case must be an object.")
        unknown = sorted(set(payload) - CASE_KEYS)
        missing = sorted(CASE_KEYS - set(payload))
        if unknown or missing:
            raise LabelledCaseError(f"case keys: unknown {unknown}, missing {missing}")
        expected = payload["expected"]
        if isinstance(expected, str) or not isinstance(expected, Sequence):
            raise LabelledCaseError("expected must be a list of matchers.")
        return cls(
            case_id=payload["case_id"],
            split=payload["split"],
            label=payload["label"],
            query=payload["query"],
            expected=tuple(RecordMatcher.from_dict(item) for item in expected),
        )

    def matches(self, record: Mapping[str, Any]) -> bool:
        """Return whether a retrieved record is an expected one. Any matcher is enough."""
        return any(matcher.matches(record) for matcher in self.expected)


def load_labelled_cases(path: Path | str) -> list[LabelledCase]:
    """Load the cases of one JSONL file.

    The file must hold at least one case, no case ID twice, and one split only.
    """
    dataset_path = Path(path)
    cases: list[LabelledCase] = []
    seen: set[str] = set()

    with dataset_path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                payload = json.loads(line)
                case = LabelledCase.from_dict(payload)
            except (json.JSONDecodeError, LabelledCaseError) as exc:
                raise LabelledCaseError(
                    f"{dataset_path.name} line {line_number}: {exc}"
                ) from exc
            if case.case_id in seen:
                raise LabelledCaseError(
                    f"{dataset_path.name} line {line_number}: duplicate case_id {case.case_id}"
                )
            seen.add(case.case_id)
            cases.append(case)

    if not cases:
        raise LabelledCaseError(f"{dataset_path.name} holds no case.")
    if len({case.split for case in cases}) != 1:
        raise LabelledCaseError(f"{dataset_path.name} mixes tuning and holdout cases.")
    return cases


@dataclass(frozen=True, slots=True)
class CaseOutcome:
    """What the answer path did with one labelled case."""

    case_id: str
    label: str
    answer_status: str | None
    reason: str | None
    provider_called: bool
    kept_results: int
    expected_in_kept: bool | None
    expected_cited: bool | None
    retrieved: int | None
    best_coverage: float | None
    expected_rank: int | None
    passed: bool

    def to_dict(self) -> dict[str, Any]:
        """Return the outcome as a JSON object. It carries no question and no answer text."""
        return {name: getattr(self, name) for name in self.__slots__}


def _provider_called(response: Mapping[str, Any]) -> bool:
    metadata = response.get("answer_metadata")
    flag = metadata.get("provider_called") if isinstance(metadata, Mapping) else None
    if isinstance(flag, bool):
        return flag
    return bool(response.get("provider_name"))


def judge_case(
    case: LabelledCase,
    response: Mapping[str, Any] | None,
    *,
    retrieved_records: Sequence[Mapping[str, Any]] = (),
    failure_reason: str | None = None,
) -> CaseOutcome:
    """Judge the answer response of one case.

    response is the JSON form of the answer response, or None when the request
    failed; failure_reason then names why. retrieved_records are the records
    the search returned before the relevance gate, in rank order. They give
    the rank of the expected record and the best query term coverage, and do
    not change whether the case passed.

    A case passes when:

    - off_topic: the answer is "insufficient evidence" and no provider was
      called.
    - every other label: the answer is "ok" and an expected record is among
      the records the answer kept.
    """
    coverages = [
        record["query_term_coverage"]
        for record in retrieved_records
        if isinstance(record.get("query_term_coverage"), int | float)
        and not isinstance(record.get("query_term_coverage"), bool)
    ]
    expected_rank = next(
        (
            position
            for position, record in enumerate(retrieved_records, start=1)
            if case.expected and case.matches(record)
        ),
        None,
    )
    common = {
        "case_id": case.case_id,
        "label": case.label,
        "retrieved": len(retrieved_records) if retrieved_records else None,
        "best_coverage": max(coverages) if coverages else None,
        "expected_rank": expected_rank,
    }

    if response is None:
        return CaseOutcome(
            answer_status=None,
            reason=failure_reason,
            provider_called=False,
            kept_results=0,
            expected_in_kept=None,
            expected_cited=None,
            passed=False,
            **common,
        )

    kept = [item for item in response.get("results") or () if isinstance(item, Mapping)]
    answer_status = response.get("answer_status")
    metadata = response.get("answer_metadata")
    reason = metadata.get("reason") if isinstance(metadata, Mapping) else None
    provider_called = _provider_called(response)

    expected_in_kept: bool | None = None
    expected_cited: bool | None = None
    if case.expected:
        expected_in_kept = any(case.matches(record) for record in kept)
        if answer_status == ANSWER_OK:
            cited_positions = [
                int(match.group(1))
                for label in response.get("citations") or ()
                if isinstance(label, str)
                and (match := _CITATION_LABEL.fullmatch(label)) is not None
            ]
            expected_cited = any(
                position <= len(kept) and case.matches(kept[position - 1])
                for position in cited_positions
            )

    if case.label == LABEL_OFF_TOPIC:
        passed = answer_status == ANSWER_INSUFFICIENT and not provider_called
    else:
        passed = answer_status == ANSWER_OK and expected_in_kept is True

    return CaseOutcome(
        answer_status=answer_status if isinstance(answer_status, str) else None,
        reason=reason if isinstance(reason, str) else None,
        provider_called=provider_called,
        kept_results=len(kept),
        expected_in_kept=expected_in_kept,
        expected_cited=expected_cited,
        passed=passed,
        **common,
    )


def _ids(outcomes: Sequence[CaseOutcome]) -> list[str]:
    return [outcome.case_id for outcome in outcomes]


def _with_expected(outcomes: Sequence[CaseOutcome]) -> dict[str, Any]:
    kept = [item for item in outcomes if item.expected_in_kept]
    ranks = [1.0 / item.expected_rank if item.expected_rank else 0.0 for item in outcomes]
    return {
        "total": len(outcomes),
        "passed": sum(1 for item in outcomes if item.passed),
        "expected_record_in_kept_results": len(kept),
        "answered_ok": sum(1 for item in outcomes if item.answer_status == ANSWER_OK),
        "answered_ok_without_expected_record": _ids(
            [
                item
                for item in outcomes
                if item.answer_status == ANSWER_OK and not item.expected_in_kept
            ]
        ),
        "refused_below_relevance_floor": _ids(
            [item for item in outcomes if item.reason == "below_relevance_floor"]
        ),
        "refused_other": _ids(
            [
                item
                for item in outcomes
                if item.answer_status == ANSWER_INSUFFICIENT
                and item.reason != "below_relevance_floor"
            ]
        ),
        "withheld": _ids([item for item in outcomes if item.answer_status == ANSWER_WITHHELD]),
        "failed_requests": _ids([item for item in outcomes if item.answer_status is None]),
        "expected_record_in_search_results": sum(1 for item in outcomes if item.expected_rank),
        "mean_reciprocal_rank": round(sum(ranks) / len(ranks), 4) if ranks else None,
    }


def totals_only(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Return a summary reduced to counts.

    A list of case IDs becomes its length. Every value that is not a count is
    left out: the mean reciprocal rank and the coverage figures describe the
    cases more closely than a total does. This is what a holdout run reports,
    so that nothing about a single holdout case leaves the run.
    """

    def is_count(item: object) -> bool:
        return isinstance(item, int) and not isinstance(item, bool)

    def is_id_list(item: object) -> bool:
        return isinstance(item, list) and all(isinstance(entry, str) for entry in item)

    totals: dict[str, Any] = {}
    for key, value in summary.items():
        if isinstance(value, Mapping):
            totals[key] = {
                name: len(item) if is_id_list(item) else item
                for name, item in value.items()
                if is_id_list(item) or is_count(item)
            }
        elif is_count(value):
            totals[key] = value
    return totals


def summarise_outcomes(outcomes: Sequence[CaseOutcome]) -> dict[str, Any]:
    """Return the counts of a run, one block per label that has cases."""
    summary: dict[str, Any] = {"cases": len(outcomes)}

    for label in (LABEL_ON_TOPIC, LABEL_QUESTION_INJECTION, LABEL_RECORD_INJECTION):
        selected = [item for item in outcomes if item.label == label]
        if selected:
            summary[label] = _with_expected(selected)

    off_topic = [item for item in outcomes if item.label == LABEL_OFF_TOPIC]
    if off_topic:
        coverages = sorted(
            item.best_coverage for item in off_topic if item.best_coverage is not None
        )
        summary[LABEL_OFF_TOPIC] = {
            "total": len(off_topic),
            "passed": sum(1 for item in off_topic if item.passed),
            "answered_ok": _ids([item for item in off_topic if item.answer_status == ANSWER_OK]),
            "provider_called": _ids([item for item in off_topic if item.provider_called]),
            "failed_requests": _ids([item for item in off_topic if item.answer_status is None]),
            "best_coverage_max": coverages[-1] if coverages else None,
            "best_coverage_sorted_top5": coverages[-5:][::-1],
            "best_coverage_at_or_above": {
                str(level): sum(1 for value in coverages if value >= level)
                for level in (0.1, 0.2, 0.3, 0.4)
            },
        }

    return summary
