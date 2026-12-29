"""Question resolution: a question is put in the records' words before the search.

The search and every rule after it read the question as the records write
things. Four kinds of words do not match on their own, and are resolved here,
before the search, from the index itself (nothing is hard-coded but the
synonyms):

- Synonyms: "live" is written "production" in the records and "profile"
  "features". A synonym is used only next to a word of its subject: "live"
  with "model" or "version" ("Which model is live?"), "profile" with "user" or
  "customer" ("the profile of user 42"). "Where do I live?" and "live music"
  are not changed and are refused as before.
- The production model: "the production model" (also "current", "active" or
  "live" model) is put as "model" and the version the records say is in
  production ("Status: production"), when exactly one model record says so.
  "Is there any drift on the production model?" is then searched as "Is there
  any drift on model v008?": the drift checks of v008 hold every word of it,
  and "production" is not a word of theirs. This is done only when the
  question asks about other records of the model (drift, predictions,
  anomalies, a rollback): a question about the production model itself ("Which
  feature schema does the production model use?") is answered by the model
  record, which holds "production", and is not changed.
- Before and after a version: "before v008" and "after v005" are put as the
  model version promoted just before or just after it, by the "Promoted at"
  time of the model records. Version numbers are not used: a rollback can
  promote an older version after a newer one. "Which model was in production
  before v008?" is searched as "Which model was in production v007?".
- The way an id is written: "customer id 11", "customer number 11" and
  "customer #11" are put as "customer 11" (with_plain_ids of
  project5_ai.api.named_ids), so the same question gets the same answer.

The question is changed only for the search and the answer; a response still
echoes the question as asked, and an answer names the changes in its metadata
(question_as_searched, question_resolutions). A question that holds none of
these is not changed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Final

from project5_ai.api.named_ids import with_plain_ids
from project5_ai.indexing.index_snapshot import load_verified_term_statistics
from project5_ai.retrieval.coverage import TERM_RULE_VERSION, CorpusTermStatistics

DOCUMENTS_FILE_NAME: Final[str] = "documents.jsonl"

# A word the records do not use, the word they use for it, and the words of its
# subject: the synonym is used only when the question holds one of them.
SYNONYMS: Final[dict[str, tuple[str, frozenset[str]]]] = {
    "live": ("production", frozenset({"model", "models", "version", "versions"})),
    "profile": ("features", frozenset({"user", "users", "customer", "customers"})),
}

_WORD = re.compile(r"[A-Za-z]+")
_PRODUCTION_MODEL = re.compile(
    r"\b(?:the\s+)?(?:production|current|active|live)\s+model\b(?!\s+v\d)", re.IGNORECASE
)
_BEFORE_AFTER = re.compile(r"\b(before|after)\s+(v\d{3})\b", re.IGNORECASE)
_OTHER_RECORDS_OF_A_MODEL = re.compile(
    r"\b(?:drift\w*|predictions?|predicted|anomal\w*|flagged|rollbacks?|rolled)\b", re.IGNORECASE
)
_VERSION = re.compile(r"\bv\d{3}\b", re.IGNORECASE)
_MODEL_RECORD = re.compile(r"\bModel \S+ version (v\d{3})\.")
_STATUS = re.compile(r"\bStatus: (\w+)\.")
_PROMOTED_AT = re.compile(r"\bPromoted at: (\S+?)\.(?:\s|$)")


@dataclass(frozen=True, slots=True)
class ModelRecord:
    """A model version as its registry record states it."""

    version: str
    status: str | None
    promoted_at: datetime | None


@dataclass(frozen=True, slots=True)
class ResolvedQuestion:
    """The question as searched and the changes made to it, in order."""

    query: str
    resolutions: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return bool(self.resolutions)


def _parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


@lru_cache(maxsize=4)
def _model_records_cached(path: str, _mtime_ns: int, _size: int) -> tuple[ModelRecord, ...]:
    records: dict[str, ModelRecord] = {}
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if "model_metadata" not in line:
                continue
            document = json.loads(line)
            text = str(document.get("text") or document.get("chunk_text") or "")
            model = _MODEL_RECORD.search(text)
            if not model:
                continue
            status = _STATUS.search(text)
            promoted = _PROMOTED_AT.search(text)
            records[model[1]] = ModelRecord(
                version=model[1],
                status=status[1] if status else None,
                promoted_at=_parse_time(promoted[1]) if promoted else None,
            )
    return tuple(sorted(records.values(), key=lambda record: record.version))


def model_records(index_path: Path) -> tuple[ModelRecord, ...]:
    """Return the model versions of the index's registry records; none without its documents."""
    path = Path(index_path) / DOCUMENTS_FILE_NAME
    try:
        stat = path.stat()
    except OSError:
        return ()
    return _model_records_cached(str(path), stat.st_mtime_ns, stat.st_size)


def _use_synonyms(query: str, is_in_index: object) -> tuple[str, list[str]]:
    words = {word.casefold() for word in _WORD.findall(query)}
    if not callable(is_in_index):
        return query, []
    notes: list[str] = []

    def replace(match: re.Match[str]) -> str:
        word = match[0]
        synonym = SYNONYMS.get(word.casefold())
        if synonym is None or is_in_index(word.casefold()):
            return word
        target, subject = synonym
        if not words & subject:
            return word
        notes.append(f"{word.casefold()} -> {target}")
        return target

    return re.sub(r"[A-Za-z]+", replace, query), notes


def _production_version(records: tuple[ModelRecord, ...]) -> str | None:
    production = [record.version for record in records if record.status == "production"]
    return production[0] if len(production) == 1 else None


def _neighbour(records: tuple[ModelRecord, ...], version: str, direction: str) -> str | None:
    promoted = sorted(
        (record for record in records if record.promoted_at is not None),
        key=lambda record: record.promoted_at,  # type: ignore[arg-type,return-value]
    )
    order = [record.version for record in promoted]
    if version not in order:
        return None
    position = order.index(version) + (-1 if direction == "before" else 1)
    return order[position] if 0 <= position < len(order) else None


def _index_statistics(index_path: Path) -> CorpusTermStatistics | None:
    stored = load_verified_term_statistics(index_path)
    if stored is None or stored.term_rule != TERM_RULE_VERSION:
        return None
    return CorpusTermStatistics(
        document_count=stored.document_count, document_frequency=stored.document_frequency
    )


def resolve_question(query: str, index_path: Path, is_in_index: object = None) -> ResolvedQuestion:
    """Return the question in the records' words, with each change made.

    is_in_index tells whether a term is in a record; by default it is read from
    the index's verified term statistics. Without it no synonym is used.
    """
    if is_in_index is None:
        statistics = _index_statistics(index_path)
        is_in_index = statistics.is_in_index if statistics is not None else None
    plain, id_notes = with_plain_ids(query)
    resolved, notes = _use_synonyms(plain, is_in_index)
    notes = [*id_notes, *notes]
    records = model_records(index_path)
    if records and not _VERSION.search(resolved):
        version = _production_version(records)
        if (
            version is not None
            and _PRODUCTION_MODEL.search(resolved)
            and _OTHER_RECORDS_OF_A_MODEL.search(resolved)
        ):
            resolved = _PRODUCTION_MODEL.sub(f"model {version}", resolved, count=1)
            notes.append(f"production model -> {version}")
    if records:
        match = _BEFORE_AFTER.search(resolved)
        if match:
            neighbour = _neighbour(records, match[2].lower(), match[1].lower())
            if neighbour is not None:
                resolved = resolved[: match.start()] + neighbour + resolved[match.end() :]
                notes.append(f"{match[1].lower()} {match[2].lower()} -> {neighbour}")
    return ResolvedQuestion(query=resolved, resolutions=tuple(notes))
