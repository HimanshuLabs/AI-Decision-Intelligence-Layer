"""The extractive answer provider: the answer is the fields of the records that answer the question.

A language model writes a sentence and can write a false one; the mock
provider only names the top record. This provider writes neither: it quotes,
from the evidence records the service kept, the record that answers the
question and the fields of it that do, each line with the citation label of
its record. Every word of an answer comes from a record, except that a false
field whose label holds a status word is written with "Not" ("Approved for
production: false" as "Not approved for production"), the form the grounding
validator reads as a negation. The answer is checked by the grounding
validator like the answer of any other provider.

How a record and its fields are chosen:

- The question's terms are the terms of the question rule (base forms, word
  forms, joined names; project5_ai.retrieval.coverage). A term weighs its
  inverse document frequency in the index; a term that is in no record weighs
  1, so it can only tip a choice ("finish" and "Training finished at").
- A record names what it is about with its identity: the model version, the
  entity type and id, the user, campaign, product or customer id, the subject
  of a drift check, the sentence of a rollback or a sample event, or the
  description of a summary. The identity is always shown.
- Fields are chosen one at a time: each next field is the one that adds the
  most question weight not yet held, a question word in a field's label
  weighing fully and one in its value only or as a word form half. A later
  field must name a new question word in its label, or add at least 35 percent
  of what the first field added. At most four fields are chosen. On a tie,
  a label that spells out a question word ("Return on ad spend (ROAS)" for
  "ROAS") comes before one that adds qualifiers ("ROAS the ad platform
  reports").
- Some fields (notes, message, latency, dataset ids, prediction source and
  status, event timestamp) answer only when a question word is in their label.
- When no field adds to the question, the record's key field answers it (the
  status of a model or a drift check, the label of a prediction); a record
  without one (a user's features) lists its fields.
- The record that holds the most question weight answers; on a tie, the one
  whose fields name the question most closely, then one that is not the summary
  of a single channel, month or category, then the one that holds the question
  in more of its fields, then the higher ranked.
- A question that names an id is answered from a record that holds it; a
  question that asks about a named id as two kinds of record ("features and
  an anomalous prediction") gets one line from a record of each kind. A
  question that asks about it as one kind ("features") is answered from a
  record of that kind, unless another record that holds the id holds more of
  the question apart from the word that names the kind.
- A question that names several ids of one kind ("customers 11 and 18", "v007
  and v008") gets one line for each of them that a kept record holds, unless
  one record holds them all and answers best.
- The summary of all orders holds three revenues: gross, net, and net after
  refunds. A question that asks for "revenue" and not for one of them gets all
  three, because none of them is the only right one.
- A question with a ranking word (most, top, highest, lowest and the like) is
  answered from a ranking summary when one was kept: its order sentence and
  its first rank. A ranking of the measure the question names comes first.
  When the rankings that fit start at the other end only ("top first" for
  "lowest"), the answer is that there is no record for it.
- A list question (it names no id and has a plural content word, or "any",
  "all" or "list") gets one line per record of the kind of the best record,
  up to five, when the best record is not a summary. Lines that differ only
  in the entity they are about are shown once, unless the question asks for
  the entities.

What it does not do: it does not combine records into a new statement, so a
comparison, a count over rows or an order in time ("before v008") is not
answered beyond the records it quotes; and it quotes the record the search
kept, so a question whose records share its words and not its answer gets a
true quote about something else. The refusal rules before it (relevance
floor, named ids, totals, instructions) are unchanged.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from time import perf_counter
from typing import Any, Final

from project5_ai.api.named_ids import (
    kind_words,
    kinds_asked_for,
    named_ids,
    record_holds,
    record_is_of_kind,
)
from project5_ai.api.totals import (
    is_all_orders_summary_record,
    is_one_group_summary_record,
    is_overall_summary_record,
    is_summary_record,
)
from project5_ai.llm.answer_validation import STATUS_WORDS, split_sentences
from project5_ai.llm.base import (
    LlmFinishReason,
    LlmGenerationRequest,
    LlmGenerationResult,
    LlmProvider,
    LlmProviderUnavailableError,
    LlmTokenUsage,
)
from project5_ai.llm.mock_provider import estimate_token_count
from project5_ai.llm.prompts import RetrievedEvidenceForPrompt
from project5_ai.retrieval.coverage import (
    CorpusTermStatistics,
    _raw_and_folded_content_terms,
    base_form_candidates,
    text_terms,
)

EXTRACTIVE_PROVIDER_NAME: Final[str] = "extractive"
EXTRACTIVE_MODEL_NAME: Final[str] = "extractive-answer"
EXTRACTIVE_MODEL_VERSION: Final[str] = "v001"

NO_RECORD_ANSWER: Final[str] = (
    "Insufficient evidence: retrieval returned no usable context for this question."
)
MAX_FIELDS_PER_RECORD: Final[int] = 4
MAX_LISTED_FIELDS: Final[int] = 8
MAX_LIST_LINES: Final[int] = 5
LATER_FIELD_SHARE: Final[float] = 0.35
LIST_SCORE_SHARE: Final[float] = 0.5
LABEL_WEIGHT: Final[float] = 1.0
VALUE_WEIGHT: Final[float] = 0.5
TERM_IN_NO_RECORD_WEIGHT: Final[float] = 1.0

_FIELD_PATTERN = re.compile(r"^(?P<label>[A-Z][A-Za-z ()'-]{0,60}?):\s+(?P<value>\S.*)$", re.DOTALL)
_SUMMARY_HEAD = re.compile(r"KPI summary [a-z0-9_]+: (?P<what>[^.]+)\.")
_EVENT_HEAD = re.compile(r"(?P<what>streaming event record \S+) from ")
_IDENTITY_SENTENCES = (
    re.compile(r"^Model \S+ version v\d+$"),
    re.compile(r"^Rollback from "),
    re.compile(r"^User \S+ performed event "),
)
_EVENT_SENTENCE = _IDENTITY_SENTENCES[2]

IDENTITY_LABELS: Final[frozenset[str]] = frozenset(
    {
        "user id", "entity type", "entity id", "campaign id", "campaign name", "customer id",
        "product id", "product name", "revenue date", "event type", "subject",
    }
)  # fmt: skip
# Fields that answer only when a question word is in their label.
QUIET_LABELS: Final[frozenset[str]] = frozenset(
    {
        "domain tag", "event timestamp", "latency ms", "as of date", "dataset snapshot id",
        "training dataset id", "prediction source", "prediction status", "notes", "message",
        "named campaigns only",
    }
)  # fmt: skip
# The field that answers for a record of these kinds when no field adds to the question.
KEY_LABELS: Final[Mapping[str, str]] = {
    "model_metadata": "status",
    "prediction_outputs": "prediction label",
    "drift_validation_rollback": "status",
}
RANKING_WORDS: Final[frozenset[str]] = frozenset(
    {"most", "top", "highest", "best", "least", "lowest", "worst", "fewest", "largest", "biggest"}
)
# The ranking words that ask for the low end of an order.
LOWEST_WORDS: Final[frozenset[str]] = frozenset({"least", "lowest", "worst", "fewest"})
# The sentence of a ranking summary that gives its measure and its direction,
# whatever follows them: "In order of ROAS, lowest first; campaigns with no ad
# spend are left out". Only the words up to the comma are the measure.
_ORDER_SENTENCE = re.compile(
    r"\bin order of (?P<measure>[^,;.]+), (?P<end>top|lowest) first\b", re.IGNORECASE
)
# Words that name the entities a list is about: such a list is never shown once.
ENTITY_WORDS: Final[frozenset[str]] = frozenset(
    {
        "user", "users", "customer", "customers", "product", "products", "campaign", "campaigns",
        "entity", "entities", "funnel_day", "web_customer", "day", "days", "event", "events",
        "model", "models", "version", "versions", "feature", "features", "subject", "subjects",
    }
)  # fmt: skip
# The three revenues of the summary of all orders, and the words that ask for one.
_REVENUE_LABELS: Final[frozenset[str]] = frozenset(
    {"gross revenue", "net revenue", "net revenue after refunds"}
)
_ONE_REVENUE_WORDS: Final[frozenset[str]] = frozenset({"gross", "net", "refund"})
# Fields never shown: they say where a record came from, not what it holds.
_NEVER_LABELS: Final[frozenset[str]] = frozenset({"domain tag", "as of date"})
# Label words that say how a value is computed, not what it is about.
_QUIET_LABEL_WORDS: Final[frozenset[str]] = frozenset(
    {"total", "overall", "average", "the", "of", "a", "an", "with", "in", "for", "and", "per"}
)


def _sentences(text):
    out = []
    for s in split_sentences(text)[1:]:
        s = s.strip().rstrip(".").strip()
        m = _FIELD_PATTERN.match(s)
        label = " ".join(m["label"].split()).casefold() if m else None
        out.append((s, label))
    return out


def _identity(sentences, text=""):
    head = _SUMMARY_HEAD.search(text[:200])
    if head:
        what = head["what"].strip()
        return [what[0].upper() + what[1:]]
    event = _EVENT_HEAD.search(text[:200])
    if event:
        what = event["what"].strip()
        return [what[0].upper() + what[1:]] + [
            s for s, label in sentences if label is None and _IDENTITY_SENTENCES[2].match(s)
        ]
    return [
        s
        for s, label in sentences
        if (label in IDENTITY_LABELS)
        or (label is None and any(p.match(s) for p in _IDENTITY_SENTENCES))
    ]


_VERSION_ID = re.compile(r"v\d+")
_SPELLED_OUT = re.compile(r"^(?P<long>[^()]+)\((?P<short>[^()]+)\)\s*$")


def _spells_out(label, terms):
    """Return whether a label spells out a question word: "return on ad spend (roas)", "roas".

    Such a label names the thing itself and wins a tie over a label that holds the
    same word with qualifiers ("roas the ad platform reports").
    """
    match = _SPELLED_OUT.match(label)
    if not match:
        return False
    short = text_terms(match["short"].replace("_", " "))
    return bool(short) and short <= set(terms)


def _with_base_forms(words):
    """Return the words with their base forms, so "finished" in a label meets "finish"."""
    out = set(words)
    for w in words:
        out.update(base_form_candidates(w))
    return frozenset(out)


def _field_terms(terms, s, label):
    """Return {term: weight} of the question terms a field holds.

    A term weighs 1 in the field's label and 0.5 in its value only.
    """
    if label is None or label in _NEVER_LABELS or label in IDENTITY_LABELS:
        return {}
    words = text_terms(label.replace("_", " "))
    base_words = _with_base_forms(words)
    value_words = text_terms(s[len(label) + 1 :].replace("_", " "))
    held = {}
    for t in terms:
        parts = [p for p in t.split("_") if p]
        if t in words or all(p in words for p in parts):
            held[t] = LABEL_WEIGHT
        elif (
            t in base_words or t in value_words or (parts and all(p in value_words for p in parts))
        ):
            held[t] = VALUE_WEIGHT
    # a field that answers only when asked by name needs its label to hold a question word
    if label in QUIET_LABELS and LABEL_WEIGHT not in held.values():
        return {}
    return held


def _record_lines(query, terms, idf, text, entity):
    """Return (identity, chosen field sentences, score) for one record.

    Fields are chosen greedily: each next field is the one that adds the most
    question weight not yet held by the identity or an earlier field; a field
    that adds nothing is not shown. The score is the question weight held,
    then how closely the chosen fields' labels name the question, then
    how many of the record's fields hold the question.
    """
    sents = _sentences(text)
    ident = _identity(sents, text)
    covered = {t: 1.0 for t in terms if t in text_terms(" ".join(ident).replace("_", " "))}
    overall = is_overall_summary_record(text)
    # every number of the summary of a whole source is a total
    totals = {"total": 1.0} if overall and "total" in terms else {}
    covered.update(totals)
    key = KEY_LABELS.get(entity)
    fields = [(i, s, _field_terms(terms, s, label), label) for i, (s, label) in enumerate(sents)]
    chosen = []

    def gain(f):
        return sum(
            idf(t) * (w - covered.get(t, 0.0)) for t, w in f[2].items() if w > covered.get(t, 0.0)
        )

    def held(f):
        return sum(1 for w in f[2].values() if w == 1.0)

    def extra(f):
        if f[3] is None:
            return 99
        if _spells_out(f[3], terms):
            return 0
        return len(text_terms(f[3].replace("_", " ")) - set(terms) - _QUIET_LABEL_WORDS)

    def choose():
        first_gain = 0.0
        while len(chosen) < MAX_FIELDS_PER_RECORD:
            best = max(
                (f for f in fields if f not in chosen),
                key=lambda f: (round(gain(f), 6), f[3] == key, -extra(f), held(f), -f[0]),
                default=None,
            )
            if best is None or gain(best) <= 0:
                break
            # a later field must name a new question word in its label, or add a
            # real part of what the first field added
            names_new = any(w == 1.0 and covered.get(t, 0.0) < 1.0 for t, w in best[2].items())
            if chosen and not names_new and gain(best) < LATER_FIELD_SHARE * first_gain:
                break
            if not chosen:
                first_gain = gain(best)
            chosen.append(best)
            for t, w in best[2].items():
                covered[t] = max(covered.get(t, 0.0), w)

    choose()
    if overall and not chosen:
        # "Revenue and orders of the whole period" and "All customers" say what
        # the summary of a whole source is about, not how many or how much: a
        # question for just that is answered by its fields, and one that holds
        # nothing but "total" of the record by its first total
        said_by_the_identity = dict(covered)
        for start in (totals, {}):
            covered.clear()
            covered.update(start)
            choose()
            if chosen:
                break
        covered.update(said_by_the_identity)
    # how far the chosen labels are from the question: the label furthest off
    furthest = max((extra(f) for f in chosen), default=99)
    key = KEY_LABELS.get(entity)
    # no field adds to the question: the record's key field answers it, or,
    # for a record without one (a user's features), its fields are listed
    if not chosen and not key:
        chosen = [
            f
            for f in fields
            if f[3] is not None and f[3] not in QUIET_LABELS and f[3] not in IDENTITY_LABELS
        ][:MAX_LISTED_FIELDS]
    if key and not any(f[3] == key for f in chosen):
        chosen += [f for f in fields if f[3] == key][:1]
    if (
        is_all_orders_summary_record(text)
        and any(f[3] in _REVENUE_LABELS for f in chosen)
        and not _ONE_REVENUE_WORDS & set(terms)
    ):
        chosen += [f for f in fields if f[3] in _REVENUE_LABELS and f not in chosen]
    chosen.sort(key=lambda f: f[0])
    status = next((s[len(lab) + 2 :].casefold() for s, lab in sents if lab == "status"), None)
    body = [_as_written(f[1], f[3], status) for f in chosen if f[1] not in ident]
    body = [b for b in body if b]
    score = sum(idf(t) * w for t, w in covered.items())
    # On a tie, the record whose answering fields name the question most
    # closely wins ("Average order value" over "Average lifetime value of a
    # customer with at least one order" for "average order value"), then the
    # summary of one group after any other record ("Campaigns: 37" before the
    # campaigns of one channel), then the record that holds the question in more
    # of its fields.
    depth = sum(sum(f[2].values()) for f in fields)
    return ident, body, (round(score, 6), -furthest, not is_one_group_summary_record(text), depth)


def _ranking_answer(candidates, terms, words, idf):
    """Return the answer of a ranking question, or None when no ranking was kept.

    A ranking of the measure the question names ("in order of clicks") comes
    first. Without one, the ranking whose head holds most of the question is
    quoted with its order sentence, which says what it ranks by; one that lists
    a second measure beside its own is left out there. The other end of an
    order is no answer: when the rankings that fit all start at the end that was
    not asked for, the answer is that there is no record for it.
    """
    end = "lowest" if words & LOWEST_WORDS else "top"
    subject = [t for t in terms if t not in RANKING_WORDS]

    def weight(text):
        held = text_terms(text)
        return round(sum(idf(t) for t in subject if t in held), 6)

    rankings = []
    for i, r in candidates:
        sents = [s.strip() for s in split_sentences(r.text)]
        first = next((s for s in sents if s.startswith("Rank 1:")), None)
        order = next((s for s in sents if _ORDER_SENTENCE.search(s)), None)
        if first is None or order is None:
            continue
        match = _ORDER_SENTENCE.search(order)
        measure = weight(match["measure"])
        if measure or order.endswith(" first."):
            fit = (measure, weight(r.text.split("Rank 1:")[0]), -i)
            rankings.append((fit, match["end"].casefold() == end, f"{order} {first} [{i}]"))
    if not rankings:
        return None
    best_measure = max(fit[0] for fit, _, _ in rankings)
    asked = [(fit, answer) for fit, at_end, answer in rankings if at_end and fit[0] == best_measure]
    return max(asked)[1] if asked else NO_RECORD_ANSWER


def _is_list(query, named):
    if named:
        return False
    raw = re.findall(r"[A-Za-z]+", query.casefold())
    if {"any", "all", "list"} & set(raw):
        return True
    return any(raw_word != folded for raw_word, folded in _raw_and_folded_content_terms(query))


def _best(lines):
    """Return the line of the record that answers best: the score, then the search rank."""
    return max(lines, key=lambda x: (x[0], -x[1]))


def _lines_per_id(named, lines, results):
    """Return the lines to answer from, one group for each id that needs its own answer.

    "Customers 11 and 18" names two ids of one kind: each gets the lines of the
    records that hold it, and a record that holds both and answers best is the
    one line of both. One id, or ids of different kinds ("user 42 and v008"), is
    one group with every line.
    """
    same_kind = [n for n in named if n.entity_type is not None or _VERSION_ID.fullmatch(n.value)]
    kinds = [n.entity_type for n in same_kind]
    asked = [n for n in same_kind if kinds.count(n.entity_type) > 1]
    if not asked:
        return [lines]
    groups = [[x for x in lines if record_holds(n, results[x[1] - 1].text)] for n in asked]
    return [group for group in groups if group]


def _lines_of_kinds(query, named, lines, results, terms, idf):
    """Return the lines that answer a question about a named id, from these lines.

    A question that asks about it as two kinds of record (its features and its
    prediction) gets one line from a record of each kind.
    """
    kinds = {k for n in named for k in kinds_asked_for(query, n)}
    top = _best(lines)
    if len(kinds) > 1:
        per_kind = []
        for kind in sorted(kinds):
            of_kind = [x for x in lines if record_is_of_kind(kind, results[x[1] - 1].text)]
            if of_kind:
                per_kind.append(_best(of_kind))
        if per_kind:
            return per_kind
    # a question that asks about it as one kind is answered from that kind:
    # the word that names the kind ("features") may also stand in a label of
    # another record ("Feature schema version") and says nothing for it there
    kind = next(iter(kinds)) if len(kinds) == 1 else None
    of_kind = [x for x in lines if kind and record_is_of_kind(kind, results[x[1] - 1].text)]
    if of_kind:
        rest = [t for t in terms if t not in kind_words(kind)]

        def weight(x):
            text = results[x[1] - 1].text
            return _record_lines(query, rest, idf, text, x[2])[2][0]

        best_of_kind = _best(of_kind)
        if weight(best_of_kind) >= weight(top):
            return [best_of_kind]
    return [top]


def extractive_answer(query, results, statistics):  # noqa: C901
    """Return the answer text, citing each record it quotes, or None when there is no record."""
    if not results:
        return None
    pair = statistics.question_term_pair(query)
    terms = list(dict.fromkeys([*(pair.question_rule or ()), *(pair.plural_rule or ())]))

    # a question word that is in no record weighs little: it can only meet a field
    # through a word form ("finish" and "Training finished at")
    def idf(term):
        if statistics.is_in_index(term):
            return statistics.inverse_document_frequency(term)
        return TERM_IN_NO_RECORD_WEIGHT

    named = named_ids(query)
    words = set(re.findall(r"[a-z]+", query.casefold()))
    candidates = list(enumerate(results, start=1))
    if named:
        held = [(i, r) for i, r in candidates if any(record_holds(n, r.text) for n in named)]
        candidates = held or candidates
    # a ranking question is answered from a ranking record when one was kept
    if words & RANKING_WORDS:
        ranking = _ranking_answer(candidates, terms, words, idf)
        if ranking is not None:
            return ranking
    lines = []
    for i, r in candidates:
        entity = (r.metadata or {}).get("source_entity")
        ident, body, score = _record_lines(query, terms, idf, r.text, entity)
        lines.append((score, i, entity, ident, body))
    top = _best(lines)
    top_is_summary = is_summary_record(results[top[1] - 1].text)

    def line(x):
        return ". ".join([*x[3], *x[4]]) + f". [{x[1]}]"

    if _is_list(query, named) and not top_is_summary:
        same = sorted(
            [x for x in lines if x[2] == top[2] and x[0][0] >= LIST_SCORE_SHARE * top[0][0]][
                :MAX_LIST_LINES
            ],
            key=lambda x: x[1],
        )
        # records that all give the same fields say one thing, shown once, unless
        # the question asks which entities they are
        asks_for_entities = bool(set(re.findall(r"[a-z_]+", query.casefold())) & ENTITY_WORDS)
        if (
            len({tuple(x[4]) for x in same}) == 1
            and len(same) > 1
            and same[0][4]
            and not asks_for_entities
        ):
            same = [min(same, key=lambda x: x[1])]
        return "\n".join(line(x) for x in same)
    if named:
        groups = _lines_per_id(named, lines, results)
        chosen = [
            x
            for group in groups
            for x in _lines_of_kinds(query, named, group, results, terms, idf)
        ]
        in_order = sorted({x[1]: x for x in chosen}.values(), key=lambda x: x[1])
        return "\n".join(line(x) for x in in_order)
    return line(top)


def _as_written(sentence, label, status):
    """Return a field as the reply writes it, or "" when it would read as another status.

    A false field whose label holds a status word is written with "Not"
    ("Approved for production: false" as "Not approved for production"), the
    form the grounding validator reads as a negation. A field that is not a
    status but whose label holds a status word other than the record's own
    ("Archived at" on a retired model) is left out: it would read as that status.
    """
    if label is None:
        return sentence
    label_words = set(re.findall(r"[a-z_]+", label))
    value = sentence[len(label) + 1 :].strip().casefold()
    if label_words & STATUS_WORDS:
        if value == "false":
            return (
                "Not "
                + sentence[: len(label)].strip()[0].lower()
                + sentence[: len(label)].strip()[1:]
            )
        if value == "true":
            return sentence
        if (
            label != "status"
            and status is not None
            and not (label_words & STATUS_WORDS) <= {status}
        ):
            return ""
    return sentence


class ExtractiveProvider(LlmProvider):
    """Answer provider that quotes the record fields that answer the question; no model runs."""

    def __init__(self, statistics: CorpusTermStatistics | None = None) -> None:
        self._statistics = statistics

    @property
    def provider_name(self) -> str:
        return EXTRACTIVE_PROVIDER_NAME

    @property
    def model_name(self) -> str:
        return EXTRACTIVE_MODEL_NAME

    @property
    def model_version(self) -> str:
        return EXTRACTIVE_MODEL_VERSION

    def generate(self, request: LlmGenerationRequest) -> LlmGenerationResult:
        """Refuse: this provider answers from evidence records, not from a prompt."""
        raise LlmProviderUnavailableError(
            "The extractive provider answers from evidence records; call generate_from_evidence."
        )

    def generate_from_evidence(
        self,
        request: LlmGenerationRequest,
        *,
        question: str,
        evidence: Sequence[RetrievedEvidenceForPrompt],
    ) -> LlmGenerationResult:
        """Return the extractive answer for the question from the evidence records."""
        started_at = perf_counter()
        if self._statistics is None:
            raise LlmProviderUnavailableError(
                "The extractive provider needs the index term statistics."
            )
        content = extractive_answer(question, list(evidence), self._statistics)
        metadata: dict[str, Any] = {"extractive": True, "evidence_count": len(evidence)}
        return LlmGenerationResult(
            request_id=request.request_id,
            provider_name=self.provider_name,
            model_name=self.model_name,
            model_version=self.model_version,
            prompt_version=request.prompt_version,
            content=content or NO_RECORD_ANSWER,
            finish_reason=LlmFinishReason.STOP,
            usage=LlmTokenUsage(
                input_tokens=0, output_tokens=estimate_token_count(content or NO_RECORD_ANSWER)
            ),
            latency_ms=(perf_counter() - started_at) * 1000,
            metadata=metadata,
        )
