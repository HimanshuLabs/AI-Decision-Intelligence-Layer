"""Query term coverage: how much of a question one search result covers.

The value of query_term_coverage, exactly: the share of the question's weighted
content terms that the record contains, with one exception. When the rule
below fires, the terms found in no document are left out of that share. So 1.0
does not mean that every word of the question is in the record; it can mean
that every word of the question that the index knows is in the record. The
value depends on the document frequencies of the index it was computed on, and
the same question and record can score differently on another index. On the
two-document sample index the rule never fires, because no term there is in at
most a quarter of the documents.

The rule: a record is usable when it contains at least 40% of the question's
weighted content terms. Terms that occur in no document are left out of that
share when they are at most a quarter of the question's content terms and the
record contains every other content term, at least one of which occurs in at
most a quarter of the documents. (40% is the default floor of the relevance
gate, which applies it; this module only computes the share.)

For one result this is the share of the content terms of the question that the
result text contains, where each term is weighted by how rare it is in the
corpus. A term that is in almost every document weighs almost nothing, and a
term that is in no document weighs the most. So a result that shares only
common corpus words with a question scores near 0, and a result that holds the
distinctive words of the question scores near 1.

One term of a question may be left out of that share. A question such as
"Which batch predictions exist for funnel_day entities?" is made of index
vocabulary and one ordinary word, "exist", that no record contains. Counted
with the weight of a term that is in no document, that one word alone pushes
every record below the floor. So when the terms of a question that occur
nowhere in the index are at most a quarter of its content terms, they are left
out for a result that contains every other content term of the question,
provided one of those terms is rare: it occurs in at most a quarter of the
documents. The rare term is what keeps out a question that is only dressed in
common index words: "the normal source of vitamin for an online user" shares
"normal", "source", "online" and "user" with thousands of records and no rare
term with any.

One correction helps a question meet the words of the records: a question word
that is in no document is tried again without a plural ending, so "statuses"
meets "status" and "schemas" meets "schema". The terms of a record are not
changed by it. In particular a word that a record holds only inside an
identifier with underscores is not a term of that record: "sample" is not in a
record that only says "events_sample", and "v003" is not in a record that only
says "feature_schema_v003".

The question rule (QUESTION_RULE_VERSION) goes two steps further, again only
for a question word that is in no document. The word is tried in its base
forms, so "flagged" meets "flag", "produced" meets "produce" and "anomalous"
meets "anomaly"; a base form is used only when it is in a document, and a word
with a digit or an underscore is never changed. A word that is still in no
document is dropped when it is one of a few ordinary words (QUESTION_FILLER_WORDS),
so "Which sample event involved sku_009?" is not held back by "involved". The
coverage of a result is the higher of its coverage under this rule and under
the plural tries alone (guarded_coverage), so no question scores lower than it
did before the question rule. The terms of a record are not changed by it.

Since question_v3 a word that is still in no document after its base forms is
tried in its other forms before the filler step (derived_form_candidates): an
irregular past form meets its verb, so "spent" meets "spend", and a base form
is tried with "ment", so "engaged" meets "engagement". A form is used only when
it is in a document.

Since question_v4 three more things hold, all on the question side. A base
form is also tried with "ing", so "trained" meets "training". A plural of three
letters is tried without its "s", so "ads" meets "ad". And neighbouring words
of a question are joined into the name the records write with underscores,
before every other try: "funnel days" meets "funnel_day", "product view count"
meets "product_view_count" and "rolled back" meets "rolled_back"; the joined
name then stands in for its words. The search now looks for these forms too
(see below), which is why the joined names, built and taken out again on
2026-12-01, could come back.

The search script computes the coverage, because it holds the corpus. Since
question_v4 the search uses it in two places: keyword search also looks for the
terms the question rule gave the question, and a record that holds the whole
question (coverage 1) is placed before the records that hold a part of it,
among the keyword candidates and among the results. Below coverage 1 the order
of the search is unchanged. The keyword tokenizer is not used or changed.

The document frequencies are counted once, by the index build, and stored with
the index; see TERM_RULE_VERSION. A search reads them and counts nothing. It
counts them itself, from the text of every document, only for an index that
stores none or stores them under another term rule. Both ways give the same
numbers, so the coverage values are the same.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

# The name of the rule that turns a text into terms: _TERM_PATTERN, the plural
# folding and _folded_term, as text_terms applies them. The index build stores
# it beside the document frequencies it counts, and a search uses stored
# frequencies only when the name is this one. Change the name whenever
# text_terms can give different terms for the same text; an index built before
# the change is then counted afresh on every search until it is rebuilt.
TERM_RULE_VERSION: Final[str] = "terms_v1"

# A term is a run of letters, digits and underscores. Colons join terms into
# one identifier (isolation_forest:v004). Every other character separates.
_TERM_PATTERN = re.compile(r"\w+(?::\w+)*")
_MIN_FOLD_LENGTH = 4
_KEPT_ENDINGS = ("ss", "us", "is", "as")
# The two quarters of the rule described above. Both are choices: no outside
# source gives them. They were checked on the tuning questions and are tested
# on the holdout questions. They are constants of the rule and not settings;
# nothing reads them from the environment or from a request.
#
# MAX_OUT_OF_INDEX_SHARE_OF_QUESTION: terms found in no document may be left
# out only when they are at most this share of the content terms of a question.
MAX_OUT_OF_INDEX_SHARE_OF_QUESTION: Final[float] = 0.25
# MAX_DOCUMENT_SHARE_OF_A_RARE_TERM: a term is rare when it is in the index and
# in at most this share of its documents.
MAX_DOCUMENT_SHARE_OF_A_RARE_TERM: Final[float] = 0.25
# The plural endings a question word is tried without, shortest first.
_PLURAL_ENDINGS: Final[tuple[str, ...]] = ("s", "es")

# The name of the rule that turns a question into terms: the plural tries, the
# base forms and the filler words of question_terms. It changes nothing in the
# terms of a record, so it is separate from TERM_RULE_VERSION and an index
# needs no rebuild when it changes. POST /answer reports it in answer_metadata.
QUESTION_RULE_VERSION: Final[str] = "question_v4"
# Ordinary words of a question that are dropped when no record holds them, after
# the base-form try. They are not query stopwords: keyword search keeps them,
# so its ranking is unchanged, and a record that holds one still meets it.
QUESTION_FILLER_WORDS: Final[frozenset[str]] = frozenset(
    {
        "use", "used", "uses", "more", "involved", "produced", "exist", "exists",
        "something", "back", "happened", "got",
        "ever", "made", "right", "now", "get",
    }
)  # fmt: skip
# Irregular past forms of everyday verbs and the verb each is tried as, when the
# word is in no document. A verb shorter than three letters is left out.
QUESTION_IRREGULAR_FORMS: Final[Mapping[str, str]] = {
    "spent": "spend", "made": "make", "ran": "run", "sold": "sell",
    "bought": "buy", "paid": "pay", "sent": "send", "built": "build",
    "took": "take", "gave": "give", "grew": "grow", "fell": "fall",
    "rose": "rise", "held": "hold", "kept": "keep", "lost": "lose",
}  # fmt: skip
# A plural of this length is tried without its "s" under the question rule
# (ads: ad). The plural rule leaves a word this short alone.
_SHORT_PLURAL_LENGTH: Final[int] = 3
# How many neighbouring words of a question are tried as one joined name, longest first.
_JOINED_NAME_SIZES: Final[tuple[int, ...]] = (3, 2)
# The shortest base form a question word is tried as.
_MIN_BASE_FORM_LENGTH: Final[int] = 3


def base_form_candidates(word: str) -> tuple[str, ...]:
    """Return the base forms a lower-case question word is tried as, in order.

    Only a word made of letters has any. A word ending in "ed" is tried
    without "d", without "ed", and without "ed" and a doubled last letter
    (produced: produce; rolled: roll; flagged: flag). A word ending in "ous"
    is tried with "y" for "ous", then without "ous" (anomalous: anomaly). A
    word ending in "ing" is tried without "ing", then with "e" for "ing"
    (training: train; scoring: score). A form shorter than three letters is
    never tried.
    """
    if not word.isalpha():
        return ()
    candidates: list[str] = []
    if word.endswith("ed"):
        stem = word[:-2]
        candidates.extend((word[:-1], stem))
        if len(stem) >= 2 and stem[-1] == stem[-2]:
            candidates.append(stem[:-1])
    elif word.endswith("ous"):
        stem = word[:-3]
        candidates.extend((stem + "y", stem))
    elif word.endswith("ing"):
        stem = word[:-3]
        candidates.extend((stem, stem + "e"))
    return tuple(
        candidate
        for candidate in dict.fromkeys(candidates)
        if len(candidate) >= _MIN_BASE_FORM_LENGTH
    )


def derived_form_candidates(word: str) -> tuple[str, ...]:
    """Return the other forms a lower-case question word is tried as, after its base forms.

    Only a word made of letters has any. An irregular past form is tried as
    its verb (spent: spend). Then each base form is tried with "ment"
    (engaged: engagement, engagment), and then with "ing" (trained: training).
    They are tried in this order.
    """
    if not word.isalpha():
        return ()
    candidates: list[str] = []
    irregular = QUESTION_IRREGULAR_FORMS.get(word)
    if irregular is not None:
        candidates.append(irregular)
    base_forms = base_form_candidates(word)
    candidates.extend(form + "ment" for form in base_forms)
    candidates.extend(form + "ing" for form in base_forms)
    return tuple(dict.fromkeys(candidates))


def fold_plural(word: str) -> str:
    """Return a lower-case word without a plural ending.

    Only a word made of letters and at least four characters long is changed.
    A longer word ending in "ies" gets "y" (anomalies, anomaly); otherwise a
    final "s" is removed (predictions, prediction). Words ending in "ss",
    "us", "is" or "as" are kept (class, status, analysis, roas). Anything with
    a digit or an underscore is kept (v004, feature_schema_v003, a UUID part).
    """
    if len(word) < _MIN_FOLD_LENGTH or not word.isalpha():
        return word
    if word.endswith("ies") and len(word) > _MIN_FOLD_LENGTH:
        return word[:-3] + "y"
    if not word.endswith("s") or word.endswith(_KEPT_ENDINGS):
        return word
    return word[:-1]


def _folded_term(term: str) -> str:
    return ":".join(fold_plural(part) for part in term.split(":"))


def text_terms(text: str) -> frozenset[str]:
    """Return the folded, case-folded terms of a text, with the parts of each ":" identifier."""
    terms: set[str] = set()
    for match in _TERM_PATTERN.finditer(text):
        term = _folded_term(match.group().casefold())
        terms.add(term)
        terms.update(part for part in term.split(":") if part)
    return frozenset(terms)


def content_terms(query: str) -> tuple[str, ...]:
    """Return the distinct content terms of a question, folded, in order.

    A content term is longer than one character and is not a query stopword,
    before or after folding.
    """
    return tuple(term for _raw, term in _raw_and_folded_content_terms(query))


def _raw_and_folded_content_terms(query: str) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for match in _TERM_PATTERN.finditer(query):
        raw = match.group().casefold()
        term = _folded_term(raw)
        if len(raw) <= 1 or raw in QUERY_STOPWORDS or term in QUERY_STOPWORDS:
            continue
        if term not in seen:
            seen.add(term)
            pairs.append((raw, term))
    return pairs


@dataclass(frozen=True, slots=True)
class QuestionTerms:
    """The content terms of one question under the plural rule and under the question rule."""

    plural_rule: tuple[str, ...]
    question_rule: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CorpusTermStatistics:
    """In how many documents of the corpus each term appears."""

    document_count: int
    document_frequency: Mapping[str, int]

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> CorpusTermStatistics:
        """Count, for every term, the documents whose text contains it."""
        frequency: Counter[str] = Counter()
        count = 0
        for text in texts:
            count += 1
            frequency.update(text_terms(text))
        return cls(document_count=count, document_frequency=frequency)

    def inverse_document_frequency(self, term: str) -> float:
        """Return the BM25 weight of a term. A term in no document weighs the most."""
        frequency = self.document_frequency.get(term, 0)
        return math.log(1.0 + (self.document_count - frequency + 0.5) / (frequency + 0.5))

    def is_in_index(self, term: str) -> bool:
        """Return whether a term occurs in at least one document."""
        return self.document_frequency.get(term, 0) > 0

    def is_rare(self, term: str) -> bool:
        """Return whether a term is in the index and in at most a quarter of its documents."""
        frequency = self.document_frequency.get(term, 0)
        return 0 < frequency <= MAX_DOCUMENT_SHARE_OF_A_RARE_TERM * self.document_count

    def _words_and_terms(self, query: str, *, question_rule: bool) -> list[tuple[str, str]]:
        """Return (word as typed, lower-cased; term) for the content terms of a question.

        Without question_rule this is the rule before QUESTION_RULE_VERSION:
        only the plural tries. With it, a word that is still in no document is
        then tried in its base forms and its other forms, in that order, and
        the first one in a document is used;
        when none is, a filler word is dropped.
        """
        pairs: list[tuple[str, str]] = []
        seen: set[str] = set()
        content = _raw_and_folded_content_terms(query)
        if question_rule:
            content = self._with_joined_names(content)
        for raw, folded in content:
            term = folded
            if not self.is_in_index(term) and raw.isalpha() and len(raw) >= _MIN_FOLD_LENGTH:
                for ending in _PLURAL_ENDINGS:
                    candidate = raw.removesuffix(ending)
                    if candidate != raw and self.is_in_index(candidate):
                        term = candidate
                        break
            if (
                question_rule
                and not self.is_in_index(term)
                and raw.isalpha()
                and len(raw) == _SHORT_PLURAL_LENGTH
                and raw.endswith("s")
                and self.is_in_index(raw[:-1])
            ):
                term = raw[:-1]
            if question_rule and not self.is_in_index(term):
                tries = (*base_form_candidates(folded), *derived_form_candidates(folded))
                base = next((form for form in tries if self.is_in_index(form)), None)
                if base is not None:
                    term = base
                elif raw in QUESTION_FILLER_WORDS or folded in QUESTION_FILLER_WORDS:
                    continue
            if term not in seen:
                seen.add(term)
                pairs.append((raw, term))
        return pairs

    def _with_joined_names(self, pairs: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """Replace neighbouring words of a question by the joined name the index holds.

        A source writes some names as one term with underscores (funnel_day,
        product_view_count, rolled_back); a question writes them as words.
        Three and then two neighbouring content words are joined with "_", as
        terms and as typed, and when a document holds the joined name it
        stands in for its words. Words that form no such name are unchanged.
        This comes before every other try, so a word of a name is never
        dropped as a filler word first ("rolled back").
        """
        joined: list[tuple[str, str]] = []
        position = 0
        while position < len(pairs):
            for size in _JOINED_NAME_SIZES:
                group = pairs[position : position + size]
                if len(group) < size:
                    continue
                names = ("_".join(term for _raw, term in group), "_".join(raw for raw, _ in group))
                name = next((name for name in names if self.is_in_index(name)), None)
                if name is not None:
                    joined.append((" ".join(raw for raw, _term in group), name))
                    position += size
                    break
            else:
                joined.append(pairs[position])
                position += 1
        return joined

    def question_terms(self, query: str) -> tuple[str, ...]:
        """Return the content terms of a question as this corpus knows them.

        They are the terms content_terms gives, with three differences, all for
        a word that is in no document; a word that a document holds is never
        changed. A word made of letters is tried again without "s" and then
        without "es", so a plural that the folding left alone still meets its
        singular. A word still in no document is tried in its base forms (see
        base_form_candidates), and the first one in a document is used. A word
        still in no document after that is dropped when it is a filler word.
        """
        return tuple(term for _word, term in self._words_and_terms(query, question_rule=True))

    def plural_question_terms(self, query: str) -> tuple[str, ...]:
        """Return the content terms of a question under the rule before the question rule.

        Only the plural tries of question_terms apply. The guarded coverage
        takes the higher of the coverage under these terms and under
        question_terms, so no question loses what it had before.
        """
        return tuple(term for _word, term in self._words_and_terms(query, question_rule=False))

    def question_term_pair(self, query: str) -> QuestionTerms:
        """Return the terms of a question under both rules, for guarded_coverage."""
        return QuestionTerms(
            plural_rule=self.plural_question_terms(query),
            question_rule=self.question_terms(query),
        )

    def words_in_no_record(self, query: str) -> tuple[str, ...]:
        """Return the words of a question whose term is in no document, in order, once each.

        A word is given as typed, lower-cased ("mlOps" gives "mlops"), not in
        its folded form. A word that met the index through a plural try or a
        base form, and a filler word that was dropped, is not one of them.
        """
        words: list[str] = []
        for word, term in self._words_and_terms(query, question_rule=True):
            if not self.is_in_index(term) and word not in words:
                words.append(word)
        return tuple(words)

    def has_no_term_in_the_index(self, query: str) -> bool:
        """Return whether a question has content terms and none of them is in a document.

        The terms are those of question_terms, so a word that meets the index
        through a plural, a base form or another form counts as in the index,
        and a dropped filler word does not count at all. A
        question with no content term gives False: there is nothing to judge.
        """
        terms = self.question_terms(query)
        return bool(terms) and not any(self.is_in_index(term) for term in terms)

    def guarded_coverage(self, *, question: QuestionTerms, text: str) -> float:
        """Return the higher of the coverage under the two rules of a question.

        This is the query_term_coverage of a search result. The question rule
        can only add to what a question had before: a base form that is in the
        index but not in this record would otherwise lower the share.
        """
        new = self.coverage(query_terms=question.question_rule, text=text)
        if question.plural_rule == question.question_rule:
            return new
        return max(self.coverage(query_terms=question.plural_rule, text=text), new)

    def coverage(self, *, query_terms: Sequence[str], text: str) -> float:
        """Return the weighted share of the query terms that the text contains, 0 to 1.

        A question with no content term is covered by nothing: the result is 0.
        The terms that are in no document are left out of the share when the
        three conditions of the module text hold; the share is then 1.
        """
        weights = {term: self.inverse_document_frequency(term) for term in query_terms}
        total = sum(weights.values())
        if total <= 0.0:
            return 0.0
        available = text_terms(text)

        in_index = [term for term in weights if self.is_in_index(term)]
        out_of_index_count = len(weights) - len(in_index)
        if (
            0 < out_of_index_count <= MAX_OUT_OF_INDEX_SHARE_OF_QUESTION * len(weights)
            and all(term in available for term in in_index)
            and any(self.is_rare(term) for term in in_index)
        ):
            return 1.0

        covered = sum(weight for term, weight in weights.items() if term in available)
        return round(min(max(covered / total, 0.0), 1.0), 6)
