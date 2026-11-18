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

The search script computes the coverage, because it holds the corpus. It does
not change ranking and it does not use or change the keyword tokenizer.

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

    def question_terms(self, query: str) -> tuple[str, ...]:
        """Return the content terms of a question as this corpus knows them.

        They are the terms content_terms gives, with one difference. A word
        made of letters that is in no document is tried again without "s" and
        then without "es", and the first form that is in a document is used.
        So a plural that the folding left alone still meets its singular.
        """
        terms: list[str] = []
        for raw, folded in _raw_and_folded_content_terms(query):
            term = folded
            if not self.is_in_index(term) and raw.isalpha() and len(raw) >= _MIN_FOLD_LENGTH:
                for ending in _PLURAL_ENDINGS:
                    candidate = raw.removesuffix(ending)
                    if candidate != raw and self.is_in_index(candidate):
                        term = candidate
                        break
            if term not in terms:
                terms.append(term)
        return tuple(terms)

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
