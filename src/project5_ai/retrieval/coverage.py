"""Query term coverage: how much of a question one search result covers.

For one result this is the share of the content terms of the question that the
result text contains, where each term is weighted by how rare it is in the
corpus. A term that is in almost every document weighs almost nothing, and a
term that is in no document weighs the most. So a result that shares only
common corpus words with a question scores near 0, and a result that holds the
distinctive words of the question scores near 1.

The search script computes it, because it holds the corpus. It does not change
ranking and it does not use or change the keyword tokenizer.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

# A term is a run of letters, digits and underscores. Colons join terms into
# one identifier (isolation_forest:v004). Every other character separates.
_TERM_PATTERN = re.compile(r"\w+(?::\w+)*")
_MIN_FOLD_LENGTH = 4
_KEPT_ENDINGS = ("ss", "us", "is", "as")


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
    terms: list[str] = []
    for match in _TERM_PATTERN.finditer(query):
        raw = match.group().casefold()
        term = _folded_term(raw)
        if len(raw) <= 1 or raw in QUERY_STOPWORDS or term in QUERY_STOPWORDS:
            continue
        if term not in terms:
            terms.append(term)
    return tuple(terms)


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

    def coverage(self, *, query_terms: Sequence[str], text: str) -> float:
        """Return the weighted share of the query terms that the text contains, 0 to 1.

        A question with no content term is covered by nothing: the result is 0.
        """
        weights = {term: self.inverse_document_frequency(term) for term in query_terms}
        total = sum(weights.values())
        if total <= 0.0:
            return 0.0
        available = text_terms(text)
        covered = sum(weight for term, weight in weights.items() if term in available)
        return round(min(max(covered / total, 0.0), 1.0), 6)
