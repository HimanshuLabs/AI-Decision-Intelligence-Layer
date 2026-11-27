"""Local keyword retrieval for exact IDs, table names, and rare terms.

This module provides a small BM25-style sparse retrieval path. It is local-first,
deterministic, and independent of external search engines.

It does not call an LLM. It is meant to complement vector retrieval in the
hybrid retrieval checkpoint.

Plurals are folded for scoring, as the coverage rule does: a query word and a
document word count as the same term when fold_plural gives them one form, so
"products" meets "product". The tokens themselves are not changed.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from project5_ai.retrieval.coverage import fold_plural
from project5_ai.retrieval.stopwords import QUERY_STOPWORDS

# A token starts and ends with a letter, digit or underscore. The characters
# . / : # - are kept only between two such characters, so they never end a token.
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+(?:[./:#-]+[A-Za-z0-9_]+)*")


class KeywordSearchValidationError(ValueError):
    """Raised when keyword retrieval inputs are invalid."""


def tokenize_keyword_text(text: str) -> tuple[str, ...]:
    """Tokenize text for local sparse retrieval.

    The tokenizer keeps operational IDs and table-like names intact, for example:
    evt_sample_001, sku_001, model_v002, project1.files.events_sample.

    Punctuation inside a token is kept (isolation_forest:v004, a UUID). Punctuation
    before or after a token is not part of it, so "production." and "Status:" give
    "production" and "status".
    """
    return tuple(match.group(0).lower() for match in TOKEN_PATTERN.finditer(text))


def keyword_query_terms(query: str) -> tuple[str, ...]:
    """Return the distinct query tokens that keyword search scores, in order.

    Stopwords are removed from the query only. Documents keep every token. A
    query made only of stopwords has no terms and so no results.
    """
    tokens = tokenize_keyword_text(query)
    return tuple(dict.fromkeys(token for token in tokens if token not in QUERY_STOPWORDS))


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = value.strip()
    if not normalized:
        raise KeywordSearchValidationError(f"{field_name} must not be empty.")
    return normalized


def _normalize_mapping(value: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    try:
        return dict(value)
    except Exception as exc:
        raise KeywordSearchValidationError(f"{field_name} must be a mapping.") from exc


def _require_positive_int(value: int, field_name: str) -> int:
    if value <= 0:
        raise KeywordSearchValidationError(f"{field_name} must be greater than zero.")
    return value


def _require_finite_non_negative_score(value: float, field_name: str) -> float:
    score = float(value)
    if not math.isfinite(score):
        raise KeywordSearchValidationError(f"{field_name} must be finite.")
    if score < 0:
        raise KeywordSearchValidationError(f"{field_name} must not be negative.")
    return score


@dataclass(frozen=True, slots=True)
class KeywordSearchDocument:
    """Document available to local keyword retrieval."""

    document_id: str
    text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(
            self,
            "metadata",
            _normalize_mapping(self.metadata, "metadata"),
        )


@dataclass(frozen=True, slots=True)
class KeywordSearchRequest:
    """Keyword retrieval request."""

    query: str
    top_k: int = 10
    filters: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "query", _require_non_empty(self.query, "query"))
        object.__setattr__(self, "top_k", _require_positive_int(self.top_k, "top_k"))
        object.__setattr__(
            self,
            "filters",
            _normalize_mapping(self.filters, "filters"),
        )


@dataclass(frozen=True, slots=True)
class KeywordSearchResult:
    """Single keyword retrieval hit."""

    document_id: str
    score: float
    text: str
    metadata: Mapping[str, Any]
    rank: int
    matched_terms: Sequence[str]
    term_frequencies: Mapping[str, int]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "document_id",
            _require_non_empty(self.document_id, "document_id"),
        )
        object.__setattr__(
            self,
            "score",
            _require_finite_non_negative_score(self.score, "score"),
        )
        object.__setattr__(self, "text", _require_non_empty(self.text, "text"))
        object.__setattr__(self, "rank", _require_positive_int(self.rank, "rank"))
        object.__setattr__(
            self,
            "metadata",
            _normalize_mapping(self.metadata, "metadata"),
        )

        normalized_terms = tuple(
            _require_non_empty(term, "matched_terms item")
            for term in self.matched_terms
        )
        if not normalized_terms:
            raise KeywordSearchValidationError("matched_terms must not be empty.")
        object.__setattr__(self, "matched_terms", normalized_terms)

        frequencies = dict(self.term_frequencies)
        for term, frequency in frequencies.items():
            _require_non_empty(term, "term_frequencies key")
            if frequency <= 0:
                raise KeywordSearchValidationError(
                    "term_frequencies values must be greater than zero."
                )
        object.__setattr__(self, "term_frequencies", frequencies)

    def to_dict(self) -> dict[str, Any]:
        """Return result as a JSON-serializable dictionary."""
        return {
            "document_id": self.document_id,
            "rank": self.rank,
            "score": self.score,
            "text": self.text,
            "metadata": dict(self.metadata),
            "matched_terms": list(self.matched_terms),
            "term_frequencies": dict(self.term_frequencies),
        }


class LocalKeywordIndex:
    """Small local BM25-style keyword index.

    Term counts are keyed by the folded token (fold_plural); a document's length
    is still its number of tokens, so folding changes no length.
    """

    def __init__(
        self,
        documents: Sequence[KeywordSearchDocument],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise KeywordSearchValidationError("k1 must be greater than zero.")
        if not 0 <= b <= 1:
            raise KeywordSearchValidationError("b must be between 0 and 1.")

        self._documents = tuple(documents)
        self._k1 = float(k1)
        self._b = float(b)
        tokens_per_document = tuple(
            tokenize_keyword_text(document.text) for document in self._documents
        )
        self._term_frequencies = tuple(
            Counter(fold_plural(token) for token in tokens) for tokens in tokens_per_document
        )
        self._document_lengths = tuple(len(tokens) for tokens in tokens_per_document)
        self._average_document_length = (
            sum(self._document_lengths) / len(self._document_lengths)
            if self._document_lengths
            else 0.0
        )
        self._document_frequency = self._build_document_frequency()

    @property
    def document_count(self) -> int:
        """Return indexed document count."""
        return len(self._documents)

    @property
    def average_document_length(self) -> float:
        """Return average tokenized document length."""
        return self._average_document_length

    def search(self, request: KeywordSearchRequest) -> list[KeywordSearchResult]:
        """Search documents with BM25-style sparse scoring.

        Each query term is scored under its folded form, once. matched_terms and
        term_frequencies name the first query word that gave that form.
        """
        query_word_of_key: dict[str, str] = {}
        for term in keyword_query_terms(request.query):
            query_word_of_key.setdefault(fold_plural(term), term)
        if not query_word_of_key:
            return []
        query_terms = tuple(query_word_of_key)

        scored_results: list[
            tuple[
                float,
                KeywordSearchDocument,
                tuple[str, ...],
                dict[str, int],
            ]
        ] = []

        for document, frequencies, document_length in zip(
            self._documents,
            self._term_frequencies,
            self._document_lengths,
            strict=True,
        ):
            if not self._matches_filters(document.metadata, request.filters):
                continue

            score = self._score_document(
                query_terms=query_terms,
                term_frequencies=frequencies,
                document_length=document_length,
            )
            if score <= 0:
                continue

            matched_keys = tuple(term for term in query_terms if frequencies.get(term, 0) > 0)
            matched_terms = tuple(query_word_of_key[key] for key in matched_keys)
            term_frequency_trace = {
                query_word_of_key[key]: int(frequencies[key])
                for key in matched_keys
            }
            scored_results.append(
                (
                    score,
                    document,
                    matched_terms,
                    term_frequency_trace,
                )
            )

        ranked = sorted(
            scored_results,
            key=lambda item: (-item[0], item[1].document_id),
        )[: request.top_k]

        return [
            KeywordSearchResult(
                document_id=document.document_id,
                score=round(score, 12),
                text=document.text,
                metadata=document.metadata,
                rank=index,
                matched_terms=matched_terms,
                term_frequencies=term_frequencies,
            )
            for index, (score, document, matched_terms, term_frequencies) in enumerate(
                ranked,
                start=1,
            )
        ]

    def _build_document_frequency(self) -> Counter[str]:
        frequencies: Counter[str] = Counter()
        for term_frequencies in self._term_frequencies:
            frequencies.update(term_frequencies.keys())
        return frequencies

    def _score_document(
        self,
        *,
        query_terms: Sequence[str],
        term_frequencies: Counter[str],
        document_length: int,
    ) -> float:
        if not self._documents or self._average_document_length <= 0:
            return 0.0

        score = 0.0
        corpus_size = len(self._documents)

        for term in query_terms:
            frequency = term_frequencies.get(term, 0)
            if frequency <= 0:
                continue

            document_frequency = self._document_frequency.get(term, 0)
            inverse_document_frequency = math.log(
                1.0
                + (
                    (corpus_size - document_frequency + 0.5)
                    / (document_frequency + 0.5)
                )
            )
            denominator = frequency + self._k1 * (
                1.0
                - self._b
                + self._b * (document_length / self._average_document_length)
            )
            score += inverse_document_frequency * (
                (frequency * (self._k1 + 1.0)) / denominator
            )

        return score

    @staticmethod
    def _matches_filters(
        metadata: Mapping[str, Any],
        filters: Mapping[str, Any],
    ) -> bool:
        for field_name, expected_value in filters.items():
            if metadata.get(field_name) != expected_value:
                return False
        return True
