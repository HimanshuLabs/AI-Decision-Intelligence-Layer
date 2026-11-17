"""Query stopwords shared by keyword search and the answer relevance gate.

These are words of a question that say nothing about its subject. Keyword
search removes them from the query only; documents keep every token.
"""

from __future__ import annotations

from typing import Final

QUERY_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "a", "about", "all", "also", "am", "an", "and", "any", "are", "as", "at",
        "be", "been", "but", "by", "can", "could", "describe", "did", "do", "does",
        "explain", "find", "for", "from", "give", "had", "has", "have", "he", "her",
        "his", "how", "i", "if", "in", "into", "is", "it", "its", "list", "me", "my",
        "no", "not", "of", "on", "or", "our", "please", "she", "should", "show", "so",
        "some", "tell", "than", "that", "the", "their", "them", "then", "there",
        "these", "they", "this", "those", "to", "us", "was", "we", "were", "what",
        "when", "where", "which", "who", "whom", "whose", "why", "will", "with",
        "would", "you", "your",
    }
)
