"""Totals questions: a question about a count, a sum or a ranking needs a summary record.

"How many orders were there?", "Which campaign had the most clicks?" and
"What is the average order value?" ask about all the rows of a source at once.
A record about one row cannot answer them: one user's record does not say how
many users there are, and the record that happens to rank first is not the
highest of anything. Before this rule such a question was answered from
whichever single records shared its words.

The rule: a totals question is searched and answered only from summary
records, the records a source writes about all of its rows (today the KPI
summary records of the lakehouse marts). When no summary record clears the
relevance gate, the answer is refused before the provider is called, with the
reason no_summary_record.

What a totals question is: it holds one of the words in TOTALS_WORDS and names
no id (project5_ai.api.named_ids). "How much has user 1000 spent?" names a
user, so it is a question about that user's record and not a totals question.
The totals words say what kind of question it is and nothing about its topic,
so they are left out of the question when its coverage of a record is
computed: "many" and "most" are in no record and would otherwise count
against every one.

What the rule does not see: a comparison written without one of the words
("Are there more anomalies for users than for products?"), and a totals
question that also names an id.
"""

from __future__ import annotations

import re
from typing import Final

from project5_ai.api.named_ids import named_ids

NO_SUMMARY_RECORD_REASON: Final[str] = "no_summary_record"
# Words that make a question a totals question. They are a choice, checked on
# the tuning questions; nothing reads them from the environment or a request.
TOTALS_WORDS: Final[frozenset[str]] = frozenset(
    {
        "many", "much", "most", "least", "fewest", "highest", "lowest",
        "total", "average", "overall", "top", "best", "worst",
    }
)  # fmt: skip
_WORD_PATTERN = re.compile(r"[A-Za-z]+")
# How the text of a record shows that it is a summary record.
_SUMMARY_RECORD_PATTERN = re.compile(r"\bKPI summary\b")
# The summary of a whole source names itself "<subject>_totals" (campaign_totals,
# revenue_totals); a summary of one group of it does not (campaign_channel_email).
_OVERALL_SUMMARY_PATTERN = re.compile(r"\bKPI summary [a-z0-9_]+_totals:")
# A summary record names itself in its opening words.
_SUMMARY_OPENING_LENGTH: Final[int] = 160


def is_totals_question(query: str) -> bool:
    """Return whether a question holds a totals word and names no id."""
    words = {match.group().casefold() for match in _WORD_PATTERN.finditer(query)}
    return bool(words & TOTALS_WORDS) and not named_ids(query)


def without_totals_words(query: str) -> str:
    """Return a question without its totals words, for the coverage of a record."""
    return _WORD_PATTERN.sub(
        lambda match: "" if match.group().casefold() in TOTALS_WORDS else match.group(),
        query,
    )


def is_summary_record(text: str) -> bool:
    """Return whether a record text is a summary record: one about all the rows of a source."""
    return _SUMMARY_RECORD_PATTERN.search(text[:_SUMMARY_OPENING_LENGTH]) is not None


def is_overall_summary_record(text: str) -> bool:
    """Return whether a record text is the summary of a whole source, not of one group of it."""
    return _OVERALL_SUMMARY_PATTERN.search(text[:_SUMMARY_OPENING_LENGTH]) is not None


def summary_rank(text: str) -> int:
    """Return 0 for the summary of a whole source, 1 for another summary, 2 for any other record."""
    if is_overall_summary_record(text):
        return 0
    return 1 if is_summary_record(text) else 2
