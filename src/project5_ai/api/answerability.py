"""Questions the kept records cannot answer, refused before the provider is called.

The relevance gate and the named-id check decide whether the kept records are
about the question. Four kinds of question can be about the records and still
not be answerable from them; each is refused with the reason
not_answerable_from_records, and answer_metadata["not_answerable"] says which:

- "who": a question that asks who did something ("Who approved v008 for
  production?") is answerable only when a kept record names someone: a field
  whose label ends in "by" ("Triggered by: ...") or a record about a user
  ("User user_002 performed ...", "User id: 42"). The model registry records
  name no approver, so that question is refused instead of answered with the
  status of v008.
- "negated_status": a question that asks for a record without a status ("Show
  me a user that is not anomalous", "a non-anomalous user") is refused when
  every kept record has that status. The index holds a bounded read of
  anomalies only, so it has no user that is not anomalous. Before that check
  the question is turned round (without_negated_status): for "Which model is not
  in production?" the records that are in production are set aside, and the
  answer comes from the others. When no other record of that kind is left, the
  question is refused. "Never in production" and "no longer in production" ask
  about the past, which a status does not tell, so they are refused. A question
  that names an id is not turned round.
- "comparison": a question that compares two groups or values ("Do anomalous
  users spend more than normal users?", "Is v008 better than v007?") needs
  records to be combined, which no answer provider here does from quotes; the
  records cannot settle it.
- "which_<thing>": a question that asks which product, campaign, customer or
  user ("Which product did user 42 view?") is answerable only when a kept
  record names one ("for product sku_009", "Product id: 107", "Entity type:
  product. Entity id: ...", "Rank 1: ..."). A record that only counts views
  of products names none.

Each rule reads only the question and the kept records' text; it changes
nothing that was retrieved, and a question none of them matches is answered
as before.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Final

from project5_ai.api.named_ids import named_ids

if TYPE_CHECKING:
    from project5_ai.api.schemas import RetrievedDocument

NOT_ANSWERABLE_REASON: Final[str] = "not_answerable_from_records"

_WHO = re.compile(r"^\s*who\b|\bwho\s+(?:approved|triggered|did|made|ran|created)\b", re.IGNORECASE)
_ACTOR = re.compile(
    r"\b[A-Z][a-z ]* by: \S|\bUser \S+ performed\b|\bUser id: \S|\bEntity type: user\b"
)

_NEGATED = re.compile(r"\b(?:not|never)\s+(?:an?\s+)?([a-z_]+)|\bnon-?([a-z_]+)", re.IGNORECASE)
# The status a question word negates, as the records write it.
_STATUS_OF: Final[dict[str, str]] = {
    "anomalous": "anomaly",
    "anomaly": "anomaly",
    "anomalies": "anomaly",
    "flagged": "anomaly",
    "normal": "normal",
    "production": "production",
    "retired": "retired",
    "archived": "archived",
}
_RECORD_STATUS = re.compile(r"\b(?:Prediction label|Status): (\w+)\.")

# A negation, then the word it denies: "is not in production", "isn't currently
# archived", "was never in production", "no longer active", "non-anomalous".
_NEGATED_STATUS = re.compile(
    r"\b(?:(?P<past>never|no\s+longer)|not|[a-z]+n['\u2019]t|(?:is|are|was|were)nt)\s+"
    r"(?:(?:a|an|in|the|yet|been|currently|now)\s+){0,3}(?P<word>[a-z]+)"
    r"|\bnon-?(?P<joined>[a-z]+)",
    re.IGNORECASE,
)
# The fields that say whether a record has the denied status, and the value that says it has.
_FIELDS_OF: Final[dict[str, tuple[str, ...]]] = {
    **{
        word: (f"Prediction label: {value}", f"Status: {value}")
        for word, value in _STATUS_OF.items()
    },
    "completed": ("Campaign status: completed",),
    "active": ("Active: true", "Campaign status: active"),
    "approved": ("Approved for production: true",),
}

_COMPARISON = re.compile(
    r"\b(?:more|less|fewer|higher|lower|greater|bigger|smaller|better|worse|faster|slower)\s+than\b"
    r"|\bcompared?\s+(?:to|with)\b|\bversus\b|\bvs\.?\s",
    re.IGNORECASE,
)

_WHICH = re.compile(
    r"\bwhich\s+(products?|campaigns?|customers?|users?)\b"
    r"(?!\s+(?:category|categories|ids?|names?|version))",
    re.IGNORECASE,
)
_NAMES: Final[dict[str, re.Pattern[str]]] = {
    "product": re.compile(
        r"\bfor product \S|\bProduct (?:id|name): \S|\bEntity type: product\. Entity id: \S"
        r"|\bRank 1: \S|\bsku_\w+"
    ),
    "campaign": re.compile(
        r"\bCampaign (?:id|name): \S|\bEntity type: campaign\. Entity id: \S"
        r"|\bRank 1: \S"
    ),
    "customer": re.compile(
        r"\bCustomer id: \S|\bEntity type: (?:web_)?customer\. Entity id: \S|\bRank 1: \S"
    ),
    "user": re.compile(
        r"\bUser id: \S|\bUser \S+ performed\b|\bEntity type: user\. Entity id: \S"
        r"|\buser feature record \S|\bRank 1: \S"
    ),
}


def _who_without_actor(question: str, texts: Sequence[str]) -> bool:
    return bool(_WHO.search(question)) and not any(_ACTOR.search(text) for text in texts)


def _negated_status_held_by_all(question: str, texts: Sequence[str]) -> bool:
    for match in _NEGATED.finditer(question):
        status = _STATUS_OF.get((match[1] or match[2] or "").casefold())
        if status is None:
            continue
        statuses = [found.casefold() for text in texts for found in _RECORD_STATUS.findall(text)]
        if statuses and all(found == status for found in statuses):
            return True
    return False


def without_negated_status(
    question: str,
    results: Sequence[RetrievedDocument],
) -> tuple[list[RetrievedDocument], bool]:
    """Return the results without the records whose status the question denies, and a refusal.

    The refusal is true when the question cannot be turned round: nothing of
    the kind of the removed records is left, or it asks about the past.
    """
    kept = list(results)
    if named_ids(question):
        return kept, False
    for match in _NEGATED_STATUS.finditer(question):
        fields = _FIELDS_OF.get((match["word"] or match["joined"]).casefold())
        if fields is None:
            continue
        if match["past"]:
            return kept, True
        removed = [
            result for result in kept if any(f"{field}." in result.text for field in fields)
        ]
        if not removed:
            continue
        kinds = {result.metadata.get("source_entity") for result in removed}
        kept = [result for result in kept if result not in removed]
        if not any(result.metadata.get("source_entity") in kinds for result in kept):
            return list(results), True
    return kept, False


def _which_thing_not_named(question: str, texts: Sequence[str]) -> str | None:
    match = _WHICH.search(question)
    if not match:
        return None
    thing = match[1].casefold().removesuffix("s")
    if any(_NAMES[thing].search(text) for text in texts):
        return None
    return thing


def not_answerable_kind(question: str, texts: Sequence[str]) -> str | None:
    """Return why the kept records cannot answer the question, or None when they may.

    The kinds are "who", "negated_status", "comparison" and "which_<thing>".
    """
    if not texts:
        return None
    if _who_without_actor(question, texts):
        return "who"
    if _negated_status_held_by_all(question, texts):
        return "negated_status"
    if _COMPARISON.search(question):
        return "comparison"
    thing = _which_thing_not_named(question, texts)
    if thing is not None:
        return f"which_{thing}"
    return None
