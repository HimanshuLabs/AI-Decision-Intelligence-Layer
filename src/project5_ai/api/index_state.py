"""One verdict on the local vector index, shared by everything that reports it.

GET /ready, GET /index/status, GET /index/summary and the two index gauges all
read the same IndexState from one IndexStateCache, so they cannot disagree.

The verdict follows the search path. The search script reads the index with
resolve_index_snapshot and refuses to search when that returns nothing or
raises. read_index_state calls the same function and maps its outcomes:

- no manifest at all: status "empty", reason "index_missing". The search
  script reports a missing index.
- the files do not match the manifest, or the term statistics match it but
  cannot be parsed: status "error", reason "index_inconsistent". The search
  script reports an inconsistent index.
- the manifest or a file it names cannot be read or parsed: status "error",
  reason "index_unreadable". The search script fails.
- a complete index with no documents: status "empty", reason "index_empty".
- a complete index with documents: status "ok", reason "ok".

The cache reads the index only when the signature of its files changed; see
index_files_signature. Reading means hashing the documents and vectors files
once, hashing and parsing the term statistics file when the manifest names
one, and counting the lines of the documents file once. The statistics are
parsed by the function the search parses them with, check_term_statistics
calling read_term_statistics, so a file the search refuses is refused here.
An index whose manifest names no term statistics is complete without them and
gets the same verdict as before.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final

from project5_ai.api.metrics import IndexFilesSignature, index_files_signature
from project5_ai.indexing.index_snapshot import (
    IndexSnapshotError,
    check_term_statistics,
    resolve_index_snapshot,
)
from project5_ai.logging_config import get_logger

INDEX_STATUS_OK: Final[str] = "ok"
INDEX_STATUS_EMPTY: Final[str] = "empty"
INDEX_STATUS_ERROR: Final[str] = "error"

REASON_OK: Final[str] = "ok"
REASON_INDEX_MISSING: Final[str] = "index_missing"
REASON_INDEX_EMPTY: Final[str] = "index_empty"
REASON_INDEX_INCONSISTENT: Final[str] = "index_inconsistent"
REASON_INDEX_UNREADABLE: Final[str] = "index_unreadable"

# Every reason, with the one sentence a client may see for it. No sentence
# carries a path or the text of an error.
INDEX_REASON_MESSAGES: Final[dict[str, str]] = {
    REASON_OK: "The index is complete and has documents.",
    REASON_INDEX_MISSING: "No index is present.",
    REASON_INDEX_EMPTY: "The index has no documents.",
    REASON_INDEX_INCONSISTENT: "The index files do not match their manifest.",
    REASON_INDEX_UNREADABLE: "The index could not be read.",
}

INDEX_STATE_LOGGER = get_logger("project5_ai.api.service")
INDEX_READ_FAILED_EVENT: Final[str] = "index.read_failed"


@dataclass(frozen=True, slots=True)
class IndexState:
    """What one read of the index found."""

    status: str
    reason: str
    document_count: int = 0
    embedding_model: str | None = None
    embedding_model_version: str | None = None
    manifest: dict[str, Any] = field(default_factory=dict)
    error_class: str | None = None

    @property
    def is_ready(self) -> bool:
        """Return whether the index can answer a search with documents."""
        return self.status == INDEX_STATUS_OK

    @property
    def message(self) -> str:
        """Return the fixed sentence for the reason."""
        return INDEX_REASON_MESSAGES[self.reason]


def failed_index_state(reason: str, error: BaseException) -> IndexState:
    """Return the state of an index that could not be read. Only the class is kept."""
    return IndexState(
        status=INDEX_STATUS_ERROR,
        reason=reason,
        error_class=type(error).__name__,
    )


def _first_record_and_count(documents_path: Path) -> tuple[dict[str, Any], int]:
    """Return the first record of the documents file and the number of records."""
    first: dict[str, Any] = {}
    count = 0

    with documents_path.open("r", encoding="utf-8") as file:
        for line in file:
            normalized = line.strip()
            if not normalized:
                continue
            if count == 0:
                payload = json.loads(normalized)
                if isinstance(payload, dict):
                    first = payload
            count += 1

    return first, count


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def read_index_state(index_path: Path) -> IndexState:
    """Read the index the way the search path does and return the verdict.

    It raises nothing for an index that is missing, inconsistent or unreadable:
    each is a state. See the module text for the mapping.
    """
    try:
        resolved = resolve_index_snapshot(index_path)
        if resolved is not None:
            check_term_statistics(index_path, resolved)
    except IndexSnapshotError as exc:
        return failed_index_state(REASON_INDEX_INCONSISTENT, exc)
    except (OSError, ValueError) as exc:
        return failed_index_state(REASON_INDEX_UNREADABLE, exc)

    if resolved is None:
        return IndexState(status=INDEX_STATUS_EMPTY, reason=REASON_INDEX_MISSING)

    try:
        first_record, document_count = _first_record_and_count(resolved.documents_path)
    except (OSError, ValueError) as exc:
        return failed_index_state(REASON_INDEX_UNREADABLE, exc)

    metadata = first_record.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    return IndexState(
        status=INDEX_STATUS_OK if document_count > 0 else INDEX_STATUS_EMPTY,
        reason=REASON_OK if document_count > 0 else REASON_INDEX_EMPTY,
        document_count=document_count,
        embedding_model=_optional_text(
            metadata.get("embedding_model") or first_record.get("embedding_model")
        ),
        embedding_model_version=_optional_text(
            metadata.get("embedding_model_version")
            or first_record.get("embedding_model_version")
        ),
        manifest=dict(resolved.manifest),
    )


INDEX_STATUSES: Final[tuple[str, ...]] = (INDEX_STATUS_OK, INDEX_STATUS_EMPTY, INDEX_STATUS_ERROR)


def is_valid_index_state(state: object) -> bool:
    """Return whether a reader returned a verdict the service can report.

    The status and the reason must each be one of the fixed values, and the
    document count a non-negative integer. Anything else is not reported as it
    is: the cache turns it into the state "error".
    """
    if not isinstance(state, IndexState):
        return False
    count = state.document_count
    return (
        state.status in INDEX_STATUSES
        and state.reason in INDEX_REASON_MESSAGES
        and isinstance(count, int)
        and not isinstance(count, bool)
        and count >= 0
    )


class IndexStateCache:
    """Hold the last verdict on the index and renew it when the index changes.

    The index is written by another process, so the API cannot be told when it
    changes. get() compares the signature of the index files with the one it
    saw last and reads the index again only when they differ. An unchanged
    index therefore costs eight stat calls per call and is never read.

    The signature is taken before the index is read, and that earlier value is
    the one kept. A write that lands while the index is being read therefore
    leaves a signature that differs from the kept one, and the next call reads
    the index once more.

    get() never raises. Whatever read_state raises becomes the state "error"
    with the reason "index_unreadable". Each read that ends in an error state
    writes one log line with the reason and the class of the error, and no
    path and no error text. Because the index is read once per change, that is
    one line per change of the index.

    get() reads files. Call it from a worker thread, never from the event
    loop.
    """

    def __init__(self, *, index_path: Path, read_state: Callable[[], IndexState]) -> None:
        self._index_path = index_path
        self._read_state = read_state
        self._lock = threading.Lock()
        self._signature: IndexFilesSignature | None = None
        self._state: IndexState | None = None
        self.read_count = 0

    def get(self) -> IndexState:
        """Return the verdict on the index as it is on disk now."""
        signature = index_files_signature(self._index_path)

        with self._lock:
            if self._state is not None and signature == self._signature:
                return self._state

            try:
                state = self._read_state()
            except Exception as exc:
                # Every error, on purpose: no caller may fail on the index.
                state = failed_index_state(REASON_INDEX_UNREADABLE, exc)
            if not is_valid_index_state(state):
                state = IndexState(
                    status=INDEX_STATUS_ERROR,
                    reason=REASON_INDEX_UNREADABLE,
                    error_class="InvalidIndexState",
                )

            self.read_count += 1
            self._signature = signature
            self._state = state

            if state.status == INDEX_STATUS_ERROR:
                INDEX_STATE_LOGGER.error(
                    "index read failed",
                    extra={
                        "event": INDEX_READ_FAILED_EVENT,
                        "reason": state.reason,
                        "error_class": state.error_class or "unknown",
                    },
                )
            return state
