"""The check of one source read, shared by the index builder, the API and the run report.

A source read records how the read of one source went: records_read,
slice_limit (null for a source read in full) and truncated. A source read from
one batch run also records batch_run_id and selection_row_count. The index
builder writes only reads that pass checked_source_read; GET /index/summary,
the read-limit sentence and the run report use the same check, so a read the
builder would refuse is never shown.
"""

from __future__ import annotations

from typing import Any

SOURCE_READ_FIELDS = ("records_read", "slice_limit", "truncated")
RUN_READ_FIELDS = ("batch_run_id", "selection_row_count")


def _is_count(value: Any, *, minimum: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def checked_source_read(entry: Any) -> dict[str, Any] | None:
    """Return one source read with exactly its fields, or None when it is malformed.

    A source read has the three SOURCE_READ_FIELDS, or those and the two
    RUN_READ_FIELDS when it was read from one batch run.
    """
    if not isinstance(entry, dict):
        return None
    fields = SOURCE_READ_FIELDS
    if set(entry) == set(SOURCE_READ_FIELDS + RUN_READ_FIELDS):
        fields = SOURCE_READ_FIELDS + RUN_READ_FIELDS
    elif set(entry) != set(SOURCE_READ_FIELDS):
        return None
    records_read = entry["records_read"]
    limit = entry["slice_limit"]
    if not _is_count(records_read, minimum=0):
        return None
    if limit is not None and not _is_count(limit, minimum=1):
        return None
    if not isinstance(entry["truncated"], bool) or (entry["truncated"] and limit is None):
        return None
    if fields is not SOURCE_READ_FIELDS:
        run_id = entry["batch_run_id"]
        selection = entry["selection_row_count"]
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            return None
        if not _is_count(selection, minimum=records_read):
            return None
        if entry["truncated"] != (selection > records_read):
            return None
        if run_id is None and selection != 0:
            return None
    return {name: entry[name] for name in fields}
