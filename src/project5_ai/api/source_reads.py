"""The source reads of an index manifest, and the read-limit sentence of an answer.

_source_reads parses the source_reads of a manifest for GET /index/summary.
read_limit_note uses it to say, in one sentence, that the records an answer
kept come from a bounded read, so a count or comparison describes that slice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from project5_ai.api.schemas import IndexBatchRunSourceRead, IndexSourceRead

_SOURCE_READ_KEYS = frozenset({"records_read", "slice_limit", "truncated"})
_RUN_READ_KEYS = frozenset({"batch_run_id", "selection_row_count"})


def _batch_run_fields(entry: dict[str, Any], records_read: int) -> dict[str, Any] | None:
    """Return the well-formed run fields of a source read, or None."""
    run_id = entry.get("batch_run_id")
    selection = entry.get("selection_row_count")
    if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
        return None
    if isinstance(selection, bool) or not isinstance(selection, int):
        return None
    if selection < records_read or entry.get("truncated") != (selection > records_read):
        return None
    if run_id is None and selection != 0:
        return None
    return {"batch_run_id": run_id, "selection_row_count": selection}


def _source_reads(value: Any) -> dict[str, IndexBatchRunSourceRead | IndexSourceRead]:
    """Return the well-formed source reads of a manifest.

    A manifest written before source reads were recorded has none, and the
    result is empty: the read of its sources is not known. An entry that is
    not well formed is left out, never repaired. An entry of a source read
    from one batch run also carries batch_run_id and selection_row_count.
    """
    reads: dict[str, IndexBatchRunSourceRead | IndexSourceRead] = {}
    if not isinstance(value, dict):
        return reads

    for source_id, entry in value.items():
        if not isinstance(source_id, str) or not isinstance(entry, dict):
            continue
        records_read = entry.get("records_read")
        slice_limit = entry.get("slice_limit")
        truncated = entry.get("truncated")
        if (
            set(entry) not in (_SOURCE_READ_KEYS, _SOURCE_READ_KEYS | _RUN_READ_KEYS)
            or isinstance(records_read, bool)
            or not isinstance(records_read, int)
            or records_read < 0
            or not isinstance(truncated, bool)
            or (
                slice_limit is not None
                and (
                    isinstance(slice_limit, bool)
                    or not isinstance(slice_limit, int)
                    or slice_limit < 1
                )
            )
        ):
            continue
        if set(entry) == _SOURCE_READ_KEYS:
            reads[source_id] = IndexSourceRead(
                records_read=records_read,
                slice_limit=slice_limit,
                truncated=truncated,
            )
            continue
        run_fields = _batch_run_fields(entry, records_read)
        if run_fields is None:
            continue
        reads[source_id] = IndexBatchRunSourceRead(
            records_read=records_read,
            slice_limit=slice_limit,
            truncated=truncated,
            **run_fields,
        )

    return reads


PREDICTIONS_SOURCE_ID = "project4.postgres.prediction_outputs"
USERS_SOURCE_ID = "project1.api.features"
READ_LIMIT_SENTENCE = (
    "Read limit: these records come from a bounded read ({clauses}), so a count or "
    "comparison here describes those records, not the whole source."
)


def _read_limit_clause(source_id: str, read: IndexSourceRead) -> str:
    """Return what one truncated read took, in words."""
    if source_id == PREDICTIONS_SOURCE_ID and isinstance(read, IndexBatchRunSourceRead):
        return (
            f"{read.records_read:,} of the {read.selection_row_count:,} anomalies of "
            f"batch run {read.batch_run_id}"
        )
    if source_id == USERS_SOURCE_ID:
        return f"the first {read.records_read:,} users the feature API returned (it holds more)"
    return f"{read.records_read:,} records of {source_id} (the source holds more)"


def read_limit_note(
    manifest: Mapping[str, Any] | None,
    kept_source_ids: Sequence[str],
) -> tuple[str | None, dict[str, dict[str, Any]] | None]:
    """Return the read-limit sentence and its metadata for the sources an answer kept.

    There is one clause per kept source whose read was truncated, in source-id
    order. A manifest that is None, not a mapping, or without a well-formed read
    of a kept truncated source gives (None, None). The metadata holds, per such
    source, the fields of its read as the manifest records them.
    """
    if not isinstance(manifest, Mapping):
        return None, None
    reads = _source_reads(manifest.get("source_reads"))

    clauses: list[str] = []
    metadata: dict[str, dict[str, Any]] = {}
    for source_id in sorted({item for item in kept_source_ids if isinstance(item, str)}):
        read = reads.get(source_id)
        if read is None or not read.truncated:
            continue
        clauses.append(_read_limit_clause(source_id, read))
        metadata[source_id] = read.model_dump()

    if not clauses:
        return None, None
    return READ_LIMIT_SENTENCE.format(clauses=" and ".join(clauses)), metadata
