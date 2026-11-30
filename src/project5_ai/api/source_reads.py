"""The source reads of an index manifest, and the read-limit sentence of an answer.

_source_reads parses the source_reads of a manifest for GET /index/summary.
read_limit_note uses it to say, in one sentence, that the records an answer
kept come from a bounded read, so a count or comparison describes that slice.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from project5_ai.api.schemas import IndexBatchRunSourceRead, IndexSourceRead
from project5_ai.display_names import display_identifier
from project5_ai.indexing.source_reads import checked_source_read


def _source_reads(value: Any) -> dict[str, IndexBatchRunSourceRead | IndexSourceRead]:
    """Return the well-formed source reads of a manifest.

    A manifest written before source reads were recorded has none, and the
    result is empty: the read of its sources is not known. An entry is kept
    only when it passes the index builder's own check (checked_source_read);
    one that does not is left out, never repaired. An entry of a source read
    from one batch run also carries batch_run_id and selection_row_count.
    """
    reads: dict[str, IndexBatchRunSourceRead | IndexSourceRead] = {}
    if not isinstance(value, dict):
        return reads

    for source_id, entry in value.items():
        if not isinstance(source_id, str):
            continue
        read = checked_source_read(entry)
        if read is None:
            continue
        if "batch_run_id" in read:
            reads[source_id] = IndexBatchRunSourceRead(**read)
        else:
            reads[source_id] = IndexSourceRead(**read)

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
    source = display_identifier(source_id)
    return f"{read.records_read:,} records of {source} (the source holds more)"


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
