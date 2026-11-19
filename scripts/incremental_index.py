"""Incrementally embed chunks and upsert a local NumPy vector index.

This script is the local-first indexing smoke path:

chunks.jsonl
    -> incremental change plan (no embedding needed)
    -> deterministic embeddings for new or changed chunks only
    -> selected vector upserts
    -> optional removal of entries missing from the input (--delete-missing)
    -> local vector index snapshot, staged and then renamed into place
    -> persisted watermark state

Generated index/state files are runtime artifacts and must not be committed.

Source reads. With --source-summary the manifest records, for every source of
the input, how its read went: source_reads maps the source_id to records_read,
slice_limit (null for a source read in full) and truncated. The summary must
describe the input: it must name exactly the sources of the chunks, with one
record per document. Entries of sources that the input does not contain are
kept from the previous manifest, except that a source the summary read with no
record, and of which the index holds no document, is recorded with that read.
A source with no entry is one whose read is not known; it is never reported
as not truncated. A source read from one batch run, the Project 4
predictions, also records batch_run_id (null when Project 4 held no batch
run) and selection_row_count.

A batch-run read replaces its source. When the summary entry of a source
carries batch_run_id, the documents of that source in the index after the run
must be exactly the documents of that source in the input; entries removed by
--delete-missing in the same run count as removed. A run that would keep any
other document of that source, such as one from an earlier batch run, is
refused before anything is written, and the operator builds a fresh index in a
new directory instead. Sources without batch_run_id, and runs without
--source-summary, are not checked.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Iterator, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from project5_ai.embeddings.deterministic import (  # noqa: E402
    DEFAULT_DETERMINISTIC_DIMENSION,
    DeterministicEmbeddingProvider,
)
from project5_ai.embeddings.models import EmbeddingRequest  # noqa: E402
from project5_ai.indexing.index_snapshot import (  # noqa: E402
    DOCUMENTS_FILENAME,
    MANIFEST_FILENAME,
    VECTORS_FILENAME,
    index_writer_lock,
    load_index_snapshot,
    recover_index_snapshot,
    write_index_snapshot,
)
from project5_ai.indexing.indexer import (  # noqa: E402
    apply_incremental_plan,
    build_source_key,
    plan_incremental_index,
    plan_index_deletions,
    plan_stale_chunk_deletions,
    reconcile_state_with_index,
)
from project5_ai.indexing.watermarks import (  # noqa: E402
    FileWatermarkStore,
    WatermarkState,
)
from project5_ai.vector_store import VectorDocument  # noqa: E402

DEFAULT_COLLECTION_NAME = "project5_local"
DEFAULT_INDEX_VERSION = "local-index-v001"
SOURCE_READS_KEY = "source_reads"
SOURCE_READ_FIELDS = ("records_read", "slice_limit", "truncated")
RUN_READ_FIELDS = ("batch_run_id", "selection_row_count")


def current_utc_isoformat() -> str:
    """Return the current timezone-aware UTC timestamp as ISO-8601."""
    return datetime.now(UTC).isoformat()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Incrementally index local RAG chunks.",
    )
    parser.add_argument(
        "--chunks",
        required=True,
        type=Path,
        help="Input chunk JSONL path.",
    )
    parser.add_argument(
        "--index-dir",
        required=True,
        type=Path,
        help="Directory where local vector index files are stored.",
    )
    parser.add_argument(
        "--state-dir",
        required=True,
        type=Path,
        help="Directory where incremental indexing state is stored.",
    )
    parser.add_argument(
        "--collection-name",
        default=DEFAULT_COLLECTION_NAME,
        help="Logical vector collection name.",
    )
    parser.add_argument(
        "--index-version",
        default=DEFAULT_INDEX_VERSION,
        help="Logical index version used for re-index decisions.",
    )
    parser.add_argument(
        "--dimension",
        default=DEFAULT_DETERMINISTIC_DIMENSION,
        type=int,
        help="Deterministic embedding dimension.",
    )
    parser.add_argument(
        "--delete-missing",
        action="store_true",
        help=(
            "Remove indexed entries that are absent from the input, but only for "
            "sources that the input contains. Off by default."
        ),
    )
    parser.add_argument(
        "--max-delete-fraction",
        default=0.5,
        type=float,
        help=(
            "With --delete-missing, refuse the run when it would delete more than "
            "this share of the indexed entries from the sources in the input."
        ),
    )
    parser.add_argument(
        "--source-summary",
        default=None,
        type=Path,
        help=(
            "Extraction summary written with the input. With it the manifest records, "
            "per source, the records read, the slice limit and whether the read was "
            "truncated."
        ),
    )
    return parser.parse_args()


def compute_sha256(path: Path) -> str:
    """Return SHA-256 digest for a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file."""
    if not path.exists():
        raise FileNotFoundError(f"input file does not exist: {path}")

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {path} at line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(payload, dict):
                raise ValueError(
                    f"invalid JSONL record in {path} at line {line_number}: "
                    "expected object."
                )

            yield payload


def require_string(record: Mapping[str, Any], field_name: str) -> str:
    """Return a required non-empty string field from a record."""
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"record missing required string field: {field_name}.")
    return value.strip()


def optional_mapping(record: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    """Return an optional mapping field as a dictionary."""
    value = record.get(field_name)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"record field must be an object: {field_name}.")
    return dict(value)


def build_embedding_request(
    chunk_record: Mapping[str, Any],
    *,
    provider: DeterministicEmbeddingProvider,
) -> EmbeddingRequest:
    """Build an embedding request from one chunk record."""
    chunk_id = require_string(chunk_record, "chunk_id")
    chunk_hash = require_string(chunk_record, "chunk_hash")
    text = require_string(chunk_record, "text")
    metadata = optional_mapping(chunk_record, "metadata")

    metadata.update(
        {
            "chunk_hash": chunk_hash,
            "word_count": chunk_record.get("word_count"),
            "embedding_provider": provider.provider_name,
            "embedding_model": provider.model_name,
            "embedding_model_version": provider.model_version,
            "embedding_dimension": provider.dimension,
        }
    )

    return EmbeddingRequest(
        input_id=chunk_id,
        text=text,
        metadata=metadata,
    )


def build_index_requests(
    chunk_records: Sequence[Mapping[str, Any]],
    *,
    provider: DeterministicEmbeddingProvider,
) -> list[EmbeddingRequest]:
    """Return one embedding request per chunk record. Nothing is embedded here."""
    return [
        build_embedding_request(chunk_record, provider=provider)
        for chunk_record in chunk_records
    ]


def request_to_plan_record(request: EmbeddingRequest) -> dict[str, Any]:
    """Return the fields the change plan needs. No vector is computed for it."""
    return {
        "input_id": request.input_id,
        "text_hash": request.text_hash,
        "text": request.text,
        "metadata": dict(request.metadata),
    }


def embedding_payload_to_vector_document(
    payload: Mapping[str, Any],
) -> VectorDocument:
    """Convert one embedding payload to a vector document."""
    input_id = payload.get("input_id")
    vector = payload.get("vector")
    metadata = payload.get("metadata")
    text = payload.get("text")

    if not isinstance(input_id, str):
        raise ValueError("embedding payload input_id must be a string.")

    if not isinstance(vector, list):
        raise ValueError("embedding payload vector must be a list.")

    if not isinstance(metadata, dict):
        raise ValueError("embedding payload metadata must be an object.")

    if text is not None and not isinstance(text, str):
        raise ValueError("embedding payload text must be a string when provided.")

    return VectorDocument(
        document_id=input_id,
        vector=vector,
        metadata=metadata,
        text=text,
    )


def load_documents(path: Path) -> list[dict[str, Any]]:
    """Load vector document snapshot records from JSONL."""
    documents: list[dict[str, Any]] = []

    if not path.exists():
        return documents

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise ValueError(f"document line {line_number} must contain an object.")

            documents.append(payload)

    return documents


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


def load_source_reads(path: Path) -> dict[str, dict[str, Any]]:
    """Return the read of every successful source of an extraction summary."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    results = payload.get("results") if isinstance(payload, dict) else None
    if not isinstance(results, list):
        raise ValueError(f"source summary has no results list: {path}")

    reads: dict[str, dict[str, Any]] = {}
    for item in results:
        if not isinstance(item, dict) or item.get("status") != "success":
            continue
        source_id = item.get("source_id")
        candidate = {
            "records_read": item.get("record_count"),
            "slice_limit": item.get("slice_limit"),
            "truncated": item.get("truncated"),
        }
        if any(name in item for name in RUN_READ_FIELDS):
            candidate.update({name: item.get(name) for name in RUN_READ_FIELDS})
        read = checked_source_read(candidate)
        if not isinstance(source_id, str) or not source_id or read is None:
            raise ValueError(
                f"source summary does not record record_count, slice_limit and truncated "
                f"for every source, with batch_run_id and selection_row_count for a "
                f"source read from a batch run: {path}. Nothing was changed. Run the "
                "extract stage again."
            )
        reads[source_id] = read
    return reads


def require_summary_describes_input(
    source_reads: Mapping[str, Mapping[str, Any]],
    requests: Sequence[EmbeddingRequest],
) -> None:
    """Refuse a summary that was not written with these chunks."""
    documents_by_source: dict[str, set[Any]] = {}
    for request in requests:
        source_id = request.metadata.get("source_id")
        if isinstance(source_id, str) and source_id:
            documents_by_source.setdefault(source_id, set()).add(
                request.metadata.get("parent_document_id") or request.input_id
            )

    found = {source_id: len(documents) for source_id, documents in documents_by_source.items()}
    stated = {
        source_id: read["records_read"]
        for source_id, read in source_reads.items()
        if read["records_read"] > 0
    }
    if found != stated:
        raise ValueError(
            "the source summary does not describe the input chunks: the chunks hold "
            f"{sum(found.values())} documents from {len(found)} sources, the summary "
            f"states {sum(stated.values())} records from {len(stated)} sources. Nothing "
            "was changed. Either the summary was not written with these chunks (run the "
            "pipeline from the extract stage again), or two records of the extract map "
            "to the same document id and became one document; the sample and local "
            "modes do not refuse that at extraction."
        )


def require_batch_run_reads_replace_their_source(
    source_reads: Mapping[str, Mapping[str, Any]],
    requests: Sequence[EmbeddingRequest],
    documents: Mapping[str, VectorDocument],
) -> None:
    """Refuse a run that would leave documents of an earlier batch run in the index.

    A source read from one batch run holds that run and nothing else, so after
    the run the index must hold exactly the input's documents of that source.
    documents is the index as this run would write it, after its upserts and
    deletions. Sources read without a batch run are not checked here.
    """
    for source_id, read in sorted(source_reads.items()):
        if "batch_run_id" not in read:
            continue
        input_ids = {
            request.input_id
            for request in requests
            if request.metadata.get("source_id") == source_id
        }
        extra = {
            document_id: document.metadata.get("parent_document_id") or document_id
            for document_id, document in documents.items()
            if document.metadata.get("source_id") == source_id
            and document_id not in input_ids
        }
        if extra:
            run_id = read["batch_run_id"]
            run_text = "no batch run" if run_id is None else f"batch run {run_id}"
            raise ValueError(
                f"refusing to index {source_id}: the read is of {run_text}, but the index "
                f"would also hold {len(set(extra.values()))} documents ({len(extra)} entries) "
                "of this source that the read does not contain, from an earlier read. "
                "Nothing was changed. Build a fresh index in a new directory instead; see "
                "'Rebuilding the index after a source was replaced' in "
                "docs/operations_runbook.md."
            )


def collect_source_ids(metadata_of: Any) -> set[str]:
    """Return the source_id values of an iterable of metadata objects."""
    return {
        source_id
        for source_id in (metadata.get("source_id") for metadata in metadata_of)
        if isinstance(source_id, str) and source_id
    }


def merge_source_reads(
    *,
    previous: Any,
    current: Mapping[str, Mapping[str, Any]] | None,
    input_source_ids: set[str],
    indexed_source_ids: set[str],
) -> dict[str, dict[str, Any]]:
    """Return the source reads of the new manifest.

    A source of this input takes the entry of this run's summary, or none when
    the run has no summary. A source this run's summary read with no record,
    and of which the index holds no document, takes that entry too: its read
    is known and found nothing, such as a prediction read when Project 4 holds
    no batch run. Any other source keeps its previous entry. Any other source
    with no document left in the index has no entry.
    """
    kept = previous if isinstance(previous, dict) else {}
    merged: dict[str, dict[str, Any]] = {}
    empty_reads = {
        source_id
        for source_id, read in (current or {}).items()
        if read.get("records_read") == 0 and source_id not in indexed_source_ids
    }

    for source_id in sorted(indexed_source_ids | empty_reads):
        if source_id in input_source_ids or source_id in empty_reads:
            entry = current.get(source_id) if current is not None else None
        else:
            entry = kept.get(source_id)
        checked = checked_source_read(entry)
        if checked is not None:
            merged[source_id] = checked

    return merged


def load_existing_index(index_dir: Path) -> tuple[dict[str, VectorDocument], dict[str, Any]]:
    """Load the existing index snapshot, if present, with its manifest."""
    snapshot = load_index_snapshot(index_dir)

    if snapshot is None:
        stray_files = [
            name
            for name in (VECTORS_FILENAME, DOCUMENTS_FILENAME)
            if (index_dir / name).exists()
        ]
        if stray_files:
            raise FileNotFoundError(
                f"missing vector index manifest: {index_dir / MANIFEST_FILENAME}"
            )
        return {}, {}

    vectors = snapshot.vectors
    documents = snapshot.documents

    if vectors.ndim != 2:
        raise ValueError("vectors.npy must be a two-dimensional matrix.")

    if len(documents) != vectors.shape[0]:
        raise ValueError(
            "document count must match vector row count: "
            f"documents={len(documents)}, vectors={vectors.shape[0]}."
        )

    loaded: dict[str, VectorDocument] = {}

    for index, document in enumerate(documents):
        document_id = document.get("document_id")
        metadata = document.get("metadata")
        text = document.get("text")

        if not isinstance(document_id, str):
            raise ValueError(f"document row {index} missing document_id.")

        if not isinstance(metadata, dict):
            raise ValueError(f"document row {index} missing metadata object.")

        if text is not None and not isinstance(text, str):
            raise ValueError(f"document row {index} text must be a string or null.")

        loaded[document_id] = VectorDocument(
            document_id=document_id,
            vector=vectors[index].tolist(),
            metadata=metadata,
            text=text,
        )

    return loaded, dict(snapshot.manifest)


def load_existing_vector_documents(index_dir: Path) -> dict[str, VectorDocument]:
    """Load existing local vector index snapshot if present."""
    return load_existing_index(index_dir)[0]


def write_vector_index_snapshot(
    *,
    index_dir: Path,
    collection_name: str,
    index_version: str,
    chunks_path: Path,
    chunks_sha256: str,
    documents: Mapping[str, VectorDocument],
    upserted_count: int,
    skipped_count: int,
    embedding_provider: str,
    embedding_model: str,
    embedding_model_version: str,
    deleted_count: int = 0,
    source_reads: Mapping[str, Mapping[str, Any]] | None = None,
) -> None:
    """Write local vector index snapshot files."""
    if not documents:
        raise ValueError("cannot write empty vector index snapshot.")

    ordered_documents = [documents[key] for key in sorted(documents)]
    vectors = np.asarray(
        [document.vector for document in ordered_documents],
        dtype=np.float64,
    )
    document_lines = [
        json.dumps(
            {
                "document_id": document.document_id,
                "text": document.text,
                "metadata": dict(document.metadata),
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
        for document in ordered_documents
    ]

    write_index_snapshot(
        index_dir,
        vectors=vectors,
        document_lines=document_lines,
        manifest={
            "backend_name": "local_numpy",
            "collection_name": collection_name,
            "dimension": int(vectors.shape[1]),
            "embedding_provider": embedding_provider,
            "embedding_model": embedding_model,
            "embedding_model_version": embedding_model_version,
            "index_version": index_version,
            "input_sha256": chunks_sha256,
            "source_input": chunks_path.name,
            "updated_at": current_utc_isoformat(),
            "upserted_count": upserted_count,
            "skipped_count": skipped_count,
            "deleted_count": deleted_count,
            SOURCE_READS_KEY: {
                source_id: dict(read) for source_id, read in (source_reads or {}).items()
            },
            "vector_count": len(ordered_documents),
            "vector_dtype": str(vectors.dtype),
        },
    )


def source_keys_by_document_id(
    existing_documents: Mapping[str, VectorDocument],
    state: WatermarkState,
) -> dict[str, str | None]:
    """Return the source key of every entry in the index or the watermark state."""
    source_keys: dict[str, str | None] = {}

    for document_id, document in existing_documents.items():
        metadata = document.metadata
        source_keys[document_id] = build_source_key(
            metadata.get("source_project"),
            metadata.get("source_system"),
            metadata.get("source_entity"),
        )

    for document_id, tracked in state.documents.items():
        source_keys.setdefault(
            document_id,
            build_source_key(
                tracked.source_project,
                tracked.source_system,
                tracked.source_entity,
            ),
        )

    return source_keys


def require_matching_dimension(
    *,
    requested_dimension: int,
    existing_documents: Mapping[str, VectorDocument],
    state: WatermarkState,
    index_dir: Path,
    state_dir: Path,
) -> None:
    """Refuse to continue when the existing index uses another embedding dimension."""
    index_dimension = (
        len(next(iter(existing_documents.values())).vector) if existing_documents else None
    )

    for location, found_dimension in (
        ("index", index_dimension),
        ("watermark state", state.embedding_dimension),
    ):
        if found_dimension is not None and found_dimension != requested_dimension:
            raise ValueError(
                f"embedding dimension mismatch: the existing {location} uses dimension "
                f"{found_dimension}, but this run requested --dimension "
                f"{requested_dimension}. Nothing was changed. To keep the existing index, "
                f"rerun with --dimension {found_dimension}. To rebuild at dimension "
                f"{requested_dimension}, remove {index_dir} and {state_dir}, then run the "
                f"full pipeline with --dimension {requested_dimension}."
            )


def index_chunks(
    args: argparse.Namespace,
    chunk_records: Sequence[Mapping[str, Any]],
    provider: DeterministicEmbeddingProvider,
) -> str:
    """Index the chunks while holding the writer lock. Return the output line."""
    recovery = recover_index_snapshot(args.index_dir)
    if recovery == "completed":
        print(
            "incremental_index notice: completed an interrupted index write.",
            file=sys.stderr,
        )
    elif recovery == "discarded":
        print(
            "incremental_index notice: removed files left by an interrupted index write.",
            file=sys.stderr,
        )

    watermark_store = FileWatermarkStore(state_dir=args.state_dir)
    state = watermark_store.load(
        default_collection_name=args.collection_name,
        default_index_version=args.index_version,
    )
    existing_documents, existing_manifest = load_existing_index(args.index_dir)

    require_matching_dimension(
        requested_dimension=args.dimension,
        existing_documents=existing_documents,
        state=state,
        index_dir=args.index_dir,
        state_dir=args.state_dir,
    )

    state, stale_document_ids = reconcile_state_with_index(
        state,
        {
            document_id: document.metadata.get("chunk_hash")
            for document_id, document in existing_documents.items()
        },
    )
    if stale_document_ids:
        print(
            f"incremental_index notice: {len(stale_document_ids)} state entries did not "
            "match the index and will be indexed again.",
            file=sys.stderr,
        )

    requests = build_index_requests(chunk_records, provider=provider)
    summary_reads = (
        load_source_reads(args.source_summary) if args.source_summary is not None else None
    )
    if summary_reads is not None:
        require_summary_describes_input(summary_reads, requests)
    request_by_id: dict[str, EmbeddingRequest] = {}
    for request in requests:
        request_by_id.setdefault(request.input_id, request)

    plan = plan_incremental_index(
        [request_to_plan_record(request) for request in requests],
        state,
        index_version=args.index_version,
    )

    deleted_document_ids: tuple[str, ...] = ()
    if args.delete_missing:
        deletion_plan = plan_index_deletions(
            plan,
            source_keys_by_document_id(existing_documents, state),
        )
        if deletion_plan.delete_fraction > args.max_delete_fraction:
            raise ValueError(
                f"refusing to delete {deletion_plan.delete_count} of "
                f"{len(deletion_plan.in_scope_document_ids)} indexed entries from the "
                "sources in this input: that is more than --max-delete-fraction "
                f"{args.max_delete_fraction}. Nothing was changed. If the input is "
                "complete, rerun with a higher --max-delete-fraction."
            )
        deleted_document_ids = deletion_plan.document_ids_to_delete

    stale_chunk_ids = plan_stale_chunk_deletions(
        {request.input_id: request.metadata.get("parent_document_id") for request in requests},
        {
            document_id: document.metadata.get("parent_document_id")
            for document_id, document in existing_documents.items()
        },
    )
    deleted_document_ids = tuple(dict.fromkeys((*deleted_document_ids, *stale_chunk_ids)))

    documents = dict(existing_documents)

    for record in plan.records_to_upsert():
        request = request_by_id[record.document_id]
        payload = provider.embed(request).to_dict()
        payload["text"] = request.text
        documents[record.document_id] = embedding_payload_to_vector_document(payload)

    for document_id in deleted_document_ids:
        documents.pop(document_id, None)

    if summary_reads is not None:
        require_batch_run_reads_replace_their_source(summary_reads, requests, documents)

    chunks_sha256 = compute_sha256(args.chunks)

    source_reads = merge_source_reads(
        previous=existing_manifest.get(SOURCE_READS_KEY),
        current=summary_reads,
        input_source_ids=collect_source_ids(request.metadata for request in requests),
        indexed_source_ids=collect_source_ids(document.metadata for document in documents.values()),
    )

    write_vector_index_snapshot(
        index_dir=args.index_dir,
        collection_name=args.collection_name,
        index_version=args.index_version,
        chunks_path=args.chunks,
        chunks_sha256=chunks_sha256,
        documents=documents,
        upserted_count=plan.upsert_count,
        skipped_count=plan.skipped_count,
        embedding_provider=provider.provider_name,
        embedding_model=provider.model_name,
        embedding_model_version=provider.model_version,
        deleted_count=len(deleted_document_ids),
        source_reads=source_reads,
    )

    apply_result = apply_incremental_plan(
        state,
        plan,
        index_version=args.index_version,
        deleted_document_ids=deleted_document_ids,
    )
    state_path = watermark_store.save(
        apply_result.state.with_embedding_dimension(args.dimension),
    )

    return (
        "incremental_index "
        f"requested={apply_result.requested_count} "
        f"upserted={apply_result.upserted_count} "
        f"skipped={apply_result.skipped_count} "
        f"late_or_reprocessed={apply_result.late_or_reprocessed_count} "
        f"vector_count={len(documents)} "
        f"collection={args.collection_name} "
        f"index_version={args.index_version} "
        f"index_dir={args.index_dir} "
        f"state={state_path} "
        f"deleted={len(deleted_document_ids)} "
        f"dimension={args.dimension}"
    )


def run() -> int:
    """Run incremental local indexing."""
    args = parse_args()

    try:
        if not 0.0 <= args.max_delete_fraction <= 1.0:
            raise ValueError("--max-delete-fraction must be between 0 and 1.")

        provider = DeterministicEmbeddingProvider(vector_dimension=args.dimension)
        chunk_records = list(read_jsonl(args.chunks))

        if not chunk_records:
            raise ValueError(
                "no chunks found in input file. The index and state were not changed."
            )

        with index_writer_lock(args.index_dir):
            output = index_chunks(args, chunk_records, provider)

        print(output)
        return 0

    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
