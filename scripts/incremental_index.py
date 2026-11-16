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


def load_existing_vector_documents(index_dir: Path) -> dict[str, VectorDocument]:
    """Load existing local vector index snapshot if present."""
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
        return {}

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

    return loaded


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
            "source_input": str(chunks_path),
            "updated_at": current_utc_isoformat(),
            "upserted_count": upserted_count,
            "skipped_count": skipped_count,
            "deleted_count": deleted_count,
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
    existing_documents = load_existing_vector_documents(args.index_dir)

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

    chunks_sha256 = compute_sha256(args.chunks)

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
