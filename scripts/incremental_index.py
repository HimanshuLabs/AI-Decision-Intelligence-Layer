"""Incrementally embed chunks and upsert a local NumPy vector index.

This script is the local-first indexing smoke path:

chunks.jsonl
    -> deterministic embedding payloads
    -> incremental change plan
    -> selected vector upserts
    -> local vector index snapshot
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
from project5_ai.indexing.indexer import (  # noqa: E402
    apply_incremental_plan,
    plan_incremental_index,
)
from project5_ai.indexing.watermarks import FileWatermarkStore  # noqa: E402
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


def embed_chunk_records(
    chunk_records: Sequence[Mapping[str, Any]],
    *,
    provider: DeterministicEmbeddingProvider,
) -> list[dict[str, Any]]:
    """Embed chunk records into local embedding payloads."""
    embedded: list[dict[str, Any]] = []

    for chunk_record in chunk_records:
        request = build_embedding_request(chunk_record, provider=provider)
        result = provider.embed(request)
        payload = result.to_dict()
        payload["text"] = request.text
        embedded.append(payload)

    return embedded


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
    manifest_path = index_dir / "manifest.json"
    vectors_path = index_dir / "vectors.npy"
    documents_path = index_dir / "documents.jsonl"

    if not manifest_path.exists() and not vectors_path.exists() and not documents_path.exists():
        return {}

    if not manifest_path.exists():
        raise FileNotFoundError(f"missing vector index manifest: {manifest_path}")
    if not vectors_path.exists():
        raise FileNotFoundError(f"missing vector matrix: {vectors_path}")
    if not documents_path.exists():
        raise FileNotFoundError(f"missing vector documents: {documents_path}")

    vectors = np.load(vectors_path)
    documents = load_documents(documents_path)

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
) -> None:
    """Write local vector index snapshot files."""
    if not documents:
        raise ValueError("cannot write empty vector index snapshot.")

    index_dir.mkdir(parents=True, exist_ok=True)

    ordered_documents = [documents[key] for key in sorted(documents)]
    vectors = np.asarray(
        [document.vector for document in ordered_documents],
        dtype=np.float64,
    )

    np.save(index_dir / "vectors.npy", vectors)

    with (index_dir / "documents.jsonl").open("w", encoding="utf-8") as file:
        for document in ordered_documents:
            payload = {
                "document_id": document.document_id,
                "text": document.text,
                "metadata": dict(document.metadata),
            }
            file.write(json.dumps(payload, sort_keys=True, separators=(",", ":")))
            file.write("\n")

    manifest = {
        "backend_name": "local_numpy",
        "collection_name": collection_name,
        "dimension": int(vectors.shape[1]),
        "files": {
            "documents": "documents.jsonl",
            "vectors": "vectors.npy",
        },
        "index_version": index_version,
        "input_sha256": chunks_sha256,
        "source_input": str(chunks_path),
        "updated_at": current_utc_isoformat(),
        "upserted_count": upserted_count,
        "skipped_count": skipped_count,
        "vector_count": len(ordered_documents),
        "vector_dtype": str(vectors.dtype),
    }

    (index_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run() -> int:
    """Run incremental local indexing."""
    args = parse_args()

    try:
        provider = DeterministicEmbeddingProvider(vector_dimension=args.dimension)
        chunk_records = list(read_jsonl(args.chunks))

        if not chunk_records:
            raise ValueError("no chunks found in input file.")

        embedding_records = embed_chunk_records(chunk_records, provider=provider)

        watermark_store = FileWatermarkStore(state_dir=args.state_dir)
        state = watermark_store.load(
            default_collection_name=args.collection_name,
            default_index_version=args.index_version,
        )

        plan = plan_incremental_index(
            embedding_records,
            state,
            index_version=args.index_version,
        )

        existing_documents = load_existing_vector_documents(args.index_dir)
        documents = dict(existing_documents)

        for record in plan.records_to_upsert():
            matching_payload = next(
                payload
                for payload in embedding_records
                if payload["input_id"] == record.document_id
            )
            documents[record.document_id] = embedding_payload_to_vector_document(
                matching_payload,
            )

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
        )

        apply_result = apply_incremental_plan(
            state,
            plan,
            index_version=args.index_version,
        )
        state_path = watermark_store.save(apply_result.state)

        print(
            "incremental_index "
            f"requested={apply_result.requested_count} "
            f"upserted={apply_result.upserted_count} "
            f"skipped={apply_result.skipped_count} "
            f"late_or_reprocessed={apply_result.late_or_reprocessed_count} "
            f"vector_count={len(documents)} "
            f"collection={args.collection_name} "
            f"index_version={args.index_version} "
            f"index_dir={args.index_dir} "
            f"state={state_path}"
        )

        return 0

    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
