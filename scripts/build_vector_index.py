"""Build a local NumPy vector index snapshot from embedding JSONL.

The output is a local, inspectable index artifact:

- vectors.npy: dense vector matrix
- documents.jsonl: document IDs, text, and lineage metadata
- manifest.json: collection/index metadata

Generated index files are local runtime artifacts and must not be committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from project5_ai.indexing.index_snapshot import (  # noqa: E402
    index_writer_lock,
    recover_index_snapshot,
    write_index_snapshot,
)
from project5_ai.vector_store import LocalNumpyVectorStore, VectorDocument  # noqa: E402


def current_utc_isoformat() -> str:
    """Return the current timezone-aware UTC timestamp as ISO-8601."""
    return datetime.now(UTC).isoformat()


def compute_sha256(path: Path) -> str:
    """Return SHA-256 digest for a file."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Build a local NumPy vector index from embedding JSONL.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to embedding JSONL file.",
    )
    parser.add_argument(
        "--index-dir",
        required=True,
        type=Path,
        help="Directory where local vector index files will be written.",
    )
    parser.add_argument(
        "--collection-name",
        default="project5_local",
        help="Logical vector collection name.",
    )
    return parser.parse_args()


def load_embedding_records(input_path: Path) -> list[dict[str, Any]]:
    """Load embedding JSONL records."""
    if not input_path.exists():
        raise FileNotFoundError(f"input file does not exist: {input_path}")

    records: list[dict[str, Any]] = []

    with input_path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON at line {line_number}: {exc.msg}"
                ) from exc

            if not isinstance(record, dict):
                raise ValueError(f"line {line_number} must contain a JSON object.")

            records.append(record)

    if not records:
        raise ValueError("no embeddings found in input file.")

    return records


def record_to_vector_document(record: dict[str, Any], line_number: int) -> VectorDocument:
    """Convert one embedding JSON record into a VectorDocument."""
    input_id = record.get("input_id")
    vector = record.get("vector")
    metadata = record.get("metadata")
    text = record.get("text")

    if not isinstance(input_id, str):
        raise ValueError(f"line {line_number}: input_id must be a string.")

    if not isinstance(vector, list):
        raise ValueError(f"line {line_number}: vector must be a list.")

    if not isinstance(metadata, dict):
        raise ValueError(f"line {line_number}: metadata must be an object.")

    if text is not None and not isinstance(text, str):
        raise ValueError(f"line {line_number}: text must be a string when provided.")

    declared_dimension = record.get("dimension")
    if declared_dimension is not None and declared_dimension != len(vector):
        raise ValueError(
            f"line {line_number}: declared dimension mismatch for {input_id}: "
            f"declared {declared_dimension}, vector has {len(vector)} values."
        )

    return VectorDocument(
        document_id=input_id,
        vector=vector,
        metadata=metadata,
        text=text,
    )


def build_vector_documents(records: list[dict[str, Any]]) -> list[VectorDocument]:
    """Build and validate VectorDocument records from embedding JSON records."""
    documents = [
        record_to_vector_document(record, line_number)
        for line_number, record in enumerate(records, start=1)
    ]

    expected_dimension = documents[0].dimension

    for document in documents:
        if document.dimension != expected_dimension:
            raise ValueError(
                "dimension mismatch: expected "
                f"{expected_dimension}, got {document.dimension} for {document.document_id}."
            )

    return documents


def infer_manifest_fields(records: list[dict[str, Any]]) -> dict[str, str]:
    """Infer embedding provider/model fields for the index manifest."""
    first = records[0]
    metadata = first.get("metadata")
    metadata_fields = metadata if isinstance(metadata, dict) else {}

    embedding_model = first.get("model_name") or metadata_fields.get("embedding_model")
    embedding_model_version = first.get("model_version") or metadata_fields.get(
        "embedding_model_version"
    )
    embedding_provider = first.get("provider_name") or metadata_fields.get(
        "embedding_provider"
    )

    return {
        "embedding_model": str(embedding_model or "unknown"),
        "embedding_model_version": str(embedding_model_version or "unknown"),
        "embedding_provider": str(embedding_provider or "unknown"),
    }


def write_index_files(
    *,
    index_dir: Path,
    collection_name: str,
    input_path: Path,
    input_sha256: str,
    records: list[dict[str, Any]],
    documents: list[VectorDocument],
) -> None:
    """Write vectors, document snapshot, and manifest files."""
    vectors = np.asarray([document.vector for document in documents], dtype=np.float64)
    document_lines = [
        json.dumps(
            {
                "document_id": document.document_id,
                "text": document.text,
                "metadata": dict(document.metadata),
            },
            sort_keys=True,
        )
        + "\n"
        for document in documents
    ]

    store = LocalNumpyVectorStore(collection_name=collection_name)
    store.upsert(documents)
    snapshot = store.snapshot_status()
    manifest_fields = infer_manifest_fields(records)

    with index_writer_lock(index_dir):
        recover_index_snapshot(index_dir)
        write_index_snapshot(
            index_dir,
            vectors=vectors,
            document_lines=document_lines,
            manifest={
                "backend_name": store.backend_name,
                "collection_name": collection_name,
                "created_at": current_utc_isoformat(),
                "dimension": snapshot.dimension,
                "embedding_model": manifest_fields["embedding_model"],
                "embedding_model_version": manifest_fields["embedding_model_version"],
                "embedding_provider": manifest_fields["embedding_provider"],
                "input_sha256": input_sha256,
                "source_input": input_path.name,
                "vector_count": snapshot.vector_count,
                "vector_dtype": str(vectors.dtype),
            },
        )


def run() -> int:
    """Run the vector index build command."""
    args = parse_args()

    try:
        input_path = args.input
        index_dir = args.index_dir
        collection_name = args.collection_name

        records = load_embedding_records(input_path)
        documents = build_vector_documents(records)
        input_sha256 = compute_sha256(input_path)

        write_index_files(
            index_dir=index_dir,
            collection_name=collection_name,
            input_path=input_path,
            input_sha256=input_sha256,
            records=records,
            documents=documents,
        )

        dimension = documents[0].dimension
        print(
            "indexed_embeddings="
            f"{len(documents)} collection={collection_name} "
            f"dimension={dimension} output={index_dir}"
        )
        return 0

    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
