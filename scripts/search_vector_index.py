"""Search a local NumPy vector index snapshot.

This script is a local-first retrieval smoke path:

query text
    -> deterministic query embedding
    -> saved local NumPy vector index
    -> ranked JSON search results with lineage metadata

It does not call an LLM. Retrieval remains the source of truth.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from project5_ai.embeddings import deterministic_text_embedding  # noqa: E402
from project5_ai.vector_store import (  # noqa: E402
    LocalNumpyVectorStore,
    VectorDocument,
    VectorSearchRequest,
    VectorStoreFilter,
)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Search a local NumPy vector index snapshot.",
    )
    parser.add_argument(
        "--index-dir",
        required=True,
        type=Path,
        help="Directory containing vectors.npy, documents.jsonl, and manifest.json.",
    )
    parser.add_argument(
        "--query",
        required=True,
        help="Natural-language query to embed and search.",
    )
    parser.add_argument(
        "--top-k",
        default=5,
        type=int,
        help="Maximum number of search results to return.",
    )
    parser.add_argument(
        "--filter",
        action="append",
        default=[],
        help="Metadata equality filter in field=value syntax. Can be repeated.",
    )
    return parser.parse_args()


def require_index_file(index_dir: Path, relative_path: str) -> Path:
    """Return a required index file path or raise a clear error."""
    path = index_dir / relative_path
    if not path.exists():
        raise FileNotFoundError(f"missing vector index file: {path}")
    return path


def load_json_file(path: Path) -> dict[str, Any]:
    """Load a JSON object from a file."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"JSON file must contain an object: {path}")
    return payload


def load_documents(path: Path) -> list[dict[str, Any]]:
    """Load vector document snapshot records from JSONL."""
    documents: list[dict[str, Any]] = []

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


def parse_filter_mapping(filters: list[str]) -> dict[str, str]:
    """Parse simple field=value metadata filters."""
    parsed: dict[str, str] = {}

    for raw_filter in filters:
        if "=" not in raw_filter:
            raise ValueError("filter must use field=value syntax.")

        field_name, value = raw_filter.split("=", maxsplit=1)
        field_name = field_name.strip()
        value = value.strip()

        if not field_name or not value:
            raise ValueError("filter must use field=value syntax.")

        parsed[field_name] = value

    return parsed


def build_store_from_snapshot(
    *,
    index_dir: Path,
    manifest: dict[str, Any],
) -> LocalNumpyVectorStore:
    """Load saved vector index files into LocalNumpyVectorStore."""
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest missing files object.")

    vectors_file = files.get("vectors")
    documents_file = files.get("documents")

    if not isinstance(vectors_file, str) or not vectors_file.strip():
        raise ValueError("manifest missing files.vectors.")

    if not isinstance(documents_file, str) or not documents_file.strip():
        raise ValueError("manifest missing files.documents.")

    vectors_path = require_index_file(index_dir, vectors_file)
    documents_path = require_index_file(index_dir, documents_file)

    vectors = np.load(vectors_path)
    documents = load_documents(documents_path)

    if vectors.ndim != 2:
        raise ValueError("vectors.npy must be a two-dimensional matrix.")

    if len(documents) != vectors.shape[0]:
        raise ValueError(
            "document count must match vector row count: "
            f"documents={len(documents)}, vectors={vectors.shape[0]}."
        )

    expected_dimension = manifest.get("dimension")
    if expected_dimension is not None and int(expected_dimension) != int(vectors.shape[1]):
        raise ValueError(
            "manifest dimension does not match vector matrix: "
            f"manifest={expected_dimension}, vectors={vectors.shape[1]}."
        )

    collection_name = manifest.get("collection_name")
    if not isinstance(collection_name, str) or not collection_name.strip():
        raise ValueError("manifest missing collection_name.")

    store = LocalNumpyVectorStore(collection_name=collection_name)

    vector_documents: list[VectorDocument] = []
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

        vector_documents.append(
            VectorDocument(
                document_id=document_id,
                vector=vectors[index].tolist(),
                metadata=metadata,
                text=text,
            )
        )

    store.upsert(vector_documents)
    return store


def score_for_output(score: float) -> float:
    """Round and clamp search scores for stable CLI output."""
    rounded = round(float(score), 12)
    if abs(rounded - 1.0) <= 1e-12:
        return 1.0
    if abs(rounded + 1.0) <= 1e-12:
        return -1.0
    return rounded


def run() -> int:
    """Run local vector index search."""
    args = parse_args()

    try:
        index_dir = args.index_dir
        manifest_path = require_index_file(index_dir, "manifest.json")
        manifest = load_json_file(manifest_path)
        store = build_store_from_snapshot(index_dir=index_dir, manifest=manifest)

        dimension = manifest.get("dimension")
        if not isinstance(dimension, int) or dimension <= 0:
            raise ValueError("manifest dimension must be a positive integer.")

        model_version = str(manifest.get("embedding_model_version") or "local-v001")
        query_vector = deterministic_text_embedding(
            args.query,
            dimension=dimension,
            model_version=model_version,
        )

        filter_mapping = parse_filter_mapping(args.filter)
        request = VectorSearchRequest(
            query_vector=query_vector,
            top_k=args.top_k,
            filters=VectorStoreFilter.from_mapping(filter_mapping),
        )
        results = store.search(request)

        print(
            f'query="{args.query}" '
            f"collection={store.collection_name} "
            f"backend={store.backend_name} "
            f"top_k={args.top_k} "
            f"results={len(results)}"
        )

        for result in results:
            payload = {
                "document_id": result.document_id,
                "score": score_for_output(result.score),
                "text": result.text,
                "metadata": dict(result.metadata),
            }
            print(json.dumps(payload, sort_keys=True))

        return 0

    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(run())
