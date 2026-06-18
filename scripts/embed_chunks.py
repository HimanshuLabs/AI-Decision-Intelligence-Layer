"""Embed RAG chunks into local JSONL embedding artifacts.

This script is intentionally local-first. The deterministic provider requires no
API key, paid SDK, network access, or external model download. It exists to make
CI, demos, retrieval plumbing, and no-paid-key validation repeatable.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from project5_ai.embeddings.deterministic import (
    DEFAULT_DETERMINISTIC_DIMENSION,
    DETERMINISTIC_PROVIDER_NAME,
    DeterministicEmbeddingProvider,
)
from project5_ai.embeddings.models import EmbeddingRequest


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Embed RAG chunks into a local JSONL artifact.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input chunk JSONL path.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output embedding JSONL path.",
    )
    parser.add_argument(
        "--provider",
        default=DETERMINISTIC_PROVIDER_NAME,
        choices=[DETERMINISTIC_PROVIDER_NAME],
        help="Embedding provider to use.",
    )
    parser.add_argument(
        "--dimension",
        default=DEFAULT_DETERMINISTIC_DIMENSION,
        type=int,
        help="Embedding vector dimension for deterministic provider.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Yield JSON objects from a JSONL file."""
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON in {path} at line {line_number}: {error.msg}"
                ) from error

            if not isinstance(payload, dict):
                raise ValueError(
                    f"Invalid JSONL record in {path} at line {line_number}: "
                    "expected object."
                )

            yield payload


def require_string(record: Mapping[str, Any], field_name: str) -> str:
    """Return a required non-empty string field from a record."""
    value = record.get(field_name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"chunk record missing required string field: {field_name}.")
    return value


def optional_mapping(record: Mapping[str, Any], field_name: str) -> dict[str, Any]:
    """Return an optional mapping field as a dictionary."""
    value = record.get(field_name)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"chunk record field must be an object: {field_name}.")
    return dict(value)


def build_embedding_request(
    chunk_record: Mapping[str, Any],
    *,
    provider: DeterministicEmbeddingProvider,
) -> EmbeddingRequest:
    """Build an embedding request from a chunk JSONL record."""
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


def write_jsonl(path: Path, records: Iterator[dict[str, Any]]) -> int:
    """Write JSON objects to a JSONL file and return record count."""
    path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            file.write("\n")
            count += 1

    return count


def main() -> int:
    """Run local chunk embedding."""
    args = parse_args()

    provider = DeterministicEmbeddingProvider(vector_dimension=args.dimension)

    def embedded_records() -> Iterator[dict[str, Any]]:
        for chunk_record in read_jsonl(args.input):
            request = build_embedding_request(chunk_record, provider=provider)
            result = provider.embed(request)
            payload = result.to_dict()
            payload["text"] = request.text
            yield payload

    count = write_jsonl(args.output, embedded_records())

    print(
        "embedded_chunks="
        f"{count} provider={provider.provider_name} "
        f"model={provider.model_name} "
        f"version={provider.model_version} "
        f"dimension={provider.dimension} "
        f"output={args.output}"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
