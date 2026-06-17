"""Chunk validated RAG documents into retrieval-ready JSONL chunks."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from project5_ai.chunking import DocumentChunker, WordChunkingConfig


def iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    """Yield JSON objects from a JSONL file."""
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            payload = json.loads(stripped)
            if not isinstance(payload, dict):
                raise ValueError(f"Line {line_number} must contain a JSON object.")

            yield payload


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    """Write JSON objects to a JSONL file and return row count."""
    path.parent.mkdir(parents=True, exist_ok=True)

    row_count = 0
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, sort_keys=True) + "\n")
            row_count += 1

    return row_count


def chunk_documents(
    *,
    input_path: Path,
    output_path: Path,
    config: WordChunkingConfig,
) -> tuple[int, int]:
    """Chunk validated documents and return document/chunk counts."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    if not input_path.is_file():
        raise ValueError(f"Input path is not a file: {input_path}")

    chunker = DocumentChunker(config=config)
    document_count = 0

    def rows() -> Iterable[dict[str, Any]]:
        nonlocal document_count

        for document in iter_jsonl(input_path):
            document_count += 1
            for chunk in chunker.chunk_document(document):
                yield chunk.to_dict()

    chunk_count = write_jsonl(output_path, rows())

    return document_count, chunk_count


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Chunk validated RAG document JSONL into retrieval-ready chunks.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to validated document JSONL input.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to chunk JSONL output.",
    )
    parser.add_argument(
        "--chunk-size-words",
        default=120,
        type=int,
        help="Maximum words per chunk.",
    )
    parser.add_argument(
        "--chunk-overlap-words",
        default=20,
        type=int,
        help="Words repeated between adjacent chunks.",
    )
    parser.add_argument(
        "--security-classification",
        default="internal",
        help="Security classification metadata attached to each chunk.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the chunking CLI."""
    args = parse_args()

    config = WordChunkingConfig(
        chunk_size_words=args.chunk_size_words,
        chunk_overlap_words=args.chunk_overlap_words,
        security_classification=args.security_classification,
    )

    document_count, chunk_count = chunk_documents(
        input_path=args.input,
        output_path=args.output,
        config=config,
    )

    print(
        "Chunking complete: "
        f"documents={document_count}, chunks={chunk_count}, output={args.output}",
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
