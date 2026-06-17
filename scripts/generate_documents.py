"""Generate RAG documents JSONL from extracted source records."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from project5_ai.documents.generator import generate_rag_document


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    """Read JSON objects from a JSONL file."""
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stripped = line.strip()
            if not stripped:
                continue

            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} in {path}: {exc.msg}",
                ) from exc

            if not isinstance(payload, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_number} in {path}.",
                )

            yield payload


def write_jsonl(path: Path, records: Sequence[dict[str, Any]]) -> None:
    """Write JSON objects to a JSONL file."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                    sort_keys=True,
                ),
            )
            file.write("\n")


def generate_documents_file(input_path: Path, output_path: Path) -> int:
    """Generate RAG document JSONL output from source extract JSONL input."""
    source_records = list(read_jsonl(input_path))
    documents = [
        generate_rag_document(source_record).to_dict()
        for source_record in source_records
    ]

    write_jsonl(output_path, documents)
    return len(documents)


def build_parser() -> argparse.ArgumentParser:
    """Build the document generation CLI parser."""
    parser = argparse.ArgumentParser(
        description="Generate RAG documents JSONL from extracted source records.",
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Path to source extract JSONL input.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Path to generated RAG document JSONL output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the document generation CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    document_count = generate_documents_file(
        input_path=args.input,
        output_path=args.output,
    )

    print(f"Generated {document_count} RAG documents.")
    print(f"Input: {args.input}")
    print(f"Output: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
