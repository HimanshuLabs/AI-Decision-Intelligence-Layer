"""Validate generated RAG document JSONL artifacts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from project5_ai.documents.validation import (
    DocumentValidationIssue,
    validate_generated_document,
)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Validate generated RAG document JSONL before chunking or indexing."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="Input JSONL file produced by scripts/generate_documents.py.",
    )
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Output JSONL file for validated documents.",
    )
    return parser.parse_args()


def _format_issue(line_number: int, document_id: str | None, issue: DocumentValidationIssue) -> str:
    document_label = document_id if document_id is not None else "<unknown>"
    return (
        f"line={line_number} document_id={document_label} "
        f"field={issue.field} code={issue.code} message={issue.message}"
    )


def _read_and_validate_documents(input_path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    valid_documents: list[dict[str, Any]] = []
    errors: list[str] = []

    with input_path.open("r", encoding="utf-8") as file:
        for line_number, raw_line in enumerate(file, start=1):
            line = raw_line.strip()
            if not line:
                errors.append(f"line={line_number} document_id=<unknown> empty JSONL line")
                continue

            try:
                document = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(
                    f"line={line_number} document_id=<unknown> invalid JSON: {exc.msg}"
                )
                continue

            result = validate_generated_document(document)
            if result.is_valid:
                valid_documents.append(document)
                continue

            for issue in result.errors:
                errors.append(_format_issue(line_number, result.document_id, issue))

    return valid_documents, errors


def _write_jsonl(output_path: Path, documents: list[dict[str, Any]]) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = output_path.with_suffix(f"{output_path.suffix}.tmp")
    with temporary_path.open("w", encoding="utf-8") as file:
        for document in documents:
            file.write(json.dumps(document, ensure_ascii=False, sort_keys=True))
            file.write("\n")

    temporary_path.replace(output_path)


def main() -> int:
    """Run document JSONL validation."""
    args = parse_args()
    input_path: Path = args.input
    output_path: Path = args.output

    if not input_path.is_file():
        print(f"ERROR: input file does not exist: {input_path}", file=sys.stderr)
        return 1

    valid_documents, errors = _read_and_validate_documents(input_path)

    if errors:
        print("Document validation failed.", file=sys.stderr)
        for error in errors:
            print(f"ERROR: {error}", file=sys.stderr)
        print(
            f"Summary: valid_documents={len(valid_documents)} errors={len(errors)}",
            file=sys.stderr,
        )
        return 1

    _write_jsonl(output_path, valid_documents)

    print("Document validation passed.")
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Validated documents: {len(valid_documents)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
