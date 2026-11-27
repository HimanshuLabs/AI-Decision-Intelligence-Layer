"""Run deterministic repository-level final validation checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from project5_ai.validation.final_validation import run_final_validation


def parse_args() -> argparse.Namespace:
    """Parse final-validation command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run deterministic AI-Decision-Intelligence-Layer final validation checks.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path("."),
        help="Repository root to validate. Defaults to the current directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON report path. Generated output should remain ignored.",
    )
    parser.add_argument(
        "--skip-pytest",
        action="store_true",
        help="Skip the full pytest command.",
    )
    parser.add_argument(
        "--skip-ruff",
        action="store_true",
        help="Skip the Ruff command.",
    )
    return parser.parse_args()


def main() -> int:
    """Run validation, emit JSON, and return a meaningful process status."""
    args = parse_args()
    report = run_final_validation(
        args.repo_root,
        include_pytest=not args.skip_pytest,
        include_ruff=not args.skip_ruff,
    )
    payload = json.dumps(report.to_dict(), indent=2, sort_keys=True)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(f"{payload}\n", encoding="utf-8")

    print(payload)
    return 0 if report.overall_status == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
