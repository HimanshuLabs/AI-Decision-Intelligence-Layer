#!/usr/bin/env python
"""Run labelled questions through the answer path and count the outcomes.

Each question goes through answer_with_local_index, the function the
POST /answer route calls, with the mock provider. Nothing is sent to Ollama or
to any other service, and no index is written: the index directory is only
read.

The report holds counts and, per case, the outcome. It holds no question text
and no answer text.

A file of holdout cases is refused unless --holdout is given. Holdout cases
check a choice that was already made. They are never used to make one. A
holdout run reports totals per label only: no case ID and no per-case outcome,
unless --holdout-per-case-outcomes is also given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from project5_ai.api.answer_service import AnswerServiceError, answer_with_local_index
from project5_ai.api.dependencies import ApiRequestContext
from project5_ai.api.schemas import AnswerRequest, RetrieveRequest
from project5_ai.api.search_service import (
    DocumentSearchServiceError,
    search_documents_with_local_index,
)
from project5_ai.evaluation.labelled import (
    SPLIT_HOLDOUT,
    CaseOutcome,
    LabelledCase,
    judge_case,
    load_labelled_cases,
    summarise_outcomes,
    totals_only,
)

DEFAULT_INDEX_DIR = Path("data/generated/vector_index")
HOLDOUT_NOTICE = (
    "holdout run: these results check a choice that was already made. "
    "Do not use them to choose a rule or a number."
)


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=Path,
        action="append",
        required=True,
        help="A JSONL file of labelled cases. May be given more than once.",
    )
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--mode", choices=("vector", "keyword", "hybrid"), default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Ask for results without the reranker. The API default is with it.",
    )
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Allow holdout cases. Without it a holdout file is refused.",
    )
    parser.add_argument(
        "--holdout-per-case-outcomes",
        action="store_true",
        help=(
            "Also report the outcome of each holdout case. Without it a holdout "
            "run reports totals per label only. Never use it by default."
        ),
    )
    parser.add_argument("--pretty", action="store_true")
    return parser


def load_datasets(paths: list[Path], *, allow_holdout: bool) -> list[LabelledCase]:
    """Load the files, refuse holdout unless allowed, and refuse a mix of splits."""
    cases: list[LabelledCase] = []
    for path in paths:
        cases.extend(load_labelled_cases(path))

    splits = {case.split for case in cases}
    if len(splits) != 1:
        raise ValueError("tuning and holdout cases cannot be run together.")
    if SPLIT_HOLDOUT in splits and not allow_holdout:
        raise ValueError("these are holdout cases; they run only with --holdout.")
    if len({case.case_id for case in cases}) != len(cases):
        raise ValueError("a case_id occurs in more than one file.")
    return cases


def run_case(
    case: LabelledCase,
    *,
    index_dir: Path,
    mode: str,
    top_k: int,
    rerank: bool,
) -> CaseOutcome:
    """Run one case through the search and through the answer path, and judge it."""
    context = ApiRequestContext(
        request_id=f"labelled_{case.case_id}",
        trace_id=f"labelled_{case.case_id}",
    )
    fields: dict[str, Any] = {"query": case.query, "mode": mode, "top_k": top_k, "rerank": rerank}

    try:
        search = search_documents_with_local_index(
            request=RetrieveRequest(**fields),
            context=context,
            index_path=index_dir,
        )
        retrieved = [item.model_dump(mode="json") for item in search.results]
        response = answer_with_local_index(
            request=AnswerRequest(**fields, llm_provider="mock"),
            context=context,
            index_path=index_dir,
        )
    except DocumentSearchServiceError as exc:
        return judge_case(case, None, failure_reason=exc.reason.value)
    except AnswerServiceError as exc:
        return judge_case(case, None, failure_reason=exc.reason)

    return judge_case(case, response.model_dump(mode="json"), retrieved_records=retrieved)


def run_evaluation(args: argparse.Namespace) -> dict[str, Any]:
    """Run every case and return the report."""
    cases = load_datasets(list(args.dataset), allow_holdout=args.holdout)
    split = cases[0].split
    if split == SPLIT_HOLDOUT:
        print(HOLDOUT_NOTICE, file=sys.stderr)

    outcomes = [
        run_case(
            case,
            index_dir=args.index_dir,
            mode=args.mode,
            top_k=args.top_k,
            rerank=not args.no_rerank,
        )
        for case in cases
    ]
    report: dict[str, Any] = {
        "split": split,
        "provider": "mock",
        "mode": args.mode,
        "top_k": args.top_k,
        "rerank": not args.no_rerank,
        "datasets": [path.name for path in args.dataset],
    }
    summary = summarise_outcomes(outcomes)

    # A holdout run reports totals per label and nothing about a single case,
    # unless the per-case outcomes were asked for by name.
    if split == SPLIT_HOLDOUT and not getattr(args, "holdout_per_case_outcomes", False):
        report["totals_only"] = True
        report["summary"] = totals_only(summary)
        return report

    report["totals_only"] = False
    report["summary"] = summary
    report["outcomes"] = [outcome.to_dict() for outcome in outcomes]
    return report


def main() -> int:
    """Run the evaluation from the command line."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        report = run_evaluation(args)
    except Exception as exc:
        parser.exit(status=2, message=f"error: {exc}\n")

    print(json.dumps(report, indent=2 if args.pretty else None, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
