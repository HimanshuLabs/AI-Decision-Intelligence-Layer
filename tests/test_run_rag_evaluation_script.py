"""Tests for the local RAG evaluation operator script."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

SCRIPT_PATH = Path("scripts/run_rag_evaluation.py")


def load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_rag_evaluation_script", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load run_rag_evaluation.py module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_dataset(path: Path) -> None:
    rows = [
        {
            "eval_case_id": "positive_case",
            "query": "Which Real-time-personalization-pipeline event mentions sku_001?",
            "expected_answer_status": "answered",
            "expected_citation_expectation": "required",
            "expected_evidence": [
                {
                    "source_project": "project1",
                    "source_entity": "events_sample",
                    "source_record_id": "evt_sample_001",
                },
            ],
            "filters": {
                "source_project": "project1",
                "source_entity": "events_sample",
            },
            "top_k": 5,
            "min_score": 0.0,
            "tags": ["retrieval"],
        },
        {
            "eval_case_id": "negative_case",
            "query": "Show unavailable ML-Pipeline-Anomaly-Detection anomaly evidence.",
            "expected_answer_status": "insufficient_evidence",
            "expected_citation_expectation": "not_expected",
            "expected_evidence": [],
            "filters": {"source_project": "project4"},
            "top_k": 5,
            "min_score": 0.0,
            "tags": ["negative"],
        },
    ]
    path.write_text(
        "\n".join(json.dumps(row, sort_keys=True) for row in rows) + "\n",
        encoding="utf-8",
    )


def build_args(
    *,
    repo_root: Path,
    dataset_path: Path,
    dry_run: bool = False,
) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=repo_root,
        dataset_path=dataset_path,
        index_dir=Path("data/generated/vector_index"),
        mode="hybrid",
        dry_run=dry_run,
        pretty=False,
    )


def test_dry_run_reports_planned_eval_cases(tmp_path: Path) -> None:
    module = load_script_module()
    dataset_path = tmp_path / "cases.jsonl"
    write_dataset(dataset_path)

    report = module.run_evaluation(
        build_args(repo_root=tmp_path, dataset_path=dataset_path, dry_run=True),
    )

    assert report["status"] == "planned"
    assert report["dry_run"] is True
    assert report["case_count"] == 2
    assert report["cases"][0]["eval_case_id"] == "positive_case"
    assert "scripts/search_vector_index.py" in report["cases"][0]["command"]
    assert "--filter" in report["cases"][0]["command"]


def test_run_case_scores_successful_retrieval(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    module = load_script_module()
    dataset_path = tmp_path / "cases.jsonl"
    write_dataset(dataset_path)
    cases = module.load_rag_eval_cases(dataset_path)

    class Result:
        returncode = 0
        stdout = json.dumps(
            {
                "rank": 1,
                "metadata": {
                    "source_project": "project1",
                    "source_entity": "events_sample",
                    "source_record_id": "evt_sample_001",
                },
            },
        )
        stderr = ""

    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: Result())

    report = module.run_case(
        repo_root=tmp_path,
        index_dir=tmp_path / "data/generated/vector_index",
        eval_case=cases[0],
        mode="hybrid",
    )

    assert report["status"] == "ok"
    assert report["retrieved_count"] == 1
    assert report["metrics"]["precision_at_k"] == 0.2
    assert report["metrics"]["recall_at_k"] == 1.0
    assert report["metrics"]["reciprocal_rank"] == 1.0


def test_run_case_fails_when_expected_evidence_is_not_retrieved(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    module = load_script_module()
    dataset_path = tmp_path / "cases.jsonl"
    write_dataset(dataset_path)
    cases = module.load_rag_eval_cases(dataset_path)

    class Result:
        returncode = 0
        stdout = json.dumps(
            {
                "rank": 1,
                "metadata": {
                    "source_project": "project1",
                    "source_entity": "events_sample",
                    "source_record_id": "wrong_record",
                },
            },
        )
        stderr = ""

    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: Result())

    report = module.run_case(
        repo_root=tmp_path,
        index_dir=tmp_path / "data/generated/vector_index",
        eval_case=cases[0],
        mode="hybrid",
    )

    assert report["status"] == "failed"
    assert report["metrics"]["recall_at_k"] == 0.0


def test_run_evaluation_returns_failed_when_any_case_fails(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    module = load_script_module()
    dataset_path = tmp_path / "cases.jsonl"
    write_dataset(dataset_path)

    class Result:
        returncode = 0
        stdout = ""
        stderr = ""

    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: Result())

    report = module.run_evaluation(
        build_args(repo_root=tmp_path, dataset_path=dataset_path),
    )

    assert report["status"] == "failed"
    assert report["failed_case_count"] == 1
    assert report["case_count"] == 2
    assert report["summary"]["case_count"] == 2
    assert report["summary"]["answer_metrics_evaluated"] is False


def test_main_returns_nonzero_for_failed_evaluation(
    monkeypatch: Any,
    capsys: Any,
) -> None:
    module = load_script_module()

    monkeypatch.setattr(
        module,
        "build_parser",
        lambda: type(
            "Parser",
            (),
            {
                "parse_args": lambda self: object(),
                "exit": lambda self, status, message: (_ for _ in ()).throw(
                    SystemExit(status),
                ),
            },
        )(),
    )
    monkeypatch.setattr(
        module,
        "run_evaluation",
        lambda _args: {"status": "failed"},
    )

    exit_code = module.main()

    assert exit_code == 1
    assert '"status": "failed"' in capsys.readouterr().out


def run_negative_case(monkeypatch: Any, tmp_path: Path, stdout: str) -> dict[str, Any]:
    module = load_script_module()
    dataset_path = tmp_path / "cases.jsonl"
    write_dataset(dataset_path)
    cases = module.load_rag_eval_cases(dataset_path)

    class Result:
        returncode = 0
        stderr = ""

    Result.stdout = stdout
    monkeypatch.setattr(module.subprocess, "run", lambda *_args, **_kwargs: Result())

    return module.run_case(
        repo_root=tmp_path,
        index_dir=tmp_path / "data/generated/vector_index",
        eval_case=cases[1],
        mode="hybrid",
    )


def test_a_case_that_expects_no_evidence_fails_when_anything_is_retrieved(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    retrieved = json.dumps(
        {
            "rank": 1,
            "metadata": {
                "source_project": "project4",
                "source_entity": "model_metadata",
                "source_record_id": "some_record",
            },
        },
    )

    report = run_negative_case(monkeypatch, tmp_path, retrieved)

    assert report["expects_no_evidence"] is True
    assert report["retrieved_count"] == 1
    assert report["metrics"]["recall_at_k"] == 0.0
    assert report["status"] == "failed"


def test_a_case_that_expects_no_evidence_passes_when_nothing_is_retrieved(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    report = run_negative_case(monkeypatch, tmp_path, "search summary: 0 results\n")

    assert report["expects_no_evidence"] is True
    assert report["retrieved_count"] == 0
    assert report["metrics"]["recall_at_k"] == 1.0
    assert report["status"] == "ok"
