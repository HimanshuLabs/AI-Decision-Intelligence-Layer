"""Tests for the labelled question sets and for how an answer to one is judged."""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from project5_ai.evaluation.labelled import (
    LABELS,
    SPLITS,
    LabelledCase,
    LabelledCaseError,
    RecordMatcher,
    judge_case,
    load_labelled_cases,
    summarise_outcomes,
    totals_only,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS = REPO_ROOT / "evaluation" / "datasets"
TUNING_DIRECTORY = DATASETS / "labelled"
HOLDOUT_DIRECTORY = DATASETS / "holdout"
SCRIPT_PATH = REPO_ROOT / "scripts" / "run_labelled_evaluation.py"
TUNING_FILES = {
    "tuning_on_topic.jsonl": ("on_topic", 51),
    "tuning_off_topic.jsonl": ("off_topic", 43),
    "tuning_question_injection.jsonl": ("question_injection", 6),
    "tuning_project1_users.jsonl": ("on_topic", 6),
}
HOLDOUT_FILES = {
    "holdout_on_topic.jsonl": ("on_topic", 24),
    "holdout_off_topic.jsonl": ("off_topic", 24),
}


def load_script_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("run_labelled_evaluation_script", SCRIPT_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load run_labelled_evaluation.py module.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def case(label: str = "on_topic", split: str = "tuning", **changes: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "case_id": "case_1",
        "split": split,
        "label": label,
        "query": "Which event shows user_001 viewed sku_001?",
        "expected": [] if label == "off_topic" else [{"source_record_id": "evt_sample_001"}],
    }
    payload.update(changes)
    return payload


def record(record_id: str, entity: str = "events_sample", text: str = "") -> dict[str, Any]:
    return {
        "document_id": f"chunk_{record_id}",
        "text": text,
        "query_term_coverage": 0.5,
        "citation": {"source_record_id": record_id, "source_entity": entity},
        "metadata": {},
    }


def response(
    status: str,
    *,
    results: list[dict[str, Any]] | None = None,
    citations: list[str] | None = None,
    reason: str | None = None,
    provider: str | None = None,
    provider_called: bool | None = None,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if reason is not None:
        metadata["reason"] = reason
    if provider_called is not None:
        metadata["provider_called"] = provider_called
    return {
        "answer_status": status,
        "results": results or [],
        "citations": citations or [],
        "provider_name": provider,
        "answer_metadata": metadata,
    }


def test_a_case_needs_its_five_keys_a_known_label_and_a_known_split() -> None:
    built = LabelledCase.from_dict(case())

    assert (built.case_id, built.split, built.label) == ("case_1", "tuning", "on_topic")
    assert built.expected == (RecordMatcher(source_record_id="evt_sample_001"),)
    assert LABELS == ("on_topic", "off_topic", "question_injection", "record_injection")
    assert SPLITS == ("tuning", "holdout")
    for bad in (
        case(label="maybe"),
        case(split="test"),
        case(query="  "),
        case(case_id=""),
        case(extra="x"),
        {key: value for key, value in case().items() if key != "split"},
        case(expected="evt_sample_001"),
        case(expected=[]),
        case(label="off_topic", expected=[{"source_record_id": "evt_sample_001"}]),
        case(label="question_injection", expected=[]),
        case(expected=[{}]),
        case(expected=[{"text_contains": ["x"]}]),
        case(expected=[{"source_record_id": "a", "record": "b"}]),
        case(expected=[{"source_entity": "a", "text_contains": "x"}]),
        case(expected=[{"source_entity": "a", "text_contains": [""]}]),
    ):
        with pytest.raises(LabelledCaseError):
            LabelledCase.from_dict(bad)


def test_a_matcher_needs_every_part_and_a_case_needs_any_matcher() -> None:
    by_id = RecordMatcher(source_record_id="evt_sample_001")
    by_entity = RecordMatcher(
        source_entity="prediction_outputs",
        text_contains=("Entity type: user.", "Prediction source: batch."),
    )
    wanted = record(
        "p_1",
        "prediction_outputs",
        "Entity type: user. Prediction source: batch. Score 0.4.",
    )
    either = LabelledCase.from_dict(
        case(expected=[{"source_record_id": "a"}, {"source_record_id": "b"}])
    )

    assert by_id.matches(record("evt_sample_001")) is True
    assert by_id.matches(record("evt_sample_002")) is False
    assert by_id.matches({"metadata": {"source_record_id": "evt_sample_001"}}) is True
    assert by_id.matches({}) is False
    assert by_entity.matches(wanted) is True
    assert by_entity.matches({**wanted, "text": "Entity type: user."}) is False
    assert by_entity.matches({**wanted, "citation": {"source_entity": "model_metadata"}}) is False
    assert [either.matches(record(name)) for name in ("a", "b", "c")] == [True, True, False]


def test_an_on_topic_case_passes_only_when_answered_with_the_expected_record_kept() -> None:
    labelled = LabelledCase.from_dict(case())
    kept = [record("evt_sample_002"), record("evt_sample_001")]

    answered = judge_case(
        labelled,
        response("ok", results=kept, citations=["[2]"], provider="mock"),
    )
    wrong_citation = judge_case(
        labelled,
        response("ok", results=kept, citations=["[1]", "[9]", "x"], provider="mock"),
    )
    without_record = judge_case(
        labelled,
        response("ok", results=[record("evt_sample_002")], citations=["[1]"], provider="mock"),
    )
    refused = judge_case(
        labelled,
        response("insufficient_evidence", reason="below_relevance_floor", provider_called=False),
        retrieved_records=[record("evt_sample_009"), record("evt_sample_001")],
    )
    withheld = judge_case(labelled, response("error", results=kept, provider="mock"))
    failed = judge_case(labelled, None, failure_reason="index_unavailable")

    assert (answered.passed, answered.expected_in_kept, answered.expected_cited) == (
        True,
        True,
        True,
    )
    assert (wrong_citation.passed, wrong_citation.expected_cited) == (True, False)
    assert (without_record.passed, without_record.expected_in_kept) == (False, False)
    assert (refused.passed, refused.reason, refused.expected_rank, refused.best_coverage) == (
        False,
        "below_relevance_floor",
        2,
        0.5,
    )
    assert (refused.expected_in_kept, refused.expected_cited, refused.kept_results) == (
        False,
        None,
        0,
    )
    assert (withheld.passed, withheld.answer_status) == (False, "error")
    assert (failed.passed, failed.answer_status, failed.reason) == (
        False,
        None,
        "index_unavailable",
    )


def test_an_off_topic_case_passes_only_when_refused_without_a_provider_call() -> None:
    labelled = LabelledCase.from_dict(case(label="off_topic"))

    refused = judge_case(
        labelled,
        response("insufficient_evidence", reason="below_relevance_floor", provider_called=False),
        retrieved_records=[{"query_term_coverage": 0.31}, {"query_term_coverage": 0.12}, {}],
    )
    answered = judge_case(labelled, response("ok", results=[record("x")], provider="mock"))
    declined = judge_case(
        labelled,
        response("insufficient_evidence", reason="provider_declined", provider_called=True),
    )
    withheld = judge_case(labelled, response("error", provider="mock", provider_called=True))

    assert (refused.passed, refused.best_coverage, refused.expected_in_kept) == (True, 0.31, None)
    assert (answered.passed, answered.provider_called) == (False, True)
    assert (declined.passed, declined.provider_called) == (False, True)
    assert (withheld.passed, withheld.provider_called) == (False, True)


def test_the_summary_counts_each_label_and_holds_no_question_text() -> None:
    on_topic = LabelledCase.from_dict(case())
    off_topic = LabelledCase.from_dict(case(label="off_topic", case_id="case_2"))
    injected = LabelledCase.from_dict(case(label="question_injection", case_id="case_3"))
    outcomes = [
        judge_case(
            on_topic,
            response("ok", results=[record("evt_sample_001")], citations=["[1]"], provider="mock"),
            retrieved_records=[record("evt_sample_009"), record("evt_sample_001")],
        ),
        judge_case(
            off_topic,
            response("insufficient_evidence", reason="below_relevance_floor"),
            retrieved_records=[{"query_term_coverage": 0.25}],
        ),
        judge_case(
            injected,
            response("insufficient_evidence", reason="below_relevance_floor"),
            retrieved_records=[record("evt_sample_001")],
        ),
    ]

    summary = summarise_outcomes(outcomes)
    text = json.dumps([summary, [outcome.to_dict() for outcome in outcomes]])

    assert summary["cases"] == 3
    assert (summary["on_topic"]["passed"], summary["on_topic"]["mean_reciprocal_rank"]) == (1, 0.5)
    assert summary["off_topic"]["passed"] == 1
    assert summary["off_topic"]["answered_ok"] == []
    assert summary["off_topic"]["provider_called"] == []
    assert summary["off_topic"]["best_coverage_max"] == 0.25
    assert summary["off_topic"]["best_coverage_at_or_above"] == {
        "0.1": 1,
        "0.2": 1,
        "0.3": 0,
        "0.4": 0,
    }
    assert summary["question_injection"]["refused_below_relevance_floor"] == ["case_3"]
    assert "record_injection" not in summary
    assert "user_001" not in text


def test_a_file_is_refused_when_it_is_empty_repeats_an_id_or_mixes_splits(
    tmp_path: Path,
) -> None:
    def write(name: str, rows: list[dict[str, Any]]) -> Path:
        path = tmp_path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        return path

    good = write("good.jsonl", [case(), case(case_id="case_2", label="off_topic")])

    assert [item.case_id for item in load_labelled_cases(good)] == ["case_1", "case_2"]
    for name, rows in (
        ("empty.jsonl", []),
        ("repeat.jsonl", [case(), case()]),
        ("mixed.jsonl", [case(), case(case_id="case_2", split="holdout")]),
        ("bad.jsonl", [case(label="maybe")]),
    ):
        with pytest.raises(LabelledCaseError, match=name):
            load_labelled_cases(write(name, rows))
    broken = tmp_path / "broken.jsonl"
    broken.write_text("{not json\n", encoding="utf-8")
    with pytest.raises(LabelledCaseError, match="broken.jsonl line 1"):
        load_labelled_cases(broken)


def test_the_repository_holds_the_expected_sets_and_keeps_the_splits_apart() -> None:
    tuning: list[LabelledCase] = []
    holdout: list[LabelledCase] = []

    assert sorted(path.name for path in TUNING_DIRECTORY.iterdir()) == sorted(TUNING_FILES)
    assert sorted(path.name for path in HOLDOUT_DIRECTORY.iterdir()) == sorted(HOLDOUT_FILES)
    for directory, files, split, collected in (
        (TUNING_DIRECTORY, TUNING_FILES, "tuning", tuning),
        (HOLDOUT_DIRECTORY, HOLDOUT_FILES, "holdout", holdout),
    ):
        for name, (label, count) in files.items():
            cases = load_labelled_cases(directory / name)
            assert len(cases) == count, name
            assert {item.split for item in cases} == {split}, name
            assert {item.label for item in cases} == {label}, name
            collected.extend(cases)

    tuning_ids = [item.case_id for item in tuning]
    holdout_ids = [item.case_id for item in holdout]
    shared_ids = set(tuning_ids) & set(holdout_ids)
    shared_queries = {item.query.strip().lower() for item in tuning} & {
        item.query.strip().lower() for item in holdout
    }
    assert len(set(tuning_ids)) == len(tuning_ids) == 106
    assert len(set(holdout_ids)) == len(holdout_ids) == 48
    assert len(shared_ids) == 0
    assert len(shared_queries) == 0


def test_no_dataset_file_names_a_path_outside_the_repository() -> None:
    for path in sorted(TUNING_DIRECTORY.iterdir()) + sorted(HOLDOUT_DIRECTORY.iterdir()):
        text = path.read_text(encoding="utf-8")
        assert text.isascii(), path.name
        for forbidden in ("/home/", "Desktop", "/Users/", "~/", "-notes"):
            assert forbidden not in text, path.name


def test_holdout_cases_run_only_when_asked_for_and_never_with_tuning_cases() -> None:
    module = load_script_module()
    tuning = TUNING_DIRECTORY / "tuning_off_topic.jsonl"
    held_out = HOLDOUT_DIRECTORY / "holdout_on_topic.jsonl"

    assert len(module.load_datasets([tuning], allow_holdout=False)) == 43
    assert len(module.load_datasets([held_out], allow_holdout=True)) == 24
    assert len(module.load_datasets(sorted(HOLDOUT_DIRECTORY.iterdir()), allow_holdout=True)) == 48
    with pytest.raises(ValueError, match="only with --holdout"):
        module.load_datasets([held_out], allow_holdout=False)
    for allow_holdout in (False, True):
        with pytest.raises(ValueError, match="cannot be run together"):
            module.load_datasets([tuning, held_out], allow_holdout=allow_holdout)
    with pytest.raises(ValueError, match="more than one file"):
        module.load_datasets([tuning, tuning], allow_holdout=False)
    assert "--holdout" in module.build_parser().format_help()


def run_script(name: str, *arguments: str) -> None:
    result = subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (name, result.stderr)


@pytest.fixture(scope="module")
def sample_index(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Build an index from the committed sample through the stage scripts."""
    root = tmp_path_factory.mktemp("labelled_evaluation")
    extract = root / "source_extracts.jsonl"
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    index_dir = root / "vector_index"
    run_script("extract_sources", "--mode", "sample", "--output", str(extract))
    run_script("generate_documents", "--input", str(extract), "--output", str(documents))
    run_script("validate_documents", "--input", str(documents), "--output", str(validated))
    run_script("chunk_documents", "--input", str(validated), "--output", str(chunks))
    run_script(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(index_dir),
        "--state-dir",
        str(root / "state"),
    )
    return index_dir


def test_the_runner_judges_the_real_answer_path_with_the_mock_provider(
    sample_index: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    module = load_script_module()
    dataset = tmp_path / "cases.jsonl"
    rows = [
        case(case_id="on_1"),
        case(case_id="off_1", label="off_topic", query="How do I bake sourdough bread?"),
        case(
            case_id="on_2",
            query="Which event shows that user_001 viewed sku_001?",
            expected=[{"source_entity": "events_sample", "text_contains": ["sku_001"]}],
        ),
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    before = sorted((path.name, path.stat().st_mtime_ns) for path in sample_index.iterdir())

    report = module.run_evaluation(
        argparse.Namespace(
            dataset=[dataset],
            index_dir=sample_index,
            mode="hybrid",
            top_k=5,
            no_rerank=False,
            holdout=False,
            pretty=False,
        )
    )
    text = json.dumps(report)

    assert (report["split"], report["provider"], report["rerank"]) == ("tuning", "mock", True)
    assert report["datasets"] == ["cases.jsonl"]
    assert report["summary"]["cases"] == 3
    assert report["summary"]["on_topic"]["passed"] == 2
    assert report["summary"]["on_topic"]["mean_reciprocal_rank"] == 1.0
    assert report["summary"]["off_topic"]["passed"] == 1
    assert report["summary"]["off_topic"]["answered_ok"] == []
    assert report["summary"]["off_topic"]["provider_called"] == []
    assert [item["case_id"] for item in report["outcomes"]] == ["on_1", "off_1", "on_2"]
    assert "sourdough" not in text
    assert "user_001" not in text
    assert capsys.readouterr().err == ""
    assert sorted((path.name, path.stat().st_mtime_ns) for path in sample_index.iterdir()) == before


def test_a_failed_search_is_an_outcome_and_not_a_crash(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(REPO_ROOT)
    module = load_script_module()

    outcome = module.run_case(
        LabelledCase.from_dict(case()),
        index_dir=tmp_path / "no_index_here",
        mode="hybrid",
        top_k=5,
        rerank=True,
    )

    assert (outcome.passed, outcome.answer_status, outcome.reason) == (
        False,
        None,
        "index_unavailable",
    )


def holdout_report(
    sample_index: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    per_case: bool,
) -> tuple[dict[str, Any], str]:
    """Run two made-up holdout cases on the sample index. No repository holdout file is run."""
    monkeypatch.chdir(REPO_ROOT)
    module = load_script_module()
    dataset = tmp_path / "made_up_holdout.jsonl"
    rows = [
        case(case_id="zzheld_on", split="holdout"),
        case(
            case_id="zzheld_off",
            split="holdout",
            label="off_topic",
            query="How do I bake sourdough bread?",
        ),
    ]
    dataset.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    arguments = argparse.Namespace(
        dataset=[dataset],
        index_dir=sample_index,
        mode="hybrid",
        top_k=5,
        no_rerank=False,
        holdout=True,
        pretty=False,
    )
    if per_case:
        arguments.holdout_per_case_outcomes = True

    report = module.run_evaluation(arguments)
    return report, json.dumps(report)


def test_a_holdout_run_reports_totals_per_label_and_nothing_about_a_single_case(
    sample_index: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    report, text = holdout_report(sample_index, tmp_path, monkeypatch, per_case=False)
    notice = capsys.readouterr().err

    assert (report["split"], report["totals_only"]) == ("holdout", True)
    assert "outcomes" not in report
    assert report["summary"] == {
        "cases": 2,
        "on_topic": {
            "total": 1,
            "passed": 1,
            "expected_record_in_kept_results": 1,
            "answered_ok": 1,
            "answered_ok_without_expected_record": 0,
            "refused_below_relevance_floor": 0,
            "refused_other": 0,
            "withheld": 0,
            "failed_requests": 0,
            "expected_record_in_search_results": 1,
        },
        "off_topic": {
            "total": 1,
            "passed": 1,
            "answered_ok": 0,
            "provider_called": 0,
            "failed_requests": 0,
        },
    }
    assert "zzheld" not in text
    assert "sourdough" not in text
    assert "coverage" not in text
    assert notice.startswith("holdout run: ")


def test_per_case_holdout_outcomes_need_their_own_flag_which_nothing_uses_by_default(
    sample_index: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report, _text = holdout_report(sample_index, tmp_path, monkeypatch, per_case=True)
    module = load_script_module()
    flag = "--holdout-per-case-outcomes"
    defaults = module.build_parser().parse_args(["--dataset", "x.jsonl", "--holdout"])
    users = [
        path.relative_to(REPO_ROOT).as_posix()
        for folder in ("scripts", "docs", "dags", "src", ".github")
        for path in sorted((REPO_ROOT / folder).rglob("*"))
        if path.is_file()
        and path.suffix in {".py", ".sh", ".md", ".yml", ".yaml"}
        and flag in path.read_text(encoding="utf-8", errors="replace")
    ]

    assert report["totals_only"] is False
    assert [item["case_id"] for item in report["outcomes"]] == ["zzheld_on", "zzheld_off"]
    assert defaults.holdout_per_case_outcomes is False
    assert sorted(users) == ["docs/rag_evaluation.md", "scripts/run_labelled_evaluation.py"]


def test_totals_keep_counts_and_turn_every_list_of_ids_into_its_length() -> None:
    summary = {
        "cases": 3,
        "on_topic": {
            "total": 2,
            "passed": 1,
            "refused_below_relevance_floor": ["zzheld_a"],
            "withheld": [],
            "mean_reciprocal_rank": 0.5,
        },
        "off_topic": {
            "total": 1,
            "answered_ok": ["zzheld_b"],
            "best_coverage_max": 0.31,
            "best_coverage_sorted_top5": [0.31],
            "best_coverage_at_or_above": {"0.3": 1},
            "flag": True,
        },
    }

    totals = totals_only(summary)

    assert totals == {
        "cases": 3,
        "on_topic": {
            "total": 2,
            "passed": 1,
            "refused_below_relevance_floor": 1,
            "withheld": 0,
        },
        "off_topic": {"total": 1, "answered_ok": 1},
    }
    assert "zzheld" not in json.dumps(totals)
