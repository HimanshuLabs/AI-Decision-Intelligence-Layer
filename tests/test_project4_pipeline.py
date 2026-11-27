"""Tests for the ML-Pipeline-Anomaly-Detection mode of the extract script and the local pipeline.

No test here opens a database connection or a socket. Tests that run the stage
scripts put a stand-in driver (tests/fake_psycopg_driver.py) first on
PYTHONPATH, so the scripts run exactly as an operator runs them.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import shutil
import socket
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID

import pytest

from project5_ai.documents import hashing, templates
from project5_ai.documents.generator import build_document_id, generate_rag_document
from project5_ai.indexing.indexer import plan_stale_chunk_deletions
from project5_ai.serialization import json_default, scalar_to_text
from project5_ai.sources import base
from project5_ai.sources.project4_adapter import default_project4_postgres_config
from project5_ai.sources.project4_reader import (
    FORBIDDEN_ENVIRONMENT_VARIABLE,
    Project4ViewReader,
    build_project4_source_records,
)
from project5_ai.sources.project4_views import PROJECT4_VIEWS

REPO_ROOT = Path(__file__).resolve().parents[1]
ID_PATTERN = re.compile(r"[a-z0-9_]+")
SMALL_VOLUME = {
    "FAKE_P4_DRIFT_ROWS": "4",
    "FAKE_P4_ANOMALY_ROWS": "6",
    "FAKE_P4_NORMAL_ROWS": "3",
}
# Of the six anomalies of the stand-in, three belong to its one batch run and
# three are online predictions, which belong to no run and are not read.
SMALL_VOLUME_COUNTS = {
    "model_metadata": 5,
    "drift_validation_rollback": 4,
    "prediction_outputs": 3,
}
PRODUCTION_MODEL_DOCUMENT = "ragdoc_project4_model_metadata_isolation_forest_v004"
SESSION_ZONE = timezone(timedelta(hours=5, minutes=30))


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_for_project4_pipeline_tests", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


EXTRACT_SCRIPT = load_module("extract_sources", REPO_ROOT / "scripts" / "extract_sources.py")
RUNNER_SCRIPT = load_module("run_local_pipeline", REPO_ROOT / "scripts" / "run_local_pipeline.py")
FAKE_DRIVER = load_module("fake_psycopg_driver", REPO_ROOT / "tests" / "fake_psycopg_driver.py")


def driver_directory(tmp_path: Path, *, blocked: bool = False) -> Path:
    """Return a directory whose psycopg package is the stand-in, or one that fails to import."""
    package = tmp_path / ("blocked_driver" if blocked else "driver") / "psycopg"
    package.mkdir(parents=True)
    if blocked:
        (package / "__init__.py").write_text(
            'raise ImportError("blocked for the test")\n',
            encoding="utf-8",
        )
    else:
        shutil.copyfile(REPO_ROOT / "tests" / "fake_psycopg_driver.py", package / "__init__.py")
    return package.parent


def script_environment(driver: Path, **extra: str) -> dict[str, str]:
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != FORBIDDEN_ENVIRONMENT_VARIABLE and not name.startswith("FAKE_P4_")
    }
    environment["PYTHONPATH"] = os.pathsep.join([str(driver), str(REPO_ROOT / "src")])
    environment.update(SMALL_VOLUME)
    environment.update(extra)
    return environment


def run_script(
    name: str,
    *arguments: str,
    environment: dict[str, str],
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def output_count(line: str, name: str) -> int:
    match = re.search(rf"\b{name}=(\d+)", line)
    assert match is not None, line
    return int(match.group(1))


@dataclass
class Workspace:
    root: Path
    driver: Path

    @property
    def extract_path(self) -> Path:
        return self.root / "source_extracts.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.root / "vector_index"

    def extract(self, mode: str = "project4", **extra: str) -> subprocess.CompletedProcess[str]:
        return run_script(
            "extract_sources",
            "--mode",
            mode,
            "--output",
            str(self.extract_path),
            environment=script_environment(self.driver, **extra),
        )

    def run_stages(self, *index_options: str, mode: str = "project4", **extra: str) -> str:
        """Run extract, generate, validate, chunk and index. Return the index output line."""
        environment = script_environment(self.driver, **extra)
        documents = self.root / "documents.jsonl"
        validated = self.root / "documents_validated.jsonl"
        chunks = self.root / "chunks.jsonl"
        commands = [
            ("extract_sources", "--mode", mode, "--output", str(self.extract_path)),
            ("generate_documents", "--input", str(self.extract_path), "--output", str(documents)),
            ("validate_documents", "--input", str(documents), "--output", str(validated)),
            ("chunk_documents", "--input", str(validated), "--output", str(chunks)),
            (
                "incremental_index",
                "--chunks",
                str(chunks),
                "--index-dir",
                str(self.index_dir),
                "--state-dir",
                str(self.root / "state"),
                *index_options,
            ),
        ]
        output = ""
        for name, *arguments in commands:
            result = run_script(name, *arguments, environment=environment)
            assert result.returncode == 0, (name, result.stderr)
            output = result.stdout.strip()
        return output

    def indexed(self) -> list[dict[str, Any]]:
        return read_jsonl(self.index_dir / "documents.jsonl")

    def chunk_ids_by_document(self) -> dict[str, set[str]]:
        grouped: dict[str, set[str]] = {}
        for entry in self.indexed():
            parent = entry["metadata"]["parent_document_id"]
            grouped.setdefault(parent, set()).add(entry["document_id"])
        return grouped


@pytest.fixture
def workspace(tmp_path: Path) -> Workspace:
    root = tmp_path / "generated"
    root.mkdir()
    return Workspace(root=root, driver=driver_directory(tmp_path))


@pytest.fixture
def small_volume(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FORBIDDEN_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.delenv("FAKE_P4_FAIL", raising=False)
    monkeypatch.delenv("FAKE_P4_MODEL_NOTE", raising=False)
    for name, value in SMALL_VOLUME.items():
        monkeypatch.setenv(name, value)


def fake_connection_factory(config: Any, settings: Any) -> Any:
    connection = FAKE_DRIVER.connect(user=config.username)
    connection.read_only = True
    connection.isolation_level = FAKE_DRIVER.IsolationLevel.REPEATABLE_READ
    return connection


def build_fake_records() -> list[Any]:
    records: list[Any] = []
    for view in PROJECT4_VIEWS:
        rows = FAKE_DRIVER.ROW_BUILDERS[view.view_name]()
        records.extend(build_project4_source_records(view, rows))
    return records


def test_timezone_aware_datetime_is_written_in_utc() -> None:
    moment = datetime(2026, 11, 15, 7, 36, 41, 822030, tzinfo=SESSION_ZONE)

    assert scalar_to_text(moment) == "2026-11-15T02:06:41.822030+00:00"


def test_microseconds_with_trailing_zeros_keep_six_digits() -> None:
    moment = datetime(2026, 11, 15, 2, 6, 41, 822030, tzinfo=UTC)

    assert scalar_to_text(moment) == "2026-11-15T02:06:41.822030+00:00"
    assert scalar_to_text(moment.replace(microsecond=500000)).endswith("41.500000+00:00")


def test_zero_microseconds_are_left_out() -> None:
    moment = datetime(2026, 11, 15, 2, 6, 41, tzinfo=UTC)

    assert scalar_to_text(moment) == "2026-11-15T02:06:41+00:00"


def test_naive_datetime_is_written_unchanged() -> None:
    assert scalar_to_text(datetime(2026, 11, 15, 2, 6, 41)) == "2026-11-15T02:06:41"


def test_decimal_is_written_as_fixed_point_text_with_every_digit() -> None:
    assert scalar_to_text(Decimal("0.05071884984025559")) == "0.05071884984025559"
    assert scalar_to_text(Decimal("12.40")) == "12.40"
    assert json.dumps({"rate": Decimal("0.0")}, default=json_default) == '{"rate": "0.0"}'


def test_decimal_with_an_exponent_is_never_written_in_scientific_notation() -> None:
    assert str(Decimal("1E-7")) == "1E-7"
    assert scalar_to_text(Decimal("1E-7")) == "0.0000001"
    assert scalar_to_text(Decimal("1E+3")) == "1000"


def test_uuid_is_written_in_lower_case_with_hyphens() -> None:
    value = UUID("0000000A-0000-0000-0000-00000000C350")

    assert scalar_to_text(value) == "0000000a-0000-0000-0000-00000000c350"


def test_other_values_are_left_to_the_caller() -> None:
    for value in (True, None, 7, 0.5, "text", ["a"], {"a": 1}):
        assert scalar_to_text(value) is None

    assert json_default(Path("a/b")) == "a/b"
    assert json.dumps({"flag": True, "missing": None}) == '{"flag": true, "missing": null}'


def test_record_hash_canonical_json_and_templates_share_the_one_conversion() -> None:
    moment = datetime(2026, 11, 15, 7, 36, 41, 822030, tzinfo=SESSION_ZONE)
    expected_time = "2026-11-15T02:06:41.822030+00:00"

    assert base.json_default is json_default
    assert EXTRACT_SCRIPT.json_default is json_default
    assert hashing.normalize_for_hash(moment) == expected_time
    assert hashing.normalize_for_hash(Decimal("1E-7")) == "0.0000001"
    assert templates.stringify_value(moment) == expected_time
    assert templates.stringify_value(Decimal("1E-7")) == "0.0000001"
    assert templates.stringify_value(UUID(int=50_000)).endswith("00000000c350")


def test_project4_mode_writes_the_records_of_all_three_views(workspace: Workspace) -> None:
    result = workspace.extract()
    records = read_jsonl(workspace.extract_path)
    counts: dict[str, int] = {}
    for record in records:
        counts[record["source_entity"]] = counts.get(record["source_entity"], 0) + 1

    assert result.returncode == 0, result.stderr
    assert counts == SMALL_VOLUME_COUNTS
    assert {record["source_project"] for record in records} == {"project4"}
    model = next(record for record in records if record["source_entity"] == "model_metadata")
    assert model["payload"]["baseline_anomaly_rate"] == "0.05071884984025559"
    for record in records:
        assert record["event_timestamp"] == record["payload"]["event_timestamp"]
        assert record["event_timestamp"].endswith("+00:00")


def test_document_text_is_the_same_after_a_round_trip_through_the_file(
    small_volume: None,
) -> None:
    records = build_fake_records()
    assert len(records) == 5 + 4 + 9

    for record in records:
        in_memory = EXTRACT_SCRIPT.extracted_record_to_dict(record)
        from_file = json.loads(json.dumps(in_memory, default=json_default, sort_keys=True))

        assert generate_rag_document(from_file).text == generate_rag_document(in_memory).text
        assert from_file["event_timestamp"].endswith("+00:00")


def test_two_extracts_of_unchanged_rows_give_identical_record_hashes(
    workspace: Workspace,
) -> None:
    assert workspace.extract().returncode == 0
    first = {r["source_record_id"]: r["document_hash"] for r in read_jsonl(workspace.extract_path)}
    assert workspace.extract().returncode == 0
    second = {r["source_record_id"]: r["document_hash"] for r in read_jsonl(workspace.extract_path)}

    assert len(first) == 12
    assert first == second


@pytest.mark.parametrize(
    "failure",
    ["drift", "connect", "duplicate", "credential_variable", "missing_driver"],
)
def test_a_failed_read_writes_nothing_and_leaks_nothing(tmp_path: Path, failure: str) -> None:
    driver = driver_directory(tmp_path, blocked=failure == "missing_driver")
    extra: dict[str, str] = {}
    if failure in ("drift", "connect", "duplicate"):
        extra["FAKE_P4_FAIL"] = failure
    if failure == "credential_variable":
        extra[FORBIDDEN_ENVIRONMENT_VARIABLE] = "present"
    output_dir = tmp_path / "generated"
    output_dir.mkdir()
    output_path = output_dir / "source_extracts.jsonl"
    summary_path = output_dir / "source_extract_summary.json"
    previous = b"the previous extract\n"
    previous_summary = b"the previous summary\n"
    output_path.write_bytes(previous)
    summary_path.write_bytes(previous_summary)

    result = run_script(
        "extract_sources",
        "--mode",
        "project4",
        "--output",
        str(output_path),
        "--summary-output",
        str(summary_path),
        environment=script_environment(driver, **extra),
    )

    assert result.returncode == 1
    assert output_path.read_bytes() == previous
    assert summary_path.read_bytes() == previous_summary
    assert sorted(path.name for path in output_dir.iterdir()) == [
        "source_extract_summary.json",
        "source_extracts.jsonl",
    ]
    assert "Nothing was written" in result.stderr
    assert "Traceback" not in result.stderr
    assert FAKE_DRIVER.LEAK_MARKER not in result.stdout + result.stderr


def test_project4_mode_builds_no_other_source_and_opens_no_socket(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    small_volume: None,
) -> None:
    def refuse(*arguments: Any, **keywords: Any) -> Any:
        raise AssertionError("ML-Pipeline-Anomaly-Detection mode must not reach this")

    monkeypatch.setattr(EXTRACT_SCRIPT, "build_sample_extraction_results", refuse)
    monkeypatch.setattr(EXTRACT_SCRIPT, "build_local_extraction_results", refuse)
    monkeypatch.setattr(EXTRACT_SCRIPT, "build_project1_source_adapters", refuse)
    monkeypatch.setattr(EXTRACT_SCRIPT, "build_project2_project3_source_adapters", refuse)
    monkeypatch.setattr(EXTRACT_SCRIPT, "build_project4_source_adapters", refuse)
    monkeypatch.setattr(socket, "socket", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(
        EXTRACT_SCRIPT,
        "build_project4_view_reader",
        lambda: Project4ViewReader(
            config=default_project4_postgres_config(),
            connection_factory=fake_connection_factory,
        ),
    )
    output_path = tmp_path / "source_extracts.jsonl"

    exit_code = EXTRACT_SCRIPT.main(["--mode", "project4", "--output", str(output_path)])

    assert exit_code == 0
    assert len(read_jsonl(output_path)) == 12


def test_sample_mode_never_builds_the_project4_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse() -> Any:
        raise AssertionError("sample mode must not build the ML-Pipeline-Anomaly-Detection reader")

    monkeypatch.setattr(EXTRACT_SCRIPT, "build_project4_view_reader", refuse)
    output_path = tmp_path / "source_extracts.jsonl"

    exit_code = EXTRACT_SCRIPT.main(["--mode", "sample", "--output", str(output_path)])

    assert exit_code == 0
    assert {record["source_project"] for record in read_jsonl(output_path)} == {"project1"}


def test_document_and_chunk_ids_are_valid_and_unique_across_the_views(
    workspace: Workspace,
    small_volume: None,
) -> None:
    document_ids = [build_document_id(r.to_source_metadata()) for r in build_fake_records()]
    workspace.run_stages()
    chunk_ids = [entry["document_id"] for entry in workspace.indexed()]

    assert len(set(document_ids)) == len(document_ids)
    assert len(set(chunk_ids)) == len(chunk_ids)
    assert all(ID_PATTERN.fullmatch(value) for value in (*document_ids, *chunk_ids))
    assert PRODUCTION_MODEL_DOCUMENT in document_ids
    assert (
        "ragdoc_project4_prediction_outputs_00000000_0000_0000_0000_00000000c350" in document_ids
    )
    # Row c351 is an anomaly of the batch run; row c350 is an online prediction.
    assert any("00000000c351" in value for value in chunk_ids)
    assert not any("00000000c350" in value for value in chunk_ids)
    assert any(
        value.startswith("ragdoc_project4_drift_validation_rollback_rollback_0000")
        for value in document_ids
    )
    assert f"chunk_{PRODUCTION_MODEL_DOCUMENT}_0000" in chunk_ids


def test_second_project4_run_on_unchanged_views_upserts_nothing(workspace: Workspace) -> None:
    first = workspace.run_stages()
    second = workspace.run_stages()

    assert output_count(first, "requested") >= 12
    assert output_count(first, "upserted") == output_count(first, "requested")
    assert output_count(second, "upserted") == 0
    assert output_count(second, "skipped") == output_count(first, "requested")
    assert output_count(second, "deleted") == 0


def test_project4_run_with_delete_missing_keeps_the_project1_sample(
    workspace: Workspace,
) -> None:
    workspace.run_stages(mode="sample")
    sample_ids = {entry["document_id"] for entry in workspace.indexed()}

    output = workspace.run_stages("--delete-missing")
    projects = [entry["metadata"]["source_project"] for entry in workspace.indexed()]

    assert sample_ids
    assert output_count(output, "deleted") == 0
    assert sample_ids <= {entry["document_id"] for entry in workspace.indexed()}
    assert projects.count("project1") == len(sample_ids)
    assert projects.count("project4") >= 12


def test_stale_chunks_are_only_chosen_from_documents_in_the_input() -> None:
    stale = plan_stale_chunk_deletions(
        {"a_0": "a"},
        {"a_0": "a", "a_1": "a", "a_2": "a", "b_0": "b", "b_1": "b", "c_0": None, "d_0": ""},
    )

    assert stale == ("a_1", "a_2")
    assert plan_stale_chunk_deletions({}, {"a_0": "a"}) == ()
    assert plan_stale_chunk_deletions({"a_0": None}, {"a_1": None}) == ()


def test_a_shrunken_document_loses_its_extra_chunks_without_delete_missing(
    workspace: Workspace,
) -> None:
    long_note = " ".join(f"word{number}" for number in range(400))
    workspace.run_stages(FAKE_P4_MODEL_NOTE=long_note)
    before = workspace.chunk_ids_by_document()

    output = workspace.run_stages()
    after = workspace.chunk_ids_by_document()

    removed = before[PRODUCTION_MODEL_DOCUMENT] - after[PRODUCTION_MODEL_DOCUMENT]
    assert len(before[PRODUCTION_MODEL_DOCUMENT]) > len(after[PRODUCTION_MODEL_DOCUMENT]) >= 1
    assert output_count(output, "deleted") == len(removed)
    assert after[PRODUCTION_MODEL_DOCUMENT] <= before[PRODUCTION_MODEL_DOCUMENT]
    for document_id, chunk_ids in before.items():
        if document_id != PRODUCTION_MODEL_DOCUMENT:
            assert after[document_id] == chunk_ids


def test_full_project4_run_has_no_evaluate_stage_and_sample_is_unchanged() -> None:
    sample_stages = RUNNER_SCRIPT.selected_stage_names("all")
    project4_stages = RUNNER_SCRIPT.selected_stage_names("all", "project4")

    assert len(sample_stages) == 9 and "evaluate" in sample_stages
    assert RUNNER_SCRIPT.selected_stage_names("all", "sample") == sample_stages
    assert RUNNER_SCRIPT.selected_stage_names("all", "local") == sample_stages
    assert project4_stages == [name for name in sample_stages if name != "evaluate"]
    assert RUNNER_SCRIPT.selected_stage_names("evaluate", "project4") == ["evaluate"]


def test_airflow_dag_still_runs_sample_mode_only() -> None:
    text = (REPO_ROOT / "dags" / "project5_local_rag_pipeline.py").read_text(encoding="utf-8")

    assert re.findall(r'"--mode",\s*"(\w+)"', text) == ["sample"]
    assert "project4" not in text


def test_contract_notes_are_true_and_point_at_the_recorded_live_run() -> None:
    text = (REPO_ROOT / "contracts" / "project4_sources.yaml").read_text(encoding="utf-8")

    assert "No Project 4 connector." not in text
    assert "No ML-Pipeline-Anomaly-Detection connector." not in text
    assert "No PostgreSQL reader." not in text
    assert "No RAG indexing." not in text
    assert "run with --mode project4" in text
    assert "No live run is recorded here yet." not in text
    assert "The live run is recorded under verification." in text
    assert "contract_status: views_verified\n" in text
    assert "runtime_availability: unverified\n" in text
