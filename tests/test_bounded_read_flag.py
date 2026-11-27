"""The truncated flag, from the read of a source to every place that reports it.

A bounded read records three things per source: records_read, slice_limit
(null for a source read in full) and truncated. These tests follow them through
the extraction result, the extraction summary, the index manifest, the report
of the pipeline run and GET /index/summary, and pin what an index written
before they existed reports. The ML-Pipeline-Anomaly-Detection predictions also record the batch
run they were read from (batch_run_id, selection_row_count); each place that
carries them has a test, and so does a read when the anomaly platform holds no batch run.
No test needs Real-time-personalization-pipeline or the anomaly platform: the feature pipeline is a
stand-in server on a free loopback port, and the anomaly platform is the stand-in driver in tests/.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID

import httpx
import pytest

from project5_ai.api.app import build_index_status, build_index_summary, create_app
from project5_ai.api.schemas import IndexStatusResponse, IndexSummaryResponse
from project5_ai.sources.base import (
    BatchRunRead,
    ExtractionResult,
    ExtractionStatus,
    successful_extraction,
)
from project5_ai.sources.project1_features_reader import (
    Project1FeaturesReader,
    Project1ReadSettings,
)
from project5_ai.sources.project4_adapter import default_project4_postgres_config
from project5_ai.sources.project4_reader import Project4ViewReader

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_SOURCE = "project1.files.events_sample"
USERS_SOURCE = "project1.api.features"
SAMPLE_READ = {"records_read": 2, "slice_limit": None, "truncated": False}


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_for_bounded_read_tests", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


STAND_IN = load_module("project1_api_stand_in", REPO_ROOT / "tests" / "project1_api_stand_in.py")
EXTRACT_SCRIPT = load_module("extract_sources", REPO_ROOT / "scripts" / "extract_sources.py")
FAKE_DRIVER_FILE = REPO_ROOT / "tests" / "fake_psycopg_driver.py"
FAKE_DRIVER = load_module("fake_psycopg_driver", FAKE_DRIVER_FILE)

PREDICTIONS_SOURCE = "project4.postgres.prediction_outputs"
PROJECT4_SOURCES = (
    "project4.postgres.model_metadata",
    PREDICTIONS_SOURCE,
    "project4.postgres.drift_validation_rollback",
)
# Nine predictions: six anomalies, of which the three with an odd number belong
# to the one batch run of the stand-in driver; the others are online.
SMALL_PROJECT4 = {
    "FAKE_P4_DRIFT_ROWS": "4",
    "FAKE_P4_ANOMALY_ROWS": "6",
    "FAKE_P4_NORMAL_ROWS": "3",
}
FAKE_RUN_ID = str(UUID(int=7))
# The run's greatest recorded_at is that of prediction 7, written in UTC.
FAKE_RUN_RECORDED_AT = "2026-11-15T02:06:48.822030+00:00"
RUN_READ = {
    "records_read": 3,
    "slice_limit": 2_000,
    "truncated": False,
    "batch_run_id": FAKE_RUN_ID,
    "selection_row_count": 3,
}
NO_RUN_READ = {
    "records_read": 0,
    "slice_limit": 2_000,
    "truncated": False,
    "batch_run_id": None,
    "selection_row_count": 0,
}


def run_script(name: str, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )


def must_run(name: str, *arguments: str) -> str:
    result = run_script(name, *arguments)
    assert result.returncode == 0, (name, result.stderr)
    return result.stdout


class Build:
    """One directory of generated artifacts, filled by the stage scripts."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    @property
    def extract(self) -> Path:
        return self.root / "source_extracts.jsonl"

    @property
    def summary(self) -> Path:
        return self.root / "source_extract_summary.json"

    @property
    def chunks(self) -> Path:
        return self.root / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.root / "vector_index"

    def extract_sample(self) -> None:
        must_run(
            "extract_sources",
            "--mode",
            "sample",
            "--output",
            str(self.extract),
            "--summary-output",
            str(self.summary),
        )

    def extract_users(
        self, user_count: int, monkeypatch: pytest.MonkeyPatch, **settings: Any
    ) -> None:
        with STAND_IN.running_stand_in(row_count=user_count) as server:
            monkeypatch.setattr(
                EXTRACT_SCRIPT,
                "build_project1_features_reader",
                lambda: Project1FeaturesReader(
                    port=server.port, settings=Project1ReadSettings(**settings)
                ),
            )
            code = EXTRACT_SCRIPT.main(
                [
                    "--mode",
                    "project1",
                    "--output",
                    str(self.extract),
                    "--summary-output",
                    str(self.summary),
                ]
            )
        assert code == 0

    def extract_project4(self, monkeypatch: pytest.MonkeyPatch, **environment: str) -> None:
        """Read ML-Pipeline-Anomaly-Detection through the stand-in driver, as the extract script
        does."""
        monkeypatch.delenv("PGPASSWORD", raising=False)
        for name in ("FAKE_P4_FAIL", "FAKE_P4_ONLINE_ONLY", "FAKE_P4_MODEL_NOTE", "FAKE_P4_RUN"):
            monkeypatch.delenv(name, raising=False)
        for name, value in {**SMALL_PROJECT4, **environment}.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(EXTRACT_SCRIPT, "build_project4_view_reader", fake_project4_reader)
        code = EXTRACT_SCRIPT.main(
            [
                "--mode",
                "project4",
                "--output",
                str(self.extract),
                "--summary-output",
                str(self.summary),
            ]
        )
        assert code == 0

    def summary_results(self) -> dict[str, dict[str, Any]]:
        payload = json.loads(self.summary.read_text(encoding="utf-8"))
        return {item["source_id"]: item for item in payload["results"]}

    def chunk(self) -> None:
        documents = self.root / "documents.jsonl"
        validated = self.root / "documents_validated.jsonl"
        must_run("generate_documents", "--input", str(self.extract), "--output", str(documents))
        must_run("validate_documents", "--input", str(documents), "--output", str(validated))
        must_run("chunk_documents", "--input", str(validated), "--output", str(self.chunks))

    def index(self, *options: str, summary: bool = True) -> subprocess.CompletedProcess[str]:
        return run_script(
            "incremental_index",
            "--chunks",
            str(self.chunks),
            "--index-dir",
            str(self.index_dir),
            "--state-dir",
            str(self.root / "state"),
            *(["--source-summary", str(self.summary)] if summary else []),
            *options,
        )

    def must_index(self, *options: str, summary: bool = True) -> None:
        result = self.index(*options, summary=summary)
        assert result.returncode == 0, result.stderr

    def manifest(self) -> dict[str, Any]:
        return json.loads((self.index_dir / "manifest.json").read_text(encoding="utf-8"))

    def index_bytes(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in sorted(self.index_dir.iterdir())}


@pytest.fixture
def build(tmp_path: Path) -> Build:
    return Build(tmp_path / "generated")


def fake_project4_reader() -> Project4ViewReader:
    """Return the ML-Pipeline-Anomaly-Detection reader with the stand-in driver in place of
    psycopg."""

    def factory(config: Any, settings: Any) -> Any:
        connection = FAKE_DRIVER.connect(user=config.username)
        connection.read_only = True
        connection.isolation_level = FAKE_DRIVER.IsolationLevel.REPEATABLE_READ
        return connection

    return Project4ViewReader(
        config=default_project4_postgres_config(), connection_factory=factory
    )


def http_get(app: Any, path: str) -> httpx.Response:
    async def call() -> httpx.Response:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get(path)

    return asyncio.run(call())


def test_an_extraction_result_cannot_carry_a_flag_that_contradicts_itself() -> None:
    plain = successful_extraction("made.up.source", ())

    assert (plain.truncated, plain.slice_limit) == (False, None)
    with pytest.raises(ValueError, match="must record its slice_limit"):
        successful_extraction("made.up.source", (), truncated=True)
    with pytest.raises(ValueError, match="true or false"):
        ExtractionResult(
            source_id="made.up.source",
            status=ExtractionStatus.SUCCESS,
            message="made up",
            truncated="yes",  # type: ignore[arg-type]
        )
    for bad_limit in (0, -3, True, 2.5):
        with pytest.raises(ValueError, match="positive integer or None"):
            successful_extraction("made.up.source", (), slice_limit=bad_limit)  # type: ignore[arg-type]


def pipeline_root(tmp_path: Path) -> Path:
    """Return a repository root whose generated artifacts land under tmp_path.

    The stage scripts, the sample data and the evaluation set are the real
    ones, reached through links; only data/generated is new.
    """
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    for name in ("scripts", "evaluation"):
        (root / name).symlink_to(REPO_ROOT / name)
    (root / "data" / "sample").symlink_to(REPO_ROOT / "data" / "sample")
    return root


def test_the_sample_pipeline_reports_its_source_as_read_in_full(tmp_path: Path) -> None:
    root = pipeline_root(tmp_path)
    generated = root / "data" / "generated"

    result = run_script("run_local_pipeline", "--repo-root", str(root), "--mode", "sample")
    report = json.loads(result.stdout)
    manifest = json.loads((generated / "vector_index" / "manifest.json").read_text("utf-8"))
    summary = json.loads((generated / "source_extract_summary.json").read_text("utf-8"))
    extract_stage = next(stage for stage in report["stages"] if stage["name"] == "extract")

    assert result.returncode == 0, result.stdout
    assert (report["status"], report["stage_count"], report["failed_stage_count"]) == ("ok", 9, 0)
    assert report["source_reads"] == {SAMPLE_SOURCE: SAMPLE_READ}
    assert manifest["source_reads"] == {SAMPLE_SOURCE: SAMPLE_READ}
    assert summary["truncated_source_count"] == 0
    assert extract_stage["stdout_tail"] == [
        "Extraction completed: mode=sample, sources=1, records=2, skipped=0, failed=0, truncated=0"
    ]
    # The flag is manifest data: no data file holds it, so no hash covers it.
    assert sorted(manifest["files_sha256"]) == ["documents", "term_statistics", "vectors"]
    assert sorted(path.name for path in (generated / "vector_index").iterdir()) == [
        "documents.jsonl",
        "manifest.json",
        "term_statistics.json",
        "vectors.npy",
    ]


def test_a_run_of_one_stage_reports_no_source_reads(tmp_path: Path) -> None:
    result = run_script(
        "run_local_pipeline",
        "--repo-root",
        str(pipeline_root(tmp_path)),
        "--stage",
        "preflight",
    )

    assert json.loads(result.stdout)["source_reads"] == {}


def test_a_truncated_read_is_recorded_in_the_manifest_and_shown_by_the_summary(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_sample()
    build.chunk()
    build.must_index()

    build.extract_users(13, monkeypatch, slice_limit=10)
    build.chunk()
    build.must_index()

    cut_read = {"records_read": 10, "slice_limit": 10, "truncated": True}
    manifest = build.manifest()
    summary = build_index_summary(index_path=build.index_dir)
    status = build_index_status(index_path=build.index_dir)
    # The run that read the users kept what the earlier run recorded for the sample.
    assert manifest["source_reads"] == {USERS_SOURCE: cut_read, SAMPLE_SOURCE: SAMPLE_READ}
    assert {name: read.model_dump() for name, read in summary.source_reads.items()} == {
        USERS_SOURCE: cut_read,
        SAMPLE_SOURCE: SAMPLE_READ,
    }
    assert (summary.status, status.status, status.document_count) == ("ok", "ok", 12)
    assert "source_reads" in IndexSummaryResponse.model_fields
    assert "source_reads" not in IndexStatusResponse.model_fields
    assert "truncated" not in IndexStatusResponse.model_fields

    build.extract_users(10, monkeypatch, slice_limit=10)
    build.chunk()
    build.must_index()

    assert build.manifest()["source_reads"][USERS_SOURCE] == {
        "records_read": 10,
        "slice_limit": 10,
        "truncated": False,
    }


def test_a_summary_that_does_not_describe_the_chunks_is_refused_and_nothing_changes(
    build: Build,
) -> None:
    build.extract_sample()
    build.chunk()
    build.must_index()
    before = build.index_bytes()
    summary = json.loads(build.summary.read_text(encoding="utf-8"))

    wrong_count = json.loads(json.dumps(summary))
    wrong_count["results"][0]["record_count"] = 3
    other_source = json.loads(json.dumps(summary))
    other_source["results"][0]["source_id"] = "made.up.other_source"
    written_before_the_flag = json.loads(json.dumps(summary))
    del written_before_the_flag["results"][0]["truncated"]

    for payload, message in (
        (wrong_count, "does not describe the input chunks"),
        (other_source, "does not describe the input chunks"),
        (written_before_the_flag, "does not record record_count, slice_limit and truncated"),
    ):
        build.summary.write_text(json.dumps(payload), encoding="utf-8")
        result = build.index()

        assert result.returncode == 1
        assert message in result.stderr
        assert "Nothing was changed" in result.stderr or "was changed" in result.stderr
        assert build.index_bytes() == before


def test_a_run_without_a_summary_records_nothing_for_its_sources_and_keeps_the_others(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_sample()
    build.chunk()
    build.must_index()
    build.extract_users(13, monkeypatch, slice_limit=10)
    build.chunk()
    build.must_index()

    build.must_index(summary=False)

    # Nothing describes this run's read of the users, so nothing is claimed for it.
    assert build.manifest()["source_reads"] == {SAMPLE_SOURCE: SAMPLE_READ}


def test_an_index_written_before_the_flag_reports_no_source_reads(build: Build) -> None:
    build.extract_sample()
    build.chunk()
    build.must_index()
    manifest_path = build.index_dir / "manifest.json"
    manifest = build.manifest()
    del manifest["source_reads"]
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")

    summary = build_index_summary(index_path=build.index_dir)
    search = run_script(
        "search_vector_index",
        "--index-dir",
        str(build.index_dir),
        "--query",
        "product view",
        "--mode",
        "hybrid",
    )

    # Not known is reported as nothing, never as "not truncated".
    assert summary.status == "ok"
    assert summary.source_reads == {}
    assert search.returncode == 0, search.stderr
    assert build_index_status(index_path=build.index_dir).status == "ok"

    build.must_index()

    assert build.manifest()["source_reads"] == {SAMPLE_SOURCE: SAMPLE_READ}


def test_a_malformed_source_read_in_a_manifest_is_left_out_not_repaired(build: Build) -> None:
    build.extract_sample()
    build.chunk()
    build.must_index()
    manifest_path = build.index_dir / "manifest.json"
    manifest = build.manifest()
    manifest["source_reads"] = {
        SAMPLE_SOURCE: SAMPLE_READ,
        "made.up.no_flag": {"records_read": 4, "slice_limit": 4},
        "made.up.text_flag": {"records_read": 4, "slice_limit": 4, "truncated": "false"},
        "made.up.extra": {"records_read": 4, "slice_limit": 4, "truncated": True, "x": 1},
        "made.up.negative": {"records_read": -1, "slice_limit": None, "truncated": False},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")

    summary = build_index_summary(index_path=build.index_dir)

    assert sorted(summary.source_reads) == [SAMPLE_SOURCE]


CLOCK_FIELDS = ("ingestion_timestamp", "generated_at")


def without_the_clock(value: Any) -> Any:
    """Return a document without the two times of the run that wrote it."""
    if isinstance(value, dict):
        return {
            name: without_the_clock(item)
            for name, item in value.items()
            if name not in CLOCK_FIELDS
        }
    if isinstance(value, list):
        return [without_the_clock(item) for item in value]
    return value


def test_two_builds_from_the_same_users_differ_only_in_the_time_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    builds = []
    for name in ("first", "second"):
        build = Build(tmp_path / name)
        build.extract_users(25, monkeypatch, slice_limit=20)
        build.chunk()
        build.must_index()
        builds.append(build)

    first, second = (build.index_bytes() for build in builds)
    documents = [
        [without_the_clock(json.loads(line)) for line in files["documents.jsonl"].splitlines()]
        for files in (first, second)
    ]
    # Every document records when its run read the source and when the document
    # was generated, so two separate builds never have the same documents file.
    # Everything else is the same.
    assert documents[0] == documents[1]
    assert len(documents[0]) == 20
    assert first["vectors.npy"] == second["vectors.npy"]
    assert first["term_statistics.json"] == second["term_statistics.json"]


def test_a_second_read_of_the_same_users_leaves_the_index_files_byte_identical(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_users(25, monkeypatch, slice_limit=20)
    build.chunk()
    build.must_index()
    before = build.index_bytes()

    build.extract_users(25, monkeypatch, slice_limit=20)
    build.chunk()
    result = build.index()

    after = build.index_bytes()
    assert result.returncode == 0, result.stderr
    assert "upserted=0 skipped=20" in result.stdout
    for name in ("documents.jsonl", "vectors.npy", "term_statistics.json"):
        assert after[name] == before[name]


def test_a_batch_run_read_must_agree_with_its_records() -> None:
    run = BatchRunRead(batch_run_id=FAKE_RUN_ID, selection_row_count=3)

    assert successful_extraction("made.up.source", (), batch_run=None).batch_run is None
    with pytest.raises(ValueError, match="selects no records"):
        BatchRunRead(batch_run_id=None, selection_row_count=1)
    with pytest.raises(ValueError, match="non-empty string or None"):
        BatchRunRead(batch_run_id=" ", selection_row_count=0)
    for bad_count in (-1, True, 1.0):
        with pytest.raises(ValueError, match="non-negative integer"):
            BatchRunRead(batch_run_id=FAKE_RUN_ID, selection_row_count=bad_count)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="say whether the selection held more"):
        successful_extraction("made.up.source", (), slice_limit=5, batch_run=run)
    assert successful_extraction(
        "made.up.source", (), truncated=True, slice_limit=5, batch_run=run
    ).truncated


def test_the_extract_summary_names_the_batch_run_of_the_predictions(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)

    results = build.summary_results()
    predictions = results[PREDICTIONS_SOURCE]

    assert sorted(results) == sorted(PROJECT4_SOURCES)
    fields = ("record_count", "slice_limit", "truncated", "batch_run_id", "selection_row_count")
    assert [predictions[name] for name in fields] == [3, 2_000, False, FAKE_RUN_ID, 3]
    # The run line names the run and when it was recorded.
    assert predictions["message"] == (
        f"Read 3 of 3 anomalies of batch run {FAKE_RUN_ID}, recorded_at "
        f"{FAKE_RUN_RECORDED_AT}, the latest, from integration.prediction_outputs "
        "(9 rows in the view); slice limit 2000, truncated false."
    )
    # Only a source read from a batch run carries the run fields.
    for source_id in PROJECT4_SOURCES:
        if source_id != PREDICTIONS_SOURCE:
            assert "batch_run_id" not in results[source_id]
            assert "selection_row_count" not in results[source_id]


def test_the_manifest_records_the_batch_run_of_the_predictions(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index()

    reads = build.manifest()["source_reads"]

    assert sorted(reads) == sorted(PROJECT4_SOURCES)
    assert reads[PREDICTIONS_SOURCE] == RUN_READ
    assert reads["project4.postgres.model_metadata"] == {
        "records_read": 5,
        "slice_limit": None,
        "truncated": False,
    }
    assert reads["project4.postgres.drift_validation_rollback"] == {
        "records_read": 4,
        "slice_limit": 1_000,
        "truncated": False,
    }


def test_get_index_summary_shows_the_batch_run_of_the_predictions(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index()

    response = http_get(create_app(index_path=build.index_dir), "/index/summary")
    reads = response.json()["source_reads"]

    assert response.status_code == 200
    assert reads[PREDICTIONS_SOURCE] == RUN_READ
    assert "batch_run_id" not in reads["project4.postgres.drift_validation_rollback"]
    assert "batch_run_id" not in http_get(
        create_app(index_path=build.index_dir), "/index/status"
    ).text


def test_the_pipeline_report_names_the_batch_run_of_the_predictions(tmp_path: Path) -> None:
    driver = tmp_path / "driver" / "psycopg"
    driver.mkdir(parents=True)
    shutil.copyfile(FAKE_DRIVER_FILE, driver / "__init__.py")
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != "PGPASSWORD" and not name.startswith("FAKE_P4_")
    }
    environment["PYTHONPATH"] = os.pathsep.join([str(driver.parent), str(REPO_ROOT / "src")])
    environment.update(SMALL_PROJECT4)

    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_local_pipeline.py",
            "--repo-root",
            str(pipeline_root(tmp_path)),
            "--mode",
            "project4",
            "--stage",
            "extract",
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    report = json.loads(result.stdout)

    assert result.returncode == 0, result.stdout
    assert report["source_reads"][PREDICTIONS_SOURCE] == RUN_READ
    assert "batch_run_id" not in report["source_reads"]["project4.postgres.model_metadata"]


def test_with_no_batch_run_every_place_records_no_rows_and_a_null_run(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch, FAKE_P4_ONLINE_ONLY="1")
    predictions = build.summary_results()[PREDICTIONS_SOURCE]
    build.chunk()
    build.must_index()

    summary = build_index_summary(index_path=build.index_dir)
    response = http_get(create_app(index_path=build.index_dir), "/index/summary")

    assert (predictions["record_count"], predictions["truncated"]) == (0, False)
    assert (predictions["batch_run_id"], predictions["selection_row_count"]) == (None, 0)
    assert predictions["message"].startswith(
        "ML-Pipeline-Anomaly-Detection holds no batch run: read 0 anomalies"
    )
    assert "online predictions are not indexed" in predictions["message"]
    # The read is known and found nothing, so it is recorded, not left as not known.
    assert build.manifest()["source_reads"][PREDICTIONS_SOURCE] == NO_RUN_READ
    assert summary.source_reads[PREDICTIONS_SOURCE].model_dump() == NO_RUN_READ
    assert response.json()["source_reads"][PREDICTIONS_SOURCE] == NO_RUN_READ
    assert not any(
        entry["metadata"]["source_entity"] == "prediction_outputs"
        for entry in map(json.loads, (build.index_dir / "documents.jsonl").read_text().splitlines())
    )


SECOND_RUN_ID = str(UUID(int=8))


def generated_bytes(build: Build) -> dict[str, bytes]:
    """Return every file of the index and of the watermark state."""
    return {
        str(path.relative_to(build.root)): path.read_bytes()
        for directory in (build.index_dir, build.root / "state")
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def assert_refused_as_stale(
    build: Build, result: subprocess.CompletedProcess[str], count: int, run_text: str
) -> None:
    assert result.returncode == 1, result.stdout
    assert f"refusing to index {PREDICTIONS_SOURCE}" in result.stderr
    assert f"the read is of {run_text}" in result.stderr
    assert f"would also hold {count} documents" in result.stderr
    assert "Nothing was changed" in result.stderr
    assert "Build a fresh index in a new directory" in result.stderr


def predictions_in_index(build: Build) -> set[str]:
    return {
        entry["metadata"]["parent_document_id"]
        for entry in map(json.loads, (build.index_dir / "documents.jsonl").read_text().splitlines())
        if entry["metadata"]["source_id"] == PREDICTIONS_SOURCE
    }


def test_a_new_batch_run_on_an_index_holding_the_previous_run_is_refused(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index()
    before = generated_bytes(build)

    build.extract_project4(monkeypatch, FAKE_P4_RUN="2")
    build.chunk()
    result = build.index()

    assert_refused_as_stale(build, result, 3, f"batch run {SECOND_RUN_ID}")
    assert generated_bytes(build) == before


def test_the_same_batch_run_read_again_is_accepted_and_changes_nothing(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index()

    build.extract_project4(monkeypatch)
    build.chunk()
    result = build.index()

    assert result.returncode == 0, result.stderr
    assert "upserted=0" in result.stdout
    assert build.manifest()["source_reads"][PREDICTIONS_SOURCE] == RUN_READ


def test_a_batch_run_read_on_an_index_with_predictions_and_no_source_reads_is_refused(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An index built without the summary: it holds predictions and states no read,
    # as the real index built before SB does.
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index(summary=False)
    assert PREDICTIONS_SOURCE not in build.manifest()["source_reads"]
    before = generated_bytes(build)

    build.extract_project4(monkeypatch, FAKE_P4_RUN="2")
    build.chunk()
    result = build.index()

    assert_refused_as_stale(build, result, 3, f"batch run {SECOND_RUN_ID}")
    assert generated_bytes(build) == before


def test_no_batch_run_while_the_index_holds_predictions_is_refused(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index()
    before = generated_bytes(build)

    build.extract_project4(monkeypatch, FAKE_P4_ONLINE_ONLY="1")
    build.chunk()
    result = build.index()

    assert_refused_as_stale(build, result, 3, "no batch run")
    assert generated_bytes(build) == before


def test_a_user_that_left_the_project1_read_is_not_refused(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_users(13, monkeypatch, slice_limit=20)
    build.chunk()
    build.must_index()

    build.extract_users(10, monkeypatch, slice_limit=20)
    build.chunk()
    result = build.index()

    # Users are not read from a batch run, so the rule does not apply to them.
    assert result.returncode == 0, result.stderr
    assert build.manifest()["source_reads"][USERS_SOURCE]["records_read"] == 10


def test_a_new_batch_run_into_a_fresh_directory_is_accepted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    old = Build(tmp_path / "old")
    old.extract_project4(monkeypatch)
    old.chunk()
    old.must_index()

    fresh = Build(tmp_path / "fresh")
    fresh.extract_project4(monkeypatch, FAKE_P4_RUN="2")
    fresh.chunk()
    fresh.must_index()

    read = fresh.manifest()["source_reads"][PREDICTIONS_SOURCE]
    assert read == {**RUN_READ, "batch_run_id": SECOND_RUN_ID}
    assert len(predictions_in_index(fresh)) == 3
    assert predictions_in_index(fresh).isdisjoint(predictions_in_index(old))


def test_delete_missing_within_its_guard_lets_a_new_batch_run_replace_the_old_one(
    build: Build, monkeypatch: pytest.MonkeyPatch
) -> None:
    build.extract_project4(monkeypatch)
    build.chunk()
    build.must_index()
    old_predictions = predictions_in_index(build)

    build.extract_project4(monkeypatch, FAKE_P4_RUN="2")
    build.chunk()
    result = build.index("--delete-missing")

    # The 3 old predictions are under half of the entries of the three ML-Pipeline-Anomaly-Detection
    # sources in the input, so the guard lets them go, and the index then holds
    # exactly the new run's predictions.
    assert result.returncode == 0, result.stderr
    assert "deleted=3" in result.stdout
    assert predictions_in_index(build).isdisjoint(old_predictions)
    assert len(predictions_in_index(build)) == 3
    assert build.manifest()["source_reads"][PREDICTIONS_SOURCE] == {
        **RUN_READ,
        "batch_run_id": SECOND_RUN_ID,
    }


def test_a_malformed_batch_run_read_in_a_manifest_is_left_out(build: Build) -> None:
    build.extract_sample()
    build.chunk()
    build.must_index()
    manifest_path = build.index_dir / "manifest.json"
    manifest = build.manifest()
    manifest["source_reads"] = {
        SAMPLE_SOURCE: SAMPLE_READ,
        "made.up.good_run": RUN_READ,
        "made.up.null_run": NO_RUN_READ,
        "made.up.only_run_id": {**SAMPLE_READ, "batch_run_id": FAKE_RUN_ID},
        "made.up.null_run_with_rows": {**NO_RUN_READ, "selection_row_count": 2},
        "made.up.short_selection": {**RUN_READ, "selection_row_count": 2},
        "made.up.flag_against_count": {**RUN_READ, "selection_row_count": 9},
        "made.up.number_run_id": {**RUN_READ, "batch_run_id": 7},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", "utf-8")

    summary = build_index_summary(index_path=build.index_dir)

    assert sorted(summary.source_reads) == ["made.up.good_run", "made.up.null_run", SAMPLE_SOURCE]
