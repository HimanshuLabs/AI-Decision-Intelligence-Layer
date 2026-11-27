"""One check of a source read for the index builder, GET /index/summary and the run report.

checked_source_read decides which source reads the index builder writes. The
API (_source_reads, behind GET /index/summary and the read-limit sentence) and
the report of a pipeline run use the same function, so all three give the same
verdict on every entry. The table below holds the reads the other tests use and
the edge cases where the three earlier copies differed.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from project5_ai.api.schemas import IndexBatchRunSourceRead, IndexSourceRead
from project5_ai.api.source_reads import _source_reads
from project5_ai.indexing import source_reads as shared

REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "4b6f8c1e-0000-4000-8000-000000000001"


def load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"{name}_for_source_read_check_tests", REPO_ROOT / "scripts" / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


BUILDER = load_script("incremental_index")
RUNNER = load_script("run_local_pipeline")

ACCEPTED: dict[str, dict[str, Any]] = {
    "sample_read": {"records_read": 2, "slice_limit": None, "truncated": False},
    "run_read": {
        "records_read": 3,
        "slice_limit": 2000,
        "truncated": False,
        "batch_run_id": RUN_ID,
        "selection_row_count": 3,
    },
    "no_run_read": {
        "records_read": 0,
        "slice_limit": 2000,
        "truncated": False,
        "batch_run_id": None,
        "selection_row_count": 0,
    },
    "cut_read": {"records_read": 10, "slice_limit": 10, "truncated": True},
    "full_read": {"records_read": 10, "slice_limit": 10, "truncated": False},
    "cut_run_read": {
        "records_read": 2000,
        "slice_limit": 2000,
        "truncated": True,
        "batch_run_id": RUN_ID,
        "selection_row_count": 59255,
    },
}

REFUSED: dict[str, Any] = {
    "no_flag": {"records_read": 4, "slice_limit": 4},
    "text_flag": {"records_read": 4, "slice_limit": 4, "truncated": "false"},
    "extra_key": {"records_read": 4, "slice_limit": 4, "truncated": True, "x": 1},
    "negative_count": {"records_read": -1, "slice_limit": None, "truncated": False},
    "text_count": {
        "records_read": "2000",
        "slice_limit": 2000,
        "truncated": True,
        "batch_run_id": "r",
        "selection_row_count": 59255,
    },
    "selection_below_records": {
        "records_read": 2000,
        "slice_limit": 2000,
        "truncated": True,
        "batch_run_id": "r",
        "selection_row_count": 10,
    },
    "truncated_without_limit": {"records_read": 5, "slice_limit": None, "truncated": True},
    "bool_count": {"records_read": True, "slice_limit": None, "truncated": False},
    "limit_zero": {"records_read": 0, "slice_limit": 0, "truncated": False},
    "float_count": {"records_read": 2.0, "slice_limit": None, "truncated": False},
    "blank_run_id": {
        "records_read": 1,
        "slice_limit": 5,
        "truncated": False,
        "batch_run_id": " ",
        "selection_row_count": 1,
    },
    "no_run_with_selection": {
        "records_read": 0,
        "slice_limit": 5,
        "truncated": False,
        "batch_run_id": None,
        "selection_row_count": 1,
    },
    "one_run_field_only": {
        "records_read": 1,
        "slice_limit": 5,
        "truncated": False,
        "batch_run_id": "r",
    },
    "truncated_flag_against_selection": {
        "records_read": 5,
        "slice_limit": 5,
        "truncated": False,
        "batch_run_id": "r",
        "selection_row_count": 9,
    },
    "not_a_dict": [1, 2],
}


def summary_item(source_id: str, entry: Any) -> Any:
    """Return an extraction-summary item that records the read entry."""
    if not isinstance(entry, dict):
        return entry
    item: dict[str, Any] = {"status": "success", "source_id": source_id}
    for key, value in entry.items():
        item["record_count" if key == "records_read" else key] = value
    return item


def write_summary(path: Path, items: list[Any]) -> Path:
    path.write_text(json.dumps({"results": items}), encoding="utf-8")
    return path


def test_the_builder_uses_the_shared_check() -> None:
    assert BUILDER.checked_source_read is shared.checked_source_read
    assert BUILDER.RUN_READ_FIELDS is shared.RUN_READ_FIELDS
    assert RUNNER.checked_source_read is shared.checked_source_read


@pytest.mark.parametrize("name", sorted(ACCEPTED))
def test_a_well_formed_read_is_accepted_with_exactly_its_fields(name: str) -> None:
    entry = ACCEPTED[name]

    assert shared.checked_source_read(entry) == entry


@pytest.mark.parametrize("name", sorted(REFUSED))
def test_a_malformed_read_is_refused(name: str) -> None:
    assert shared.checked_source_read(REFUSED[name]) is None


@pytest.mark.parametrize("name", sorted({**ACCEPTED, **REFUSED}))
def test_the_api_gives_the_same_verdict_as_the_builder(name: str) -> None:
    entry = {**ACCEPTED, **REFUSED}[name]
    reads = _source_reads({"source.under.test": entry})

    if shared.checked_source_read(entry) is None:
        assert reads == {}
    else:
        assert reads["source.under.test"].model_dump() == entry


def test_the_api_refuses_a_truncated_read_without_a_slice_limit() -> None:
    entry = {"records_read": 5, "slice_limit": None, "truncated": True}

    assert _source_reads({"source.under.test": entry}) == {}


def test_the_api_types_a_batch_run_read_and_a_plain_read() -> None:
    reads = _source_reads(
        {"plain": ACCEPTED["cut_read"], "run": ACCEPTED["cut_run_read"], 7: ACCEPTED["cut_read"]}
    )

    assert sorted(reads) == ["plain", "run"]
    assert type(reads["plain"]) is IndexSourceRead
    assert type(reads["run"]) is IndexBatchRunSourceRead


@pytest.mark.parametrize("name", sorted({**ACCEPTED, **REFUSED}))
def test_the_run_report_gives_the_same_verdict_as_the_builder(
    name: str, tmp_path: Path
) -> None:
    entry = {**ACCEPTED, **REFUSED}[name]
    path = write_summary(tmp_path / "summary.json", [summary_item("source.under.test", entry)])

    try:
        builder_reads = BUILDER.load_source_reads(path)
    except ValueError:
        builder_reads = {}

    assert RUNNER.read_source_reads(path) == builder_reads


def test_the_run_report_leaves_out_a_malformed_item_and_keeps_the_others(
    tmp_path: Path,
) -> None:
    path = write_summary(
        tmp_path / "summary.json",
        [
            summary_item("good.sample", ACCEPTED["sample_read"]),
            summary_item("good.run", ACCEPTED["cut_run_read"]),
            summary_item("bad.no_limit", REFUSED["truncated_without_limit"]),
            summary_item("bad.text_count", REFUSED["text_count"]),
            {**summary_item("bad.empty_id", ACCEPTED["sample_read"]), "source_id": ""},
            {**summary_item("failed.source", ACCEPTED["sample_read"]), "status": "failed"},
        ],
    )

    assert RUNNER.read_source_reads(path) == {
        "good.sample": ACCEPTED["sample_read"],
        "good.run": ACCEPTED["cut_run_read"],
    }


def test_the_run_report_takes_only_the_read_fields_of_an_item(tmp_path: Path) -> None:
    item = {**summary_item("good.sample", ACCEPTED["sample_read"]), "duration_ms": 3.5}
    path = write_summary(tmp_path / "summary.json", [item])

    assert RUNNER.read_source_reads(path) == {"good.sample": ACCEPTED["sample_read"]}
