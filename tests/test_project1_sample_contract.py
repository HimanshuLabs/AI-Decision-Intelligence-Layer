"""The committed sample source is recorded in the project1 contract as a sample."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from project5_ai.sources.project1_adapter import build_project1_source_adapters

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "project1_sources.yaml"
SAMPLE_SOURCE_ID = "project1.files.events_sample"
REQUIRED_METADATA = [
    "source_project",
    "source_system",
    "source_entity",
    "source_record_id",
    "event_timestamp",
    "ingestion_timestamp",
    "schema_version",
    "document_hash",
    "embedding_model_version",
    "pipeline_run_id",
    "domain_tag",
]


def load_contract() -> dict[str, Any]:
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def sample_entry() -> dict[str, Any]:
    entries = load_contract()["sample_sources"]
    assert [entry["source_id"] for entry in entries] == [SAMPLE_SOURCE_ID]
    return entries[0]


def test_the_sample_entry_is_the_source_the_adapter_reads() -> None:
    entry = sample_entry()
    adapter = build_project1_source_adapters(repo_root=REPO_ROOT).events_sample

    assert (
        entry["source_id"],
        entry["source_system"],
        entry["source_entity"],
        entry["domain_tag"],
        entry["schema_version"],
    ) == (
        adapter.source_id,
        adapter.source_system,
        adapter.source_entity,
        adapter.domain_tag,
        adapter.schema_version,
    )
    assert REPO_ROOT / entry["path"] == Path(adapter.path)
    assert (entry["status"], entry["availability"]) == ("sample", "committed_sample")


def test_the_record_count_is_the_number_of_records_in_the_committed_file() -> None:
    entry = sample_entry()
    lines = (REPO_ROOT / entry["path"]).read_text(encoding="utf-8").splitlines()

    assert entry["record_count"] == len([line for line in lines if line.strip()]) == 2


def test_the_sample_is_neither_a_listed_source_nor_in_the_verified_scope() -> None:
    contract = load_contract()

    assert SAMPLE_SOURCE_ID not in [item["source_id"] for item in contract["sources"]]
    assert SAMPLE_SOURCE_ID not in contract["verification"]["scope"]
    assert "project1.api.features" in contract["verification"]["scope"]


def test_the_sample_entry_lists_the_required_metadata() -> None:
    assert sample_entry()["required_metadata"] == REQUIRED_METADATA
