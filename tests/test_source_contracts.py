"""Tests for the upstream source inventory contracts."""

import re
from pathlib import Path

import pytest
import yaml

from project5_ai.sources.inventory import (
    CONTRACT_FILES as INVENTORY_CONTRACT_FILES,
)
from project5_ai.sources.inventory import (
    SOURCE_PROJECTS,
    expected_contract_paths,
    missing_contract_paths,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_CONTRACT_FILES = (
    "contracts/project1_sources.yaml",
    "contracts/project2_project3_sources.yaml",
    "contracts/project4_sources.yaml",
)

COMMON_REQUIRED_METADATA = (
    "source_project",
    "source_system",
    "source_entity",
    "source_record_id",
    "ingestion_timestamp",
    "schema_version",
    "document_hash",
    "embedding_model_version",
    "pipeline_run_id",
    "domain_tag",
)


def _read_contract(relative_path: str) -> str:
    return (REPO_ROOT / relative_path).read_text(encoding="utf-8")


def test_expected_source_contract_files_exist() -> None:
    for relative_path in EXPECTED_CONTRACT_FILES:
        assert (REPO_ROOT / relative_path).is_file()


def test_inventory_contract_paths_match_expected_files() -> None:
    relative_paths = tuple(
        path.relative_to(REPO_ROOT).as_posix()
        for path in expected_contract_paths(REPO_ROOT)
    )

    assert INVENTORY_CONTRACT_FILES == EXPECTED_CONTRACT_FILES
    assert relative_paths == EXPECTED_CONTRACT_FILES
    assert missing_contract_paths(REPO_ROOT) == ()


def test_source_projects_are_explicit() -> None:
    assert SOURCE_PROJECTS == (
        "project1",
        "project2",
        "project3",
        "project4",
    )


@pytest.mark.parametrize("relative_path", EXPECTED_CONTRACT_FILES)
def test_no_contract_claims_that_a_source_is_running_now(relative_path: str) -> None:
    contract = yaml.safe_load(_read_contract(relative_path))

    assert contract["runtime_availability"] == "unverified"
    assert {source["status"] for source in contract["sources"]} == {"optional"}


@pytest.mark.parametrize("relative_path", EXPECTED_CONTRACT_FILES)
def test_every_contract_states_the_no_fabrication_policy(relative_path: str) -> None:
    contract = yaml.safe_load(_read_contract(relative_path))
    policy = contract["availability_policy"]

    assert "must be marked unavailable" in policy
    assert "not fabricated" in policy


PROJECT2_MARTS_SOURCE_ID = "project3.postgres.marts"


def test_project2_contract_verifies_the_marts_and_nothing_else() -> None:
    contract = yaml.safe_load(_read_contract("contracts/project2_project3_sources.yaml"))
    sources = {source["source_id"]: source for source in contract["sources"]}
    marts = sources.pop(PROJECT2_MARTS_SOURCE_ID)

    assert contract["contract_status"] == "marts_verified"
    assert marts["availability"] == "verified"
    assert marts["verified_on"] == contract["verification"]["verified_on"] == "2026-12-01"
    assert marts["ingestion_mode"] == "snapshot_on_request"
    assert marts["reader_role"] == contract["verification"]["verified_as"] == "p2_reader"
    assert contract["verification"]["scope"].startswith("Five relations of schema marts")
    assert len(sources) == 4
    for source in sources.values():
        assert source["availability"] == "unverified"
        assert source["ingestion_mode"].startswith("planned_")
        assert "verified_on" not in source


def test_project2_contract_states_what_is_indexed_and_what_is_not() -> None:
    contract = yaml.safe_load(_read_contract("contracts/project2_project3_sources.yaml"))
    notes = contract["checkpoint_notes"]

    assert "No RAG indexing." not in _read_contract("contracts/project2_project3_sources.yaml")
    assert any("--mode lakehouse" in note for note in notes["implemented_now"])
    assert any(
        "warehouse schema" in note and "dbt" in note and "Power BI" in note
        for note in notes["not_implemented_now"]
    )


def test_contracts_include_rag_metadata_and_source_ids() -> None:
    for relative_path in EXPECTED_CONTRACT_FILES:
        text = _read_contract(relative_path)

        assert "source_id:" in text
        assert "required_metadata:" in text
        assert "validation:" in text
        assert "implemented_now:" in text
        assert "not_implemented_now:" in text

        for metadata_field in COMMON_REQUIRED_METADATA:
            assert f"- {metadata_field}" in text


PROJECT1_CONTRACT = "contracts/project1_sources.yaml"
PROJECT2_PROJECT3_CONTRACT = "contracts/project2_project3_sources.yaml"


@pytest.mark.parametrize(
    "relative_path",
    (PROJECT1_CONTRACT, PROJECT2_PROJECT3_CONTRACT),
)
def test_project1_and_project2_contracts_use_loopback_ip_not_localhost(
    relative_path: str,
) -> None:
    text = _read_contract(relative_path)
    hosts = re.findall(
        r"^\s*(?:expected_host|postgres_host):\s*(\S+)\s*$",
        text,
        flags=re.MULTILINE,
    )

    assert "localhost" not in text
    assert hosts
    assert set(hosts) == {"127.0.0.1"}


@pytest.mark.parametrize(
    "relative_path",
    (PROJECT1_CONTRACT, PROJECT2_PROJECT3_CONTRACT),
)
def test_contract_path_hints_live_under_the_repository_hint(
    relative_path: str,
) -> None:
    text = _read_contract(relative_path)
    repository_hints = re.findall(
        r'^\s*repository_hint:\s*"([^"]+)"\s*$',
        text,
        flags=re.MULTILINE,
    )
    path_hints = re.findall(
        r'^\s*expected_path_hint:\s*"([^"]+)"\s*$',
        text,
        flags=re.MULTILINE,
    )

    assert len(repository_hints) == 1
    assert path_hints
    assert all(hint.startswith(f"{repository_hints[0]}/") for hint in path_hints)


def test_project2_contract_lists_only_schemas_readable_by_the_reader_role() -> None:
    text = _read_contract(PROJECT2_PROJECT3_CONTRACT)
    schemas = re.findall(r"^\s*expected_schema:\s*(\S+)\s*$", text, flags=re.MULTILINE)

    assert "project3.postgres.staging" not in text
    assert "staging" not in text
    assert schemas == ["warehouse", "marts"]
    assert len(re.findall(r"^\s*- source_id:", text, flags=re.MULTILINE)) == 5


def test_project2_contract_points_dbt_artifacts_at_dbt_target() -> None:
    text = _read_contract(PROJECT2_PROJECT3_CONTRACT)

    assert text.count("/dbt/target") == 1
    assert not re.search(r'Analytics/target"', text)
