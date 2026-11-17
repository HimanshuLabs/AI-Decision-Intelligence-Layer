"""Tests for Project 1-4 source inventory contracts."""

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


@pytest.mark.parametrize(
    "relative_path",
    ("contracts/project1_sources.yaml", "contracts/project2_project3_sources.yaml"),
)
def test_project1_and_project2_contracts_stay_planned_and_unverified(
    relative_path: str,
) -> None:
    text = _read_contract(relative_path)
    contract = yaml.safe_load(text)

    assert contract["contract_status"] == "planned"
    assert {source["availability"] for source in contract["sources"]} == {"unverified"}
    assert all(source["ingestion_mode"].startswith("planned_") for source in contract["sources"])
    assert "verification" not in contract
    assert "verified_on" not in text


def test_project2_contract_still_states_that_nothing_is_indexed() -> None:
    assert "No RAG indexing." in _read_contract("contracts/project2_project3_sources.yaml")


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
