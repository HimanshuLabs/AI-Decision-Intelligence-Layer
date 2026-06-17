"""Tests for Project 1-4 source inventory contracts."""

from pathlib import Path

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


def test_contracts_do_not_claim_runtime_availability() -> None:
    for relative_path in EXPECTED_CONTRACT_FILES:
        text = _read_contract(relative_path)

        assert "contract_status: planned" in text
        assert "runtime_availability: unverified" in text
        assert "availability: unverified" in text
        assert "status: optional" in text
        assert "unavailable" in text
        assert "not fabricated" in text
        assert "No RAG indexing." in text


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
