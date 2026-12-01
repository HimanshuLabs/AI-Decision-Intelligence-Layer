"""Tests that the Batch-Lakehouse-Marketing-Analytics mart contract matches the reader.

The signatures were read from the live lakehouse as the read-only consumer role
on 2026-12-01. The tests recompute each signature from the column lists in the
code and compare the code with the YAML contract, so a changed, added, removed
or reordered column, or a contract that says something the reader does not do,
fails here.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from project5_ai.sources.project2_marts import (
    CUSTOMER_360_MART,
    CUSTOMER_COLUMNS_NEVER_READ,
    KPI_SUMMARY_SOURCE_ID,
    LAKEHOUSE_MARTS,
    LAKEHOUSE_SCHEMA_VERSION,
    MartSpec,
    compute_mart_signature,
)
from project5_ai.sources.project2_project3_adapter import PROJECT2_READER_ROLE
from project5_ai.sources.project2_reader import CUSTOMER_FIRST_ID, CUSTOMER_LAST_ID
from project5_ai.sources.project2_summaries import SUMMARY_STATEMENTS

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "project2_project3_sources.yaml"

LIVE_MART_FACTS = {
    "mart_campaign_performance": (42, "534bca09ce00ab8ad7383a27c7191228"),
    "mart_product_sales": (30, "3c67e6af455dfa20a831caa9ea715f51"),
    "mart_revenue_daily": (27, "c5d3c2f686e85881b588107fb1752edb"),
    "mart_marketing_funnel": (27, "5fac13337da547dee67341e46cd0982c"),
    "mart_customer_360": (40, "b517cb043d2f8a438c1805922b0d3553"),
}


def load_contract() -> dict[str, Any]:
    return yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))


def marts_source() -> dict[str, Any]:
    matches = [
        source
        for source in load_contract()["sources"]
        if source["source_id"] == "project3.postgres.marts"
    ]
    assert len(matches) == 1
    return matches[0]


def contract_relation(mart: MartSpec) -> dict[str, Any]:
    relations = marts_source()["relations"]
    matches = [item for item in relations if item["relation"] == mart.relation_name]
    assert len(matches) == 1
    return matches[0]


def test_code_and_contract_list_the_same_five_relations_in_order() -> None:
    assert tuple(mart.relation_name for mart in LAKEHOUSE_MARTS) == tuple(LIVE_MART_FACTS)
    assert tuple(item["relation"] for item in marts_source()["relations"]) == tuple(
        LIVE_MART_FACTS
    )


@pytest.mark.parametrize("mart", LAKEHOUSE_MARTS, ids=lambda mart: mart.relation_name)
def test_code_columns_reproduce_the_live_signature(mart: MartSpec) -> None:
    column_count, signature = LIVE_MART_FACTS[mart.relation_name]

    assert mart.column_count == column_count
    assert compute_mart_signature(mart.columns) == mart.signature == signature
    assert mart.schema == "marts"
    assert mart.schema_version == LAKEHOUSE_SCHEMA_VERSION == "project3.marts.v1"


@pytest.mark.parametrize("mart", LAKEHOUSE_MARTS, ids=lambda mart: mart.relation_name)
def test_contract_relation_says_what_the_reader_does(mart: MartSpec) -> None:
    relation = contract_relation(mart)

    assert relation["column_count"] == mart.column_count
    assert relation["column_signature_md5"] == mart.signature
    assert relation["domain_tag"] == mart.domain_tag
    assert relation["read_column_count"] == len(mart.read_columns)
    if not mart.read_columns:
        assert relation["read"] == "summaries_only"
        assert relation["record_source_id"] is None
    elif mart is CUSTOMER_360_MART:
        assert relation["read"] == "rows_slice"
        assert relation["record_source_id"] == mart.source_id
        assert relation["slice"] == f"customer ids {CUSTOMER_FIRST_ID} to {CUSTOMER_LAST_ID}"
    else:
        assert relation["read"] == "rows"
        assert relation["record_source_id"] == mart.source_id


def test_contract_lists_the_customer_columns_that_are_never_read() -> None:
    listed = contract_relation(CUSTOMER_360_MART)["columns_never_read"]

    assert set(listed) == set(CUSTOMER_COLUMNS_NEVER_READ)
    assert len(listed) == len(CUSTOMER_COLUMNS_NEVER_READ)


def test_contract_names_the_reader_role_the_summaries_and_the_schema() -> None:
    contract = load_contract()
    source = marts_source()

    assert source["reader_role"] == PROJECT2_READER_ROLE == "p2_reader"
    assert source["summary_record_source_id"] == KPI_SUMMARY_SOURCE_ID
    assert contract["mart_contract"]["schema"] == "marts"
    assert contract["mart_contract"]["schema_version"] == LAKEHOUSE_SCHEMA_VERSION
    assert f"the {len(SUMMARY_STATEMENTS)} fixed statements" in " ".join(
        contract["verification"]["what_was_verified"]
    )
