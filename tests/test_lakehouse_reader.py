"""The Batch-Lakehouse-Marketing-Analytics reader, its summary statements and its records.

The reader runs against tests/fake_lakehouse_driver.py, a stand-in driver that
holds a small lakehouse in SQLite and runs the exact text of every statement.
So the figures asserted here are the result of the real SQL on known rows. No
socket and no file of the lakehouse is opened.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import sqlite3
import subprocess
import sys
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from project5_ai.api.named_ids import named_ids_not_in_records
from project5_ai.chunking.chunker import WordChunkingConfig
from project5_ai.documents.generator import build_document_id
from project5_ai.documents.lakehouse_templates import MAX_RECORD_WORDS
from project5_ai.documents.templates import render_source_record_text
from project5_ai.serialization import json_default
from project5_ai.sources.base import ExtractedSourceRecord
from project5_ai.sources.postgres_adapter import PostgresConnectionConfig
from project5_ai.sources.project2_marts import (
    CAMPAIGN_PERFORMANCE_MART,
    CAMPAIGN_WEB_ACTIVITY_COLUMNS,
    CUSTOMER_360_MART,
    CUSTOMER_COLUMNS_NEVER_READ,
    CUSTOMER_COLUMNS_ONLY_IN_TOTALS,
    CUSTOMER_WEB_ACTIVITY_COLUMNS,
    KPI_SUMMARY_SOURCE_ID,
    LAKEHOUSE_MARTS,
    LAKEHOUSE_ROW_MARTS,
    MARKETING_FUNNEL_MART,
    PRODUCT_SALES_MART,
    PRODUCT_WEB_ACTIVITY_COLUMNS,
    REVENUE_DAILY_MART,
    compute_mart_signature,
)
from project5_ai.sources.project2_project3_adapter import (
    default_project2_project3_postgres_config,
)
from project5_ai.sources.project2_reader import (
    CUSTOMER_SLICE_LIMIT,
    LakehouseContractDriftError,
    LakehouseMartReader,
    LakehouseRead,
    LakehouseReaderError,
    LakehouseReadSettings,
    build_select_statement,
    customer_slice_ids,
)
from project5_ai.sources.project2_records import build_lakehouse_records
from project5_ai.sources.project2_summaries import SUMMARY_STATEMENTS
from project5_ai.sources.project4_reader import FORBIDDEN_ENVIRONMENT_VARIABLE

REPO_ROOT = Path(__file__).resolve().parents[1]
FAKE_DRIVER_PATH = REPO_ROOT / "tests" / "fake_lakehouse_driver.py"

pytestmark = pytest.mark.skipif(
    sqlite3.sqlite_version_info < (3, 35),
    reason="the stand-in lakehouse needs SQLite 3.35 or newer to run the statements",
)


def load_fake_driver() -> Any:
    spec = importlib.util.spec_from_file_location(
        "fake_lakehouse_driver_for_tests", FAKE_DRIVER_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FAKE = load_fake_driver()


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FORBIDDEN_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.delenv("FAKE_LH_FAIL", raising=False)


def connection_factory(config: PostgresConnectionConfig, settings: LakehouseReadSettings) -> Any:
    """Open the stand-in as the real connect function leaves a connection."""
    connection = FAKE.connect(user=config.username)
    connection.read_only = True
    connection.isolation_level = FAKE.IsolationLevel.REPEATABLE_READ
    return connection


def reader(**settings: int) -> LakehouseMartReader:
    return LakehouseMartReader(
        config=default_project2_project3_postgres_config(),
        settings=LakehouseReadSettings(**settings),
        connection_factory=connection_factory,
    )


@pytest.fixture
def read() -> LakehouseRead:
    return reader().read_all()


def record_as_mapping(record: ExtractedSourceRecord) -> dict[str, Any]:
    return {
        "source_project": record.source_project,
        "source_system": record.source_system,
        "source_entity": record.source_entity,
        "source_record_id": record.source_record_id,
        "domain_tag": record.domain_tag,
        "payload": record.payload,
        "text": record.text,
    }


def all_records(read: LakehouseRead) -> list[ExtractedSourceRecord]:
    return [record for records in build_lakehouse_records(read).values() for record in records]


def summary_text(read: LakehouseRead, record_id: str) -> str:
    records = build_lakehouse_records(read)[KPI_SUMMARY_SOURCE_ID]
    record = next(item for item in records if item.source_record_id == record_id)
    return render_source_record_text(record_as_mapping(record))


def test_every_recorded_signature_is_the_signature_of_the_recorded_columns() -> None:
    assert len(LAKEHOUSE_MARTS) == 5
    for mart in LAKEHOUSE_MARTS:
        assert compute_mart_signature(mart.columns) == mart.signature, mart.relation_name


def test_the_never_read_customer_columns_are_exactly_the_ones_left_out() -> None:
    left_out = set(CUSTOMER_360_MART.column_names) - set(CUSTOMER_360_MART.read_columns)

    assert left_out == (
        set(CUSTOMER_COLUMNS_NEVER_READ)
        | set(CUSTOMER_COLUMNS_ONLY_IN_TOTALS)
        | set(CUSTOMER_WEB_ACTIVITY_COLUMNS)
    )
    assert len(CUSTOMER_WEB_ACTIVITY_COLUMNS) == 7
    assert {"customer_name", "email", "home_city", "age", "gender"} <= left_out
    assert CUSTOMER_COLUMNS_ONLY_IN_TOTALS == {"membership_tier"}


def test_a_customer_record_holds_no_membership_tier_but_the_totals_count_by_tier(
    read: LakehouseRead,
) -> None:
    customers = build_lakehouse_records(read)[CUSTOMER_360_MART.source_id]

    assert '"membership_tier"' not in build_select_statement(CUSTOMER_360_MART)
    for record in customers:
        assert "membership_tier" not in record.payload
        assert not CUSTOMER_WEB_ACTIVITY_COLUMNS & set(record.payload)
        text = render_source_record_text(record_as_mapping(record))
        assert "Gold" not in text and "Silver" not in text and "Bronze" not in text
    assert "Gold: 3 customers" in summary_text(read, "customers_by_tier")


def test_no_statement_names_a_personal_column_of_a_customer() -> None:
    statements = [build_select_statement(mart) for mart in LAKEHOUSE_ROW_MARTS]
    statements += [statement.sql for statement in SUMMARY_STATEMENTS]

    for statement in statements:
        for name in CUSTOMER_COLUMNS_NEVER_READ:
            assert f'"{name}"' not in statement, name


def test_the_funnel_mart_is_never_read_row_by_row() -> None:
    assert MARKETING_FUNNEL_MART not in LAKEHOUSE_ROW_MARTS
    with pytest.raises(LakehouseReaderError):
        build_select_statement(MARKETING_FUNNEL_MART)


def test_the_customer_slice_is_the_fixed_id_range() -> None:
    ids = customer_slice_ids()

    assert (ids[0], ids[-1], len(ids)) == ("5", "1054", CUSTOMER_SLICE_LIMIT)
    assert CUSTOMER_SLICE_LIMIT == 1050
    assert all(customer_id.isdigit() for customer_id in ids)


def test_a_read_takes_the_small_marts_whole_and_a_slice_of_the_customers(
    read: LakehouseRead,
) -> None:
    campaigns = read.marts[CAMPAIGN_PERFORMANCE_MART.relation_name]
    customers = read.marts[CUSTOMER_360_MART.relation_name]

    assert read.as_of == FAKE.LAST_DAY == date(2026, 3, 2)
    assert (campaigns.selected_row_count, campaigns.total_row_count) == (8, 8)
    assert campaigns.slice_limit is None and campaigns.truncated is False
    assert read.marts[PRODUCT_SALES_MART.relation_name].selected_row_count == 7
    assert read.marts[REVENUE_DAILY_MART.relation_name].selected_row_count == FAKE.DAY_COUNT
    assert [row["customer_id"] for row in customers.rows] == ["1054", "5", "6", "7"]
    assert customers.total_row_count == 9
    assert customers.slice_limit == CUSTOMER_SLICE_LIMIT and customers.truncated is True
    assert set(read.summaries) == {statement.name for statement in SUMMARY_STATEMENTS}


def test_campaign_totals_cover_named_campaigns_and_state_the_rest_apart(
    read: LakehouseRead,
) -> None:
    (totals,) = read.summaries["campaign_totals"]

    assert totals["campaign_count"] == 6
    assert totals["campaign_with_spend_count"] == 5
    assert totals["total_spend"] == Decimal("1600")
    assert totals["attributed_revenue"] == Decimal("4150")
    # 4150 / 1600, from the sums; the average of the campaigns' rates would be 2.8.
    assert totals["roas"] == Decimal("2.5938")
    assert totals["click_through_rate_pct"] == Decimal("4.83")
    assert totals["no_campaign_revenue"] == Decimal("9000")
    assert totals["invalid_reference_revenue"] == Decimal("300")
    assert totals["invalid_reference_spend"] == Decimal("50")
    assert totals["all_rows_revenue"] == Decimal("13450")


def test_rankings_hold_named_campaigns_only_in_a_fixed_order(read: LakehouseRead) -> None:
    by_revenue = [row["campaign_id"] for row in read.summaries["campaigns_top_revenue"]]
    by_roas = [row["campaign_id"] for row in read.summaries["campaigns_top_roas"]]
    lowest_roas = [row["campaign_id"] for row in read.summaries["campaigns_lowest_roas"]]
    by_clicks = [row["campaign_id"] for row in read.summaries["campaigns_top_clicks"]]

    # The row of orders with no campaign has the most revenue of all and is never ranked.
    assert by_revenue == ["10", "11", "13", "12", "15"]
    # 11 and 13 both have a rate of 5; the id decides. 14 has no spend and is left out.
    assert by_roas == ["11", "13", "10", "12", "15"]
    assert lowest_roas == ["12", "15", "10", "11", "13"]
    assert by_clicks == ["10", "11", "12", "13", "15"]
    for name in ("campaigns_top_revenue", "campaigns_top_roas", "campaigns_top_clicks"):
        assert not {"UNKNOWN", "INVALID"} & {row["campaign_id"] for row in read.summaries[name]}


def test_channel_totals_come_from_sums_and_are_ordered_by_revenue(read: LakehouseRead) -> None:
    channels = read.summaries["campaign_channels"]

    assert [row["channel"] for row in channels] == ["facebook", "google", "email", "affiliate"]
    facebook = channels[0]
    assert (facebook["campaign_count"], facebook["total_spend"]) == (2, Decimal("1200"))
    assert facebook["roas"] == Decimal("2.1667")
    email = channels[2]
    # One e-mail campaign has no spend; the channel rate is still revenue over spend.
    assert (email["campaign_count"], email["roas"]) == (2, Decimal("5"))


def test_revenue_months_know_which_month_is_only_partly_covered(read: LakehouseRead) -> None:
    months = read.summaries["revenue_months"]
    (totals,) = read.summaries["revenue_totals"]

    assert [(row["month_number"], row["day_count"]) for row in months] == [(1, 2), (2, 28), (3, 2)]
    assert sum(row["order_count"] for row in months) == totals["order_count"] == 816
    assert totals["average_order_value"] == Decimal("100")
    assert "covers only part of this month" in summary_text(read, "revenue_month_2026_01")
    assert "covers only part of this month" not in summary_text(read, "revenue_month_2026_02")
    assert "covers only part of this month" in summary_text(read, "revenue_month_2026_03")
    best = read.summaries["revenue_best_days"]
    assert best[0]["revenue_date"] == FAKE.LAST_DAY and len(best) == 5


def test_funnel_and_product_and_customer_summaries(read: LakehouseRead) -> None:
    funnel_rows = read.summaries["funnel_summary"]
    (funnel,) = [row for row in funnel_rows if row["grouping_name"] == "all_channels"]
    channels = [row for row in funnel_rows if row["grouping_name"] == "channel"]
    assert funnel_rows[0] is funnel and funnel["channel_name"] is None
    assert (funnel["session_count"], funnel["purchase_session_count"]) == (800, 90)
    assert funnel["funnel_conversion_rate_pct"] == Decimal("11.25")
    assert (funnel["first_date"], funnel["last_date"]) == (date(2026, 1, 30), date(2026, 2, 3))
    google = next(row for row in channels if row["channel_name"] == "google")
    assert google["funnel_conversion_rate_pct"] == Decimal("25")
    assert [row["channel_name"] for row in channels] == [
        "facebook",
        "organic",
        "google",
        "email",
        "unknown_channel",
    ]

    categories = read.summaries["product_categories"]
    assert [row["category"] for row in categories] == ["Footwear", "Outerwear", "Home"]
    assert categories[0]["revenue_share_pct"] == Decimal("59.02")
    assert [row["product_id"] for row in read.summaries["products_top_revenue"]] == [
        "103",
        "101",
        "102",
        "104",
        "105",
    ]

    groups = read.summaries["customer_groups"]
    (everyone,) = [row for row in groups if row["grouping_name"] == "all_customers"]
    # Every named customer of the mart, not only the slice; the placeholder rows are left out.
    assert (everyone["customer_count"], everyone["purchasing_customer_count"]) == (7, 6)
    assert everyone["lifetime_value"] == Decimal("2500")
    assert everyone["average_lifetime_value"] == Decimal("357.14")
    tiers = {row["group_value"]: row for row in groups if row["grouping_name"] == "tier"}
    assert set(tiers) == {"Bronze", "Gold", "Silver"}
    assert tiers["Gold"]["customer_count"] == 3


def test_records_have_unique_ids_and_no_personal_value(read: LakehouseRead) -> None:
    records = all_records(read)
    by_source = {key: len(value) for key, value in build_lakehouse_records(read).items()}

    assert by_source == {
        "project3.postgres.marts.campaign_performance": 8,
        "project3.postgres.marts.product_sales": 7,
        "project3.postgres.marts.revenue_daily": 32,
        "project3.postgres.marts.customer_360": 4,
        "project3.postgres.marts.kpi_summary": 36,
    }
    document_ids = {build_document_id(record.to_source_metadata()) for record in records}
    assert len(document_ids) == len(records)
    for record in records:
        written = json.dumps(record_as_mapping(record), default=json_default)
        assert FAKE.LEAK_MARKER not in written
        assert FAKE.LEAK_MARKER not in render_source_record_text(record_as_mapping(record))
        assert record.source_project == "project3"
        assert record.event_timestamp is not None


def test_the_text_is_the_same_after_a_round_trip_through_the_extract_file(
    read: LakehouseRead,
) -> None:
    for record in all_records(read):
        mapping = record_as_mapping(record)
        again = json.loads(json.dumps(mapping, default=json_default))

        assert render_source_record_text(again) == render_source_record_text(mapping)
        assert "Payload:" not in render_source_record_text(mapping)


def test_a_named_member_can_be_found_by_the_named_id_check(read: LakehouseRead) -> None:
    texts = [render_source_record_text(record_as_mapping(record)) for record in all_records(read)]
    row_texts = [text for text in texts if "KPI summary" not in text]

    assert named_ids_not_in_records("What is the ROAS of campaign 11?", row_texts) == []
    assert named_ids_not_in_records("How many units of product 103 were sold?", row_texts) == []
    assert named_ids_not_in_records("What is the lifetime value of customer 5?", row_texts) == []
    # Customer 4 is in the mart but outside the slice, so no record holds it.
    assert named_ids_not_in_records("What did customer 4 spend?", row_texts) == ["customer 4"]


def test_a_placeholder_row_says_what_it_is_and_names_no_entity(read: LakehouseRead) -> None:
    records = build_lakehouse_records(read)[CAMPAIGN_PERFORMANCE_MART.source_id]
    texts = {r.source_record_id: render_source_record_text(record_as_mapping(r)) for r in records}

    assert "This row is not a campaign:" in texts["UNKNOWN"]
    assert "carries no campaign" in texts["UNKNOWN"]
    assert "is not in the campaign list" in texts["INVALID"]
    assert "Campaign id:" not in texts["UNKNOWN"] and "Campaign id:" not in texts["INVALID"]
    assert "Campaign id: 10." in texts["10"]
    assert "Entity" not in texts["10"]
    assert "Return on ad spend (ROAS): not defined (no ad spend)." in texts["14"]
    assert "Return on ad spend (ROAS): 3" in texts["10"]


def test_the_totals_and_the_attribution_records_state_both_revenues(read: LakehouseRead) -> None:
    totals = summary_text(read, "campaign_totals")
    attribution = summary_text(read, "campaign_attribution")

    assert "Overall return on ad spend (ROAS): 2.5938." in totals
    assert "Total ad spend: INR 1600" in totals
    assert "Named campaigns only:" in totals
    assert "As of date: 2026-03-02." in totals
    assert "Total revenue of all orders: INR 13450" in attribution
    assert "Revenue through named campaigns: INR 4150" in attribution
    assert "Revenue of orders with no campaign: INR 9000" in attribution
    assert "Revenue of orders with an unknown campaign id: INR 300" in attribution


def test_another_role_is_refused_before_any_connection() -> None:
    opened: list[str] = []

    def factory(config: PostgresConnectionConfig, settings: LakehouseReadSettings) -> Any:
        opened.append("opened")
        return connection_factory(config, settings)

    owner = PostgresConnectionConfig(
        host="127.0.0.1", port=5434, database="marketing_analytics", username="project2"
    )
    with pytest.raises(LakehouseReaderError, match="read-only consumer role"):
        LakehouseMartReader(config=owner, connection_factory=factory).read_all()
    assert opened == []


def test_the_password_variable_is_refused_whatever_it_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(FORBIDDEN_ENVIRONMENT_VARIABLE, FAKE.CREDENTIAL_MARKER)

    with pytest.raises(LakehouseReaderError) as caught:
        reader().read_all()
    assert FAKE.CREDENTIAL_MARKER not in str(caught.value)
    assert "pgpass" in str(caught.value)


def test_a_session_that_is_not_read_only_is_refused() -> None:
    def factory(config: PostgresConnectionConfig, settings: LakehouseReadSettings) -> Any:
        connection = connection_factory(config, settings)
        connection.read_only = False
        return connection

    with pytest.raises(LakehouseReaderError, match="not read-only"):
        LakehouseMartReader(
            config=default_project2_project3_postgres_config(), connection_factory=factory
        ).read_all()


def test_a_drifted_mart_stops_the_whole_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LH_FAIL", "drift")

    with pytest.raises(LakehouseContractDriftError, match="marts.mart_customer_360"):
        reader().read_all()


def test_a_connection_error_names_no_connection_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LH_FAIL", "connect")

    def factory(config: PostgresConnectionConfig, settings: LakehouseReadSettings) -> Any:
        return FAKE.connect(user=config.username)

    with pytest.raises(LakehouseReaderError) as caught:
        LakehouseMartReader(
            config=default_project2_project3_postgres_config(), connection_factory=factory
        ).read_all()
    message = str(caught.value)
    assert FAKE.CREDENTIAL_MARKER not in message and "p2_reader" not in message
    assert "during connect" in message


def test_a_lakehouse_without_revenue_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LH_FAIL", "no_revenue")

    with pytest.raises(LakehouseReaderError, match="holds no day of revenue"):
        reader().read_all()


def test_a_mart_larger_than_the_limit_is_refused_never_cut(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_LH_FAIL", "wide_mart")

    with pytest.raises(LakehouseReaderError, match="read in full or not at all"):
        reader(max_rows_per_mart=35).read_all()


def test_an_unknown_member_type_builds_no_record(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_LH_FAIL", "bad_member")
    read = reader().read_all()

    with pytest.raises(LakehouseReaderError, match="unexpected member_type"):
        build_lakehouse_records(read)


def driver_directory(tmp_path: Path) -> Path:
    package = tmp_path / "driver" / "psycopg"
    package.mkdir(parents=True)
    shutil.copyfile(FAKE_DRIVER_PATH, package / "__init__.py")
    return package.parent


def run_extract(
    tmp_path: Path, **extra: str
) -> tuple[subprocess.CompletedProcess[str], Path, Path]:
    environment = {
        name: value
        for name, value in os.environ.items()
        if name != FORBIDDEN_ENVIRONMENT_VARIABLE and not name.startswith("FAKE_LH_")
    }
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(driver_directory(tmp_path)), str(REPO_ROOT / "src")]
    )
    environment.update(extra)
    output = tmp_path / "records.jsonl"
    summary = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/extract_sources.py",
            "--mode",
            "lakehouse",
            "--output",
            str(output),
            "--summary-output",
            str(summary),
        ],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
        env=environment,
    )
    return result, output, summary


def test_lakehouse_mode_writes_the_records_and_says_how_each_source_was_read(
    tmp_path: Path,
) -> None:
    result, output, summary_path = run_extract(tmp_path)

    assert result.returncode == 0, result.stderr
    assert "mode=lakehouse, sources=5, records=87" in result.stdout
    assert "truncated=1" in result.stdout
    text = output.read_text(encoding="utf-8")
    assert FAKE.LEAK_MARKER not in text
    lines = [json.loads(line) for line in text.splitlines()]
    assert len(lines) == 87 and {line["source_project"] for line in lines} == {"project3"}

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    reads = {item["source_id"]: item for item in summary["results"]}
    customers = reads["project3.postgres.marts.customer_360"]
    assert (customers["record_count"], customers["slice_limit"], customers["truncated"]) == (
        4,
        CUSTOMER_SLICE_LIMIT,
        True,
    )
    assert "without their personal columns" in customers["message"]
    campaigns = reads["project3.postgres.marts.campaign_performance"]
    assert (campaigns["slice_limit"], campaigns["truncated"]) == (None, False)
    assert reads[KPI_SUMMARY_SOURCE_ID]["record_count"] == 36
    assert FAKE.LEAK_MARKER not in summary_path.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", ["connect", "drift", "no_revenue", "bad_member"])
def test_a_failed_lakehouse_read_writes_nothing_and_leaks_nothing(
    tmp_path: Path,
    failure: str,
) -> None:
    result, output, summary_path = run_extract(tmp_path, FAKE_LH_FAIL=failure)

    assert result.returncode == 1
    assert "Batch-Lakehouse-Marketing-Analytics extraction failed" in result.stderr
    assert "Nothing was written" in result.stderr
    assert FAKE.CREDENTIAL_MARKER not in result.stderr + result.stdout
    assert FAKE.LEAK_MARKER not in result.stderr + result.stdout
    assert not output.exists() and not summary_path.exists()


def test_lakehouse_mode_refuses_the_password_variable(tmp_path: Path) -> None:
    result, output, _summary = run_extract(
        tmp_path, **{FORBIDDEN_ENVIRONMENT_VARIABLE: FAKE.CREDENTIAL_MARKER}
    )

    assert result.returncode == 1
    assert FAKE.CREDENTIAL_MARKER not in result.stderr
    assert not output.exists()


def test_web_activity_is_not_read_from_the_campaign_and_product_marts() -> None:
    assert not CAMPAIGN_WEB_ACTIVITY_COLUMNS & set(CAMPAIGN_PERFORMANCE_MART.read_columns)
    assert not PRODUCT_WEB_ACTIVITY_COLUMNS & set(PRODUCT_SALES_MART.read_columns)
    assert CAMPAIGN_WEB_ACTIVITY_COLUMNS <= set(CAMPAIGN_PERFORMANCE_MART.column_names)
    assert PRODUCT_WEB_ACTIVITY_COLUMNS <= set(PRODUCT_SALES_MART.column_names)


def test_the_word_limit_is_the_chunk_size_of_the_pipeline() -> None:
    assert MAX_RECORD_WORDS == WordChunkingConfig().chunk_size_words == 120


def test_every_record_is_one_chunk(read: LakehouseRead) -> None:
    for record in all_records(read):
        words = len(render_source_record_text(record_as_mapping(record)).split())
        assert words <= MAX_RECORD_WORDS, (record.source_record_id, words)


LONG_NAME = "Instagram Reels Festive Lookbook"
BIG = Decimal("123456789012.34")


def summary_record(kind: str, rows: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "source_project": "project3",
        "source_entity": "marts_kpi_summary",
        "source_record_id": f"{kind}_with_a_long_identifier",
        "domain_tag": "marketing_kpi_summary",
        "payload": {"summary_kind": kind, "as_of_date": "2026-06-18", "rows": rows, **extra},
    }


def campaign_row(number: int) -> dict[str, Any]:
    return {
        "campaign_id": str(1000 + number),
        "campaign_name": f"{LONG_NAME} {1000 + number}",
        "channel": "affiliate",
        "campaign_status": "completed",
        "total_spend": BIG,
        "attributed_revenue": BIG,
        "roas": Decimal("12.3456"),
        "clicks": 123456789012,
        "impressions": 123456789012,
        "order_count": 123456789,
    }


@pytest.mark.parametrize(
    "kind",
    [
        "campaigns_top_revenue",
        "campaigns_top_roas",
        "campaigns_lowest_roas",
        "campaigns_top_clicks",
        "campaigns_top_spend",
        "products_top_revenue",
        "products_top_units",
    ],
)
def test_a_ranking_of_long_names_and_large_amounts_is_still_one_chunk(kind: str) -> None:
    rows = [campaign_row(number) for number in range(5)]
    if kind.startswith("products"):
        rows = [
            {
                "product_id": str(1000 + number),
                "product_name": "Ultra Comfort Memory Foam Pillow",
                "category": "Electronics",
                "product_revenue": BIG,
                "units_sold": 123456789,
            }
            for number in range(5)
        ]
    text = render_source_record_text(summary_record(kind, rows))

    assert len(text.split()) <= MAX_RECORD_WORDS, len(text.split())
    assert text.count("Rank ") == 5


def test_wide_comparisons_are_still_one_chunk() -> None:
    channels = [
        {
            "channel": f"channel_{number}",
            "attributed_revenue": BIG,
            "total_spend": BIG,
            "roas": Decimal("1.2345"),
        }
        for number in range(8)
    ]
    funnel = [
        {
            "channel_name": f"unknown_channel_{number}",
            "session_count": 123456789,
            "funnel_conversion_rate_pct": Decimal("42.25"),
        }
        for number in range(8)
    ]
    categories = [
        {"category": f"Category {number}", "product_revenue": BIG, "revenue_share_pct": 12.5}
        for number in range(8)
    ]
    groups = [
        {
            "group_value": "Working Professional",
            "customer_count": 213862,
            "lifetime_value": BIG,
            "average_lifetime_value": Decimal("7856.38"),
        }
        for _number in range(5)
    ]
    for record in (
        summary_record("campaign_channels_compared", channels),
        summary_record("funnel_channels_compared", funnel),
        summary_record("product_categories_compared", categories),
        summary_record("customer_grouping", groups, grouping_name="customer_segment"),
    ):
        words = len(render_source_record_text(record).split())
        assert words <= MAX_RECORD_WORDS, (record["payload"]["summary_kind"], words)


def test_no_generated_record_names_the_per_user_tier_field(read: LakehouseRead) -> None:
    for record in all_records(read):
        written = json.dumps(record_as_mapping(record), default=json_default)
        assert "membership_tier" not in written, record.source_record_id
        assert "user_name" not in written, record.source_record_id


def test_no_lakehouse_record_uses_the_words_of_other_sources_questions(read: LakehouseRead) -> None:
    # Words that other sources' questions use and the lakehouse does not need:
    # adding them to the index on 1 Dec lowered the coverage of those questions.
    for record in all_records(read):
        words = set(render_source_record_text(record_as_mapping(record)).casefold().split())
        assert not {"user", "entity", "many", "most", "came", "every"} & words, (
            record.source_record_id
        )
