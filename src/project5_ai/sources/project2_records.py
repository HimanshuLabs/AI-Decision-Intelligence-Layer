"""Turn one Batch-Lakehouse-Marketing-Analytics read into source records.

A read gives the rows of four marts and the results of the summary statements,
all from one snapshot. This module turns them into records in the shape the
document templates expect, grouped by source: one source per mart whose rows
are read, and one for the KPI summaries.

Nothing is computed here that changes a figure. A summary record holds the
rows of its statement as the lakehouse returned them. The only things added
are the as-of date, on every record, and the mark of a month the data covers
only in part.

Every record carries the as-of date as its event timestamp: the start of that
day in UTC. A row of the daily revenue mart carries its own day instead.
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from typing import Any, Final

from project5_ai.documents.lakehouse_templates import AS_OF_KEY, SUMMARY_KIND_KEY
from project5_ai.sources.base import ExtractedSourceRecord
from project5_ai.sources.project2_marts import (
    CUSTOMER_360_MART,
    CUSTOMER_COLUMNS_NEVER_READ,
    CUSTOMER_COLUMNS_ONLY_IN_TOTALS,
    KPI_SUMMARY_DOMAIN_TAG,
    KPI_SUMMARY_SOURCE_ENTITY,
    KPI_SUMMARY_SOURCE_ID,
    LAKEHOUSE_ROW_MARTS,
    LAKEHOUSE_SCHEMA_VERSION,
    LAKEHOUSE_SOURCE_PROJECT,
    LAKEHOUSE_SOURCE_SYSTEM,
    MEMBER_TYPES,
    REVENUE_DAILY_MART,
    MartSpec,
)
from project5_ai.sources.project2_reader import (
    LAKEHOUSE_NAME,
    LakehouseRead,
    LakehouseReaderError,
)
from project5_ai.sources.project2_summaries import (
    ALL_CHANNELS_GROUPING,
    ALL_CUSTOMERS_GROUPING,
    CAMPAIGN_CHANNELS,
    CAMPAIGN_STATUSES,
    CAMPAIGN_TOTALS,
    CAMPAIGNS_LOWEST_ROAS,
    CAMPAIGNS_TOP_CLICKS,
    CAMPAIGNS_TOP_REVENUE,
    CAMPAIGNS_TOP_ROAS,
    CAMPAIGNS_TOP_SPEND,
    CHANNEL_GROUPING,
    CUSTOMER_GROUPINGS,
    CUSTOMER_GROUPS,
    FUNNEL_SUMMARY,
    PRODUCT_CATEGORIES,
    PRODUCTS_TOP_REVENUE,
    PRODUCTS_TOP_UNITS,
    REVENUE_BEST_DAYS,
    REVENUE_LOWEST_DAYS,
    REVENUE_MONTHS,
    REVENUE_TOTALS,
    SUMMARY_STATEMENTS,
)

_SLUG: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
# Statements whose whole result is one record, with the kind of that record.
_ONE_RECORD_STATEMENTS: Final[tuple[str, ...]] = (
    CAMPAIGN_TOTALS.name,
    CAMPAIGNS_TOP_REVENUE.name,
    CAMPAIGNS_TOP_ROAS.name,
    CAMPAIGNS_LOWEST_ROAS.name,
    CAMPAIGNS_TOP_CLICKS.name,
    CAMPAIGNS_TOP_SPEND.name,
    CAMPAIGN_STATUSES.name,
    REVENUE_TOTALS.name,
    REVENUE_BEST_DAYS.name,
    REVENUE_LOWEST_DAYS.name,
    PRODUCTS_TOP_REVENUE.name,
    PRODUCTS_TOP_UNITS.name,
)


def slug(value: Any) -> str:
    """Return a value as a lower-case identifier part."""
    text = _SLUG.sub("_", str(value).strip().lower()).strip("_")
    if not text:
        raise LakehouseReaderError(f"{LAKEHOUSE_NAME}: a summary group has no name.")
    return text


def as_of_timestamp(day: date) -> datetime:
    """Return the start of a day in UTC."""
    return datetime(day.year, day.month, day.day, tzinfo=UTC)


def _record(
    *,
    source_id: str,
    source_entity: str,
    source_record_id: str,
    domain_tag: str,
    payload: Mapping[str, Any],
    text: str,
    event_timestamp: datetime,
    pipeline_run_id: str | None,
) -> ExtractedSourceRecord:
    return ExtractedSourceRecord(
        source_id=source_id,
        source_project=LAKEHOUSE_SOURCE_PROJECT,
        source_system=LAKEHOUSE_SOURCE_SYSTEM,
        source_entity=source_entity,
        source_record_id=source_record_id,
        domain_tag=domain_tag,
        schema_version=LAKEHOUSE_SCHEMA_VERSION,
        payload=payload,
        text=text,
        event_timestamp=event_timestamp,
        pipeline_run_id=pipeline_run_id,
    )


def build_mart_records(
    mart: MartSpec,
    rows: Sequence[Mapping[str, Any]],
    as_of: date,
    *,
    pipeline_run_id: str | None = None,
) -> tuple[ExtractedSourceRecord, ...]:
    """Turn the rows of one mart into source records.

    Every read column is under payload with the type the driver returned,
    together with the as-of date. A row with a personal column, without its
    key, or with a member type the lakehouse does not define is refused.
    """
    if mart.key_column is None:
        raise LakehouseReaderError(f"{mart.qualified_name} is used only through summaries.")
    records: list[ExtractedSourceRecord] = []
    seen: set[str] = set()

    for row in rows:
        not_for_a_record = CUSTOMER_COLUMNS_NEVER_READ | CUSTOMER_COLUMNS_ONLY_IN_TOTALS
        forbidden = mart is CUSTOMER_360_MART and bool(not_for_a_record & set(row))
        if tuple(row) != mart.read_columns or forbidden:
            raise LakehouseReaderError(
                f"{mart.qualified_name}: a row does not have the contract columns."
            )
        if "member_type" in row and row["member_type"] not in MEMBER_TYPES:
            raise LakehouseReaderError(
                f"{mart.qualified_name}: a row has an unexpected member_type. Nothing was built."
            )
        key = row[mart.key_column]
        if key is None or not str(key).strip():
            raise LakehouseReaderError(f"{mart.qualified_name}: a row has no key.")
        record_id = key.isoformat() if isinstance(key, date) else str(key).strip()
        if record_id in seen:
            raise LakehouseReaderError(
                f"{mart.qualified_name}: two rows have the key {record_id}. Nothing was built."
            )
        seen.add(record_id)

        timestamp = as_of_timestamp(as_of)
        if mart is REVENUE_DAILY_MART:
            if type(key) is not date:
                raise LakehouseReaderError(f"{mart.qualified_name}: a row has no revenue date.")
            timestamp = as_of_timestamp(key)

        records.append(
            _record(
                source_id=mart.source_id,
                source_entity=mart.relation_name,
                source_record_id=record_id,
                domain_tag=mart.domain_tag,
                payload={**row, AS_OF_KEY: as_of},
                text=f"{LAKEHOUSE_NAME} {mart.relation_name} row {record_id}",
                event_timestamp=timestamp,
                pipeline_run_id=pipeline_run_id,
            )
        )

    return tuple(records)


def is_part_month(row: Mapping[str, Any]) -> bool:
    """Return whether the days of a month row do not cover the whole month."""
    first, last = row.get("first_date"), row.get("last_date")
    if type(first) is not date or type(last) is not date:
        raise LakehouseReaderError(f"{LAKEHOUSE_NAME}: a month summary has no dates.")
    return first.day != 1 or last.day != calendar.monthrange(last.year, last.month)[1]


def _summary_items(
    summaries: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[tuple[str, str, dict[str, Any]]]:
    """Return (record id, kind, extra payload with rows) for every summary record."""
    missing = [s.name for s in SUMMARY_STATEMENTS if s.name not in summaries]
    if missing or len(summaries) != len(SUMMARY_STATEMENTS):
        raise LakehouseReaderError(
            f"{LAKEHOUSE_NAME}: the read does not hold exactly the summary statements."
        )
    for name in (CAMPAIGN_TOTALS.name, REVENUE_TOTALS.name):
        if len(summaries[name]) != 1:
            raise LakehouseReaderError(f"{LAKEHOUSE_NAME} summary {name}: expected one row.")

    items: list[tuple[str, str, dict[str, Any]]] = []
    for name in _ONE_RECORD_STATEMENTS:
        items.append((name, name, {"rows": list(summaries[name])}))
    # The campaign totals statement gives two records: the named campaigns'
    # performance, and where the revenue of all orders came from.
    items.append(
        (
            "campaign_attribution",
            "campaign_attribution",
            {"rows": list(summaries[CAMPAIGN_TOTALS.name])},
        )
    )

    channels = list(summaries[CAMPAIGN_CHANNELS.name])
    items.append(("campaign_channels_compared", "campaign_channels_compared", {"rows": channels}))
    for row in channels:
        items.append(
            (f"campaign_channel_{slug(row['channel'])}", "campaign_channel", {"rows": [row]})
        )

    for row in summaries[REVENUE_MONTHS.name]:
        items.append(
            (
                f"revenue_month_{int(row['year_number']):04d}_{int(row['month_number']):02d}",
                "revenue_month",
                {"rows": [row], "is_part_month": is_part_month(row)},
            )
        )

    funnel_rows = list(summaries[FUNNEL_SUMMARY.name])
    funnel_totals = [r for r in funnel_rows if r["grouping_name"] == ALL_CHANNELS_GROUPING]
    funnel = [r for r in funnel_rows if r["grouping_name"] == CHANNEL_GROUPING]
    if len(funnel_totals) != 1 or len(funnel) + 1 != len(funnel_rows):
        raise LakehouseReaderError(
            f"{LAKEHOUSE_NAME} summary {FUNNEL_SUMMARY.name}: expected one row of totals "
            "and one row per channel."
        )
    items.append(("funnel_totals", "funnel_totals", {"rows": funnel_totals}))
    items.append(("funnel_channels_compared", "funnel_channels_compared", {"rows": funnel}))
    for row in funnel:
        items.append(
            (f"funnel_channel_{slug(row['channel_name'])}", "funnel_channel", {"rows": [row]})
        )

    categories = list(summaries[PRODUCT_CATEGORIES.name])
    items.append(
        ("product_categories_compared", "product_categories_compared", {"rows": categories})
    )
    for row in categories:
        items.append(
            (f"product_category_{slug(row['category'])}", "product_category", {"rows": [row]})
        )

    groups = list(summaries[CUSTOMER_GROUPS.name])
    totals = [row for row in groups if row["grouping_name"] == ALL_CUSTOMERS_GROUPING]
    if len(totals) != 1:
        raise LakehouseReaderError(
            f"{LAKEHOUSE_NAME} summary {CUSTOMER_GROUPS.name}: expected one row of totals."
        )
    items.append(("customer_totals", "customer_totals", {"rows": totals}))
    for grouping_name, _column in CUSTOMER_GROUPINGS:
        rows = [row for row in groups if row["grouping_name"] == grouping_name]
        items.append(
            (
                f"customers_by_{grouping_name}",
                "customer_grouping",
                {"rows": rows, "grouping_name": grouping_name},
            )
        )

    return items


def build_summary_records(
    summaries: Mapping[str, Sequence[Mapping[str, Any]]],
    as_of: date,
    *,
    pipeline_run_id: str | None = None,
) -> tuple[ExtractedSourceRecord, ...]:
    """Turn the results of the summary statements into KPI summary records."""
    records: list[ExtractedSourceRecord] = []
    seen: set[str] = set()

    for record_id, kind, extra in _summary_items(summaries):
        if record_id in seen:
            raise LakehouseReaderError(
                f"{LAKEHOUSE_NAME}: two summaries have the id {record_id}. Nothing was built."
            )
        seen.add(record_id)
        rows = [dict(row) for row in extra["rows"]]
        records.append(
            _record(
                source_id=KPI_SUMMARY_SOURCE_ID,
                source_entity=KPI_SUMMARY_SOURCE_ENTITY,
                source_record_id=record_id,
                domain_tag=KPI_SUMMARY_DOMAIN_TAG,
                payload={**extra, "rows": rows, SUMMARY_KIND_KEY: kind, AS_OF_KEY: as_of},
                text=f"{LAKEHOUSE_NAME} KPI summary {record_id}",
                event_timestamp=as_of_timestamp(as_of),
                pipeline_run_id=pipeline_run_id,
            )
        )

    return tuple(records)


def build_lakehouse_records(
    read: LakehouseRead,
    *,
    pipeline_run_id: str | None = None,
) -> dict[str, tuple[ExtractedSourceRecord, ...]]:
    """Return the records of one read by source id: the row marts, then the summaries."""
    records: dict[str, tuple[ExtractedSourceRecord, ...]] = {}
    for mart in LAKEHOUSE_ROW_MARTS:
        records[mart.source_id] = build_mart_records(
            mart,
            read.marts[mart.relation_name].rows,
            read.as_of,
            pipeline_run_id=pipeline_run_id,
        )
    records[KPI_SUMMARY_SOURCE_ID] = build_summary_records(
        read.summaries,
        read.as_of,
        pipeline_run_id=pipeline_run_id,
    )
    return records
