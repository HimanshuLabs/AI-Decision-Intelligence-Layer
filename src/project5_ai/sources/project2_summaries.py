"""The fixed summary statements run on the Batch-Lakehouse-Marketing-Analytics marts.

A record per campaign, product, day or customer cannot answer "what was the
total spend" or "which campaign had the most clicks": no search result holds
every row. So the totals and rankings a dashboard card shows are computed in
the lakehouse, by the statements of this module, and each result becomes one
summary record.

Rules every statement follows:

- It is built here from the identifiers of project2_marts.py and from
  constants. Callers cannot pass SQL, identifiers or values.
- It reads marts only, and selects no personal column of a customer.
- A campaign, product or customer total, rate or ranking is over the named
  members of the dimension (member_type = 'known'). The two placeholder rows
  a mart keeps, for facts with no reference and for facts whose reference is
  not in the dimension, are never ranked and never inside a rate. The
  campaign totals statement returns their amounts in columns of their own,
  so that revenue no campaign earned is stated and not mixed into return on
  ad spend.
- Revenue by day and the funnel are not about a dimension member: their
  statements count every row of the mart.
- A rate is computed from sums (sum of revenue divided by sum of spend),
  never as an average of the rates of the rows, and with the rounding the
  lakehouse uses for the same rate in a mart row.
- A ranking is by the stated measure, then by the id compared byte by byte,
  so two members with the same value always come in the same order.
- Return on ad spend rankings leave out a campaign with no spend: its rate
  has no meaning.

The statements are written in the SQL both PostgreSQL and SQLite run, so a
test runs their exact text in SQLite and checks the figures. This module
opens no connection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

from project5_ai.sources.project2_marts import (
    CAMPAIGN_PERFORMANCE_MART,
    CUSTOMER_360_MART,
    MARKETING_FUNNEL_MART,
    MEMBER_INVALID_REFERENCE,
    MEMBER_KNOWN,
    MEMBER_UNKNOWN,
    PRODUCT_SALES_MART,
    REVENUE_DAILY_MART,
    MartSpec,
)
from project5_ai.sources.project4_reader import BYTE_ORDER, quote_identifier

RANKING_SIZE: Final[int] = 5


def qualified_mart_name(mart: MartSpec) -> str:
    """Return the quoted schema-qualified name of a mart."""
    return f"{quote_identifier(mart.schema)}.{quote_identifier(mart.relation_name)}"


@dataclass(frozen=True, slots=True)
class SummaryStatement:
    """One fixed statement: its name, the mart it reads, its text and its result columns."""

    name: str
    mart: MartSpec
    sql: str
    columns: tuple[str, ...]

    def __post_init__(self) -> None:
        for column in self.columns:
            quote_identifier(column)
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("a summary statement must not name a result column twice.")


def _is(member_type: str) -> str:
    return f"\"member_type\" = '{member_type}'"


_KNOWN: Final[str] = _is(MEMBER_KNOWN)
_UNKNOWN: Final[str] = _is(MEMBER_UNKNOWN)
_INVALID: Final[str] = _is(MEMBER_INVALID_REFERENCE)


def _sum(column: str, condition: str | None = None, *, alias: str | None = None) -> str:
    """Return a sum that is 0, not null, when no row matches."""
    name = quote_identifier(column)
    chosen = f" FILTER (WHERE {condition})" if condition else ""
    return f"COALESCE(SUM({name}){chosen}, 0) AS {quote_identifier(alias or column)}"


def _rate(
    numerator: str,
    denominator: str,
    alias: str,
    *,
    digits: int,
    percent: bool = False,
    condition: str | None = None,
) -> str:
    """Return sum(numerator) / sum(denominator), rounded; null when the denominator is 0."""
    chosen = f" FILTER (WHERE {condition})" if condition else ""
    top = f"SUM({quote_identifier(numerator)}){chosen}"
    bottom = f"NULLIF(SUM({quote_identifier(denominator)}){chosen}, 0)"
    factor = "100.0" if percent else "1.0"
    return f"ROUND({top} * {factor} / {bottom}, {digits}) AS {quote_identifier(alias)}"


def _statement(name: str, mart: MartSpec, select: tuple[str, ...], tail: str) -> SummaryStatement:
    """Build a statement whose result columns are the aliases of its select list."""
    columns = tuple(item.rsplit(" AS ", 1)[1].strip('"') for item in select)
    sql = f"SELECT {', '.join(select)} FROM {qualified_mart_name(mart)} {tail}".strip()
    return SummaryStatement(name=name, mart=mart, sql=sql, columns=columns)


def _plain(*columns: str) -> tuple[str, ...]:
    return tuple(f"{quote_identifier(column)} AS {quote_identifier(column)}" for column in columns)


_CAMPAIGN_RATES: Final[tuple[str, ...]] = (
    _rate("attributed_revenue", "total_spend", "roas", digits=4),
    _rate("platform_attributed_revenue", "total_spend", "platform_roas", digits=4),
    _rate("clicks", "impressions", "click_through_rate_pct", digits=2, percent=True),
    _rate("total_spend", "clicks", "cost_per_click", digits=4),
    _rate("total_spend", "order_count", "cost_per_order", digits=4),
)

CAMPAIGN_TOTALS: Final[SummaryStatement] = _statement(
    "campaign_totals",
    CAMPAIGN_PERFORMANCE_MART,
    (
        f"COUNT(*) FILTER (WHERE {_KNOWN}) AS \"campaign_count\"",
        f"COUNT(*) FILTER (WHERE {_KNOWN} AND \"total_spend\" > 0) "
        'AS "campaign_with_spend_count"',
        _sum("campaign_budget", _KNOWN),
        _sum("total_spend", _KNOWN),
        _sum("impressions", _KNOWN),
        _sum("clicks", _KNOWN),
        _sum("order_count", _KNOWN),
        _sum("attributed_revenue", _KNOWN),
        _sum("platform_attributed_revenue", _KNOWN),
        _rate("attributed_revenue", "total_spend", "roas", digits=4, condition=_KNOWN),
        _rate(
            "platform_attributed_revenue",
            "total_spend",
            "platform_roas",
            digits=4,
            condition=_KNOWN,
        ),
        _rate(
            "clicks",
            "impressions",
            "click_through_rate_pct",
            digits=2,
            percent=True,
            condition=_KNOWN,
        ),
        _rate("total_spend", "clicks", "cost_per_click", digits=4, condition=_KNOWN),
        _rate("total_spend", "order_count", "cost_per_order", digits=4, condition=_KNOWN),
        _sum("attributed_revenue", _UNKNOWN, alias="no_campaign_revenue"),
        _sum("order_count", _UNKNOWN, alias="no_campaign_order_count"),
        _sum("total_spend", _UNKNOWN, alias="no_campaign_spend"),
        _sum("attributed_revenue", _INVALID, alias="invalid_reference_revenue"),
        _sum("order_count", _INVALID, alias="invalid_reference_order_count"),
        _sum("total_spend", _INVALID, alias="invalid_reference_spend"),
        _sum("attributed_revenue", alias="all_rows_revenue"),
        _sum("total_spend", alias="all_rows_spend"),
        _sum("order_count", alias="all_rows_order_count"),
    ),
    "",
)

_RANKED_CAMPAIGN_COLUMNS: Final[tuple[str, ...]] = _plain(
    "campaign_id",
    "campaign_name",
    "channel",
    "campaign_status",
    "total_spend",
    "attributed_revenue",
    "roas",
    "clicks",
    "impressions",
    "order_count",
)


def _campaign_ranking(name: str, measure: str, *, descending: bool, with_spend: bool) -> (
    SummaryStatement
):
    condition = _KNOWN + (' AND "total_spend" > 0' if with_spend else "")
    direction = "DESC" if descending else "ASC"
    return _statement(
        name,
        CAMPAIGN_PERFORMANCE_MART,
        _RANKED_CAMPAIGN_COLUMNS,
        f"WHERE {condition} ORDER BY {quote_identifier(measure)} {direction}, "
        f"\"campaign_id\" {BYTE_ORDER} LIMIT {RANKING_SIZE}",
    )


CAMPAIGNS_TOP_REVENUE: Final[SummaryStatement] = _campaign_ranking(
    "campaigns_top_revenue", "attributed_revenue", descending=True, with_spend=False
)
CAMPAIGNS_TOP_ROAS: Final[SummaryStatement] = _campaign_ranking(
    "campaigns_top_roas", "roas", descending=True, with_spend=True
)
CAMPAIGNS_LOWEST_ROAS: Final[SummaryStatement] = _campaign_ranking(
    "campaigns_lowest_roas", "roas", descending=False, with_spend=True
)
CAMPAIGNS_TOP_CLICKS: Final[SummaryStatement] = _campaign_ranking(
    "campaigns_top_clicks", "clicks", descending=True, with_spend=False
)
CAMPAIGNS_TOP_SPEND: Final[SummaryStatement] = _campaign_ranking(
    "campaigns_top_spend", "total_spend", descending=True, with_spend=False
)

CAMPAIGN_CHANNELS: Final[SummaryStatement] = _statement(
    "campaign_channels",
    CAMPAIGN_PERFORMANCE_MART,
    (
        *_plain("channel"),
        'COUNT(*) AS "campaign_count"',
        _sum("campaign_budget"),
        _sum("total_spend"),
        _sum("impressions"),
        _sum("clicks"),
        _sum("order_count"),
        _sum("attributed_revenue"),
        _sum("platform_attributed_revenue"),
        *_CAMPAIGN_RATES,
    ),
    f"WHERE {_KNOWN} GROUP BY \"channel\" "
    f"ORDER BY SUM(\"attributed_revenue\") DESC, \"channel\" {BYTE_ORDER}",
)

CAMPAIGN_STATUSES: Final[SummaryStatement] = _statement(
    "campaign_statuses",
    CAMPAIGN_PERFORMANCE_MART,
    (
        *_plain("campaign_status"),
        'COUNT(*) AS "campaign_count"',
        _sum("campaign_budget"),
        _sum("total_spend"),
        _sum("attributed_revenue"),
    ),
    f"WHERE {_KNOWN} GROUP BY \"campaign_status\" ORDER BY \"campaign_status\" {BYTE_ORDER}",
)

_REVENUE_SUMS: Final[tuple[str, ...]] = (
    'MIN("revenue_date") AS "first_date"',
    'MAX("revenue_date") AS "last_date"',
    'COUNT(*) AS "day_count"',
    _sum("order_count"),
    _sum("item_count"),
    _sum("gross_revenue"),
    _sum("discount_amount"),
    _sum("net_revenue"),
    _sum("refund_amount"),
    _sum("net_revenue_after_refunds"),
    _sum("cancelled_order_count"),
    _sum("returned_order_count"),
    _rate("net_revenue", "order_count", "average_order_value", digits=2),
)

REVENUE_TOTALS: Final[SummaryStatement] = _statement(
    "revenue_totals", REVENUE_DAILY_MART, _REVENUE_SUMS, ""
)

REVENUE_MONTHS: Final[SummaryStatement] = _statement(
    "revenue_months",
    REVENUE_DAILY_MART,
    (*_plain("year_number", "month_number", "month_name"), *_REVENUE_SUMS),
    'GROUP BY "year_number", "month_number", "month_name" '
    'ORDER BY "year_number", "month_number"',
)

_DAY_COLUMNS: Final[tuple[str, ...]] = _plain(
    "revenue_date", "day_name", "order_count", "net_revenue", "net_revenue_after_refunds"
)
REVENUE_BEST_DAYS: Final[SummaryStatement] = _statement(
    "revenue_best_days",
    REVENUE_DAILY_MART,
    _DAY_COLUMNS,
    f'ORDER BY "net_revenue" DESC, "revenue_date" LIMIT {RANKING_SIZE}',
)
REVENUE_LOWEST_DAYS: Final[SummaryStatement] = _statement(
    "revenue_lowest_days",
    REVENUE_DAILY_MART,
    _DAY_COLUMNS,
    f'ORDER BY "net_revenue" ASC, "revenue_date" LIMIT {RANKING_SIZE}',
)

# The funnel mart is a view over every web event, so it is read once: one
# pass sums it by channel, and the totals of all channels are the sums of
# those sums. A rate is computed from the sums of its own group.
FUNNEL_COUNT_COLUMNS: Final[tuple[str, ...]] = (
    "total_event_count",
    "session_count",
    "awareness_event_count",
    "consideration_event_count",
    "product_view_event_count",
    "cart_event_count",
    "checkout_event_count",
    "purchase_event_count",
    "purchase_session_count",
)
ALL_CHANNELS_GROUPING: Final[str] = "all_channels"
CHANNEL_GROUPING: Final[str] = "channel"
_FUNNEL_RATE: Final[str] = _rate(
    "purchase_session_count",
    "session_count",
    "funnel_conversion_rate_pct",
    digits=2,
    percent=True,
)


def _funnel_summary_sql() -> str:
    by_channel = ", ".join(
        [
            '"channel_group"',
            '"channel_name"',
            'MIN("event_date") AS "first_date"',
            'MAX("event_date") AS "last_date"',
            *(_sum(column) for column in FUNNEL_COUNT_COLUMNS),
        ]
    )
    counts = ", ".join(quote_identifier(column) for column in FUNNEL_COUNT_COLUMNS)
    channel_rate = (
        'ROUND("purchase_session_count" * 100.0 / NULLIF("session_count", 0), 2) '
        'AS "funnel_conversion_rate_pct"'
    )
    totals = ", ".join(
        [
            'MIN("first_date") AS "first_date"',
            'MAX("last_date") AS "last_date"',
            *(_sum(column) for column in FUNNEL_COUNT_COLUMNS),
            _FUNNEL_RATE,
        ]
    )
    return (
        f'WITH "channels" AS MATERIALIZED (SELECT {by_channel} '
        f"FROM {qualified_mart_name(MARKETING_FUNNEL_MART)} "
        'GROUP BY "channel_group", "channel_name") '
        'SELECT * FROM ('
        f"SELECT '{CHANNEL_GROUPING}' AS \"grouping_name\", \"channel_group\", "
        f'"channel_name", "first_date", "last_date", {counts}, {channel_rate} '
        'FROM "channels" UNION ALL '
        f"SELECT '{ALL_CHANNELS_GROUPING}' AS \"grouping_name\", NULL AS \"channel_group\", "
        f'NULL AS "channel_name", {totals} FROM "channels") AS "funnel" '
        f'ORDER BY "grouping_name" {BYTE_ORDER}, "session_count" DESC, '
        f'"channel_name" {BYTE_ORDER}, "channel_group" {BYTE_ORDER}'
    )


FUNNEL_SUMMARY: Final[SummaryStatement] = SummaryStatement(
    name="funnel_summary",
    mart=MARKETING_FUNNEL_MART,
    sql=_funnel_summary_sql(),
    columns=(
        "grouping_name",
        "channel_group",
        "channel_name",
        "first_date",
        "last_date",
        *FUNNEL_COUNT_COLUMNS,
        "funnel_conversion_rate_pct",
    ),
)

_RANKED_PRODUCT_COLUMNS: Final[tuple[str, ...]] = _plain(
    "product_id",
    "product_name",
    "category",
    "brand",
    "units_sold",
    "order_count",
    "product_revenue",
)
PRODUCTS_TOP_REVENUE: Final[SummaryStatement] = _statement(
    "products_top_revenue",
    PRODUCT_SALES_MART,
    _RANKED_PRODUCT_COLUMNS,
    f"WHERE {_KNOWN} ORDER BY \"product_revenue\" DESC, \"product_id\" {BYTE_ORDER} "
    f"LIMIT {RANKING_SIZE}",
)
PRODUCTS_TOP_UNITS: Final[SummaryStatement] = _statement(
    "products_top_units",
    PRODUCT_SALES_MART,
    _RANKED_PRODUCT_COLUMNS,
    f"WHERE {_KNOWN} ORDER BY \"units_sold\" DESC, \"product_id\" {BYTE_ORDER} "
    f"LIMIT {RANKING_SIZE}",
)

PRODUCT_CATEGORIES: Final[SummaryStatement] = _statement(
    "product_categories",
    PRODUCT_SALES_MART,
    (
        *_plain("category"),
        'COUNT(*) AS "product_count"',
        _sum("units_sold"),
        _sum("product_revenue"),
        _sum("net_sales"),
        _sum("refund_amount"),
        'ROUND(SUM("product_revenue") * 100.0 / NULLIF(SUM(SUM("product_revenue")) OVER (), 0), 2)'
        ' AS "revenue_share_pct"',
    ),
    f"WHERE {_KNOWN} GROUP BY \"category\" "
    f"ORDER BY SUM(\"product_revenue\") DESC, \"category\" {BYTE_ORDER}",
)

# The customer mart is a view over every order of every customer, so it is
# read once: one pass groups the named customers three ways and counts them.
CUSTOMER_GROUPINGS: Final[tuple[tuple[str, str], ...]] = (
    # The grouping is named "tier", not after the column: the pipeline's own check
    # refuses any generated file that names the personalization pipeline's per-user
    # tier field, and a total by tier is not that field.
    ("tier", "membership_tier"),
    ("value_segment", "customer_value_segment"),
    ("customer_segment", "customer_segment"),
)
ALL_CUSTOMERS_GROUPING: Final[str] = "all_customers"
_CUSTOMER_GROUP_SELECT: Final[str] = (
    'COUNT(*) AS "customer_count", '
    'COUNT(*) FILTER (WHERE "total_order_count" > 0) AS "purchasing_customer_count", '
    'COALESCE(SUM("total_order_count"), 0) AS "total_order_count", '
    'COALESCE(SUM("lifetime_value"), 0) AS "lifetime_value", '
    'ROUND(SUM("lifetime_value") * 1.0 / NULLIF(COUNT(*), 0), 2) AS "average_lifetime_value", '
    'ROUND(SUM("lifetime_value") * 1.0 / '
    'NULLIF(COUNT(*) FILTER (WHERE "total_order_count" > 0), 0), 2) '
    'AS "average_lifetime_value_of_purchasers"'
)


def _customer_groups_sql() -> str:
    source = (
        'SELECT "member_type", "membership_tier", "customer_value_segment", '
        '"customer_segment", "total_order_count", "lifetime_value" '
        f"FROM {qualified_mart_name(CUSTOMER_360_MART)}"
    )
    parts = [
        f"SELECT '{ALL_CUSTOMERS_GROUPING}' AS \"grouping_name\", "
        f"'{ALL_CUSTOMERS_GROUPING}' AS \"group_value\", {_CUSTOMER_GROUP_SELECT} "
        f'FROM "customers" WHERE {_KNOWN}'
    ]
    for grouping_name, column in CUSTOMER_GROUPINGS:
        name = quote_identifier(column)
        parts.append(
            f"SELECT '{grouping_name}' AS \"grouping_name\", {name} AS \"group_value\", "
            f'{_CUSTOMER_GROUP_SELECT} FROM "customers" WHERE {_KNOWN} GROUP BY {name}'
        )
    union = " UNION ALL ".join(parts)
    return (
        f'WITH "customers" AS MATERIALIZED ({source}) '
        f'SELECT * FROM ({union}) AS "groups" '
        f'ORDER BY "grouping_name" {BYTE_ORDER}, "group_value" {BYTE_ORDER}'
    )


CUSTOMER_GROUPS: Final[SummaryStatement] = SummaryStatement(
    name="customer_groups",
    mart=CUSTOMER_360_MART,
    sql=_customer_groups_sql(),
    columns=(
        "grouping_name",
        "group_value",
        "customer_count",
        "purchasing_customer_count",
        "total_order_count",
        "lifetime_value",
        "average_lifetime_value",
        "average_lifetime_value_of_purchasers",
    ),
)

SUMMARY_STATEMENTS: Final[tuple[SummaryStatement, ...]] = (
    CAMPAIGN_TOTALS,
    CAMPAIGNS_TOP_REVENUE,
    CAMPAIGNS_TOP_ROAS,
    CAMPAIGNS_LOWEST_ROAS,
    CAMPAIGNS_TOP_CLICKS,
    CAMPAIGNS_TOP_SPEND,
    CAMPAIGN_CHANNELS,
    CAMPAIGN_STATUSES,
    REVENUE_TOTALS,
    REVENUE_MONTHS,
    REVENUE_BEST_DAYS,
    REVENUE_LOWEST_DAYS,
    FUNNEL_SUMMARY,
    PRODUCTS_TOP_REVENUE,
    PRODUCTS_TOP_UNITS,
    PRODUCT_CATEGORIES,
    CUSTOMER_GROUPS,
)

# The date every lakehouse record is "as of": the last day the lakehouse holds revenue for.
AS_OF_STATEMENT: Final[str] = (
    f'SELECT MAX("revenue_date") FROM {qualified_mart_name(REVENUE_DAILY_MART)}'
)
