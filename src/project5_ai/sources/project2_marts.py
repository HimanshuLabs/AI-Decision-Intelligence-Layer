"""Batch-Lakehouse-Marketing-Analytics mart specification.

AI-Decision-Intelligence-Layer reads the lakehouse only through five relations of its
marts schema, as the lakehouse's read-only consumer role. This module records
each relation: its columns in ordinal order, their PostgreSQL data types, a
signature of that list, and the columns a row read may select.

The signature covers every column of the relation, so a change in the
lakehouse is noticed even in a column this repository never selects.

Columns that are never selected. mart_customer_360 holds the customer's name,
e-mail address, gender, age, loyalty points, language, city, state and
country. They are in the signature, because the relation has them, and in
CUSTOMER_COLUMNS_NEVER_READ. No statement this repository issues names them,
so no personal field of a customer leaves the database. The membership tier
of a customer is not in a customer's record either; it is used only to count
the customers of each tier (CUSTOMER_COLUMNS_ONLY_IN_TOTALS). Its web
activity is not read at all (CUSTOMER_WEB_ACTIVITY_COLUMNS).

mart_marketing_funnel has one row per day, channel and campaign. No row of it
is read: it is used only through the summary statements of
project2_summaries.py.

The same specification is recorded in contracts/project2_project3_sources.yaml,
and tests prove that the two agree.

This module runs no SQL and opens no connection.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Final

LAKEHOUSE_MARTS_SCHEMA: Final[str] = "marts"
LAKEHOUSE_SCHEMA_VERSION: Final[str] = "project3.marts.v1"
LAKEHOUSE_SOURCE_PROJECT: Final[str] = "project3"
LAKEHOUSE_SOURCE_SYSTEM: Final[str] = "postgresql"
LAKEHOUSE_SOURCE_ID_PREFIX: Final[str] = "project3.postgres.marts"
# Every amount of the lakehouse is in Indian rupees; its README states so.
LAKEHOUSE_CURRENCY: Final[str] = "INR"

# member_type of a mart row: a real member of the dimension, or one of the two
# placeholder rows the warehouse keeps for facts without a usable reference.
MEMBER_KNOWN: Final[str] = "known"
MEMBER_UNKNOWN: Final[str] = "unknown_member"
MEMBER_INVALID_REFERENCE: Final[str] = "invalid_reference"
MEMBER_TYPES: Final[tuple[str, ...]] = (MEMBER_KNOWN, MEMBER_UNKNOWN, MEMBER_INVALID_REFERENCE)


@dataclass(frozen=True, slots=True)
class MartColumn:
    """One mart column: its name and its PostgreSQL data type."""

    name: str
    data_type: str


def compute_mart_signature(columns: Iterable[MartColumn]) -> str:
    """Return the md5 of name:type pairs joined by a comma in ordinal order."""
    joined = ",".join(f"{column.name}:{column.data_type}" for column in columns)
    return hashlib.md5(joined.encode("utf-8"), usedforsecurity=False).hexdigest()


@dataclass(frozen=True, slots=True)
class MartSpec:
    """One lakehouse mart that this repository is allowed to read.

    columns is every column of the relation. read_columns is what a row read
    selects, in ordinal order; it is empty for a mart that is used only
    through summary statements. key_column names the row; it is None for a
    mart whose rows are never read.
    """

    source_id: str
    relation_name: str
    domain_tag: str
    signature: str
    columns: tuple[MartColumn, ...]
    read_columns: tuple[str, ...]
    key_column: str | None
    schema: str = LAKEHOUSE_MARTS_SCHEMA
    schema_version: str = LAKEHOUSE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        names = self.column_names
        if len(set(names)) != len(names):
            raise ValueError("a mart must not record a column twice.")
        if tuple(name for name in names if name in set(self.read_columns)) != self.read_columns:
            raise ValueError("read_columns must be columns of the mart, in ordinal order.")
        if (self.key_column is None) != (not self.read_columns):
            raise ValueError("a mart has a key column exactly when its rows are read.")
        if self.key_column is not None and self.key_column not in self.read_columns:
            raise ValueError("the key column must be one of the read columns.")

    @property
    def qualified_name(self) -> str:
        return f"{self.schema}.{self.relation_name}"

    @property
    def column_count(self) -> int:
        return len(self.columns)

    @property
    def column_names(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns)


def _columns(*pairs: tuple[str, str]) -> tuple[MartColumn, ...]:
    return tuple(MartColumn(name, data_type) for name, data_type in pairs)


# A customer's membership tier is used only in totals over all customers. The
# records of the Real-time-personalization-pipeline users leave the tier of a
# user out, and the lakehouse customers are the same people.
CUSTOMER_COLUMNS_ONLY_IN_TOTALS: Final[frozenset[str]] = frozenset({"membership_tier"})

# The web activity columns of the campaign and product marts are not read
# either. Web activity is computed from every web event on each read; the
# marketing funnel summaries carry it by channel.
CAMPAIGN_WEB_ACTIVITY_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "web_event_count",
        "session_count",
        "engaged_customer_count",
        "purchase_event_count",
        "session_to_order_conversion_rate_pct",
        "avg_engagement_score",
        "avg_purchase_probability",
    }
)
PRODUCT_WEB_ACTIVITY_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "product_web_event_count",
        "product_session_count",
        "product_view_event_count",
        "cart_event_count",
        "purchase_event_count",
        "product_conversion_rate_pct",
        "avg_product_engagement_score",
    }
)

# A customer's web activity is not read. In the lakehouse it is computed from
# every web event of every customer on each read, whatever customers are asked
# for, which took 488 seconds on the live marts for the 1,050 customers of the
# slice. The same figures per user are in the Real-time-personalization-pipeline
# records (sessions, engagement score, purchase probability).
CUSTOMER_WEB_ACTIVITY_COLUMNS: Final[frozenset[str]] = frozenset(
    {
        "web_event_count",
        "session_count",
        "purchase_intent_event_count",
        "customer_conversion_rate_pct",
        "avg_engagement_score",
        "avg_purchase_probability",
        "avg_cart_abandonment_probability",
    }
)

CUSTOMER_COLUMNS_NEVER_READ: Final[frozenset[str]] = frozenset(
    {
        "customer_name",
        "email",
        "gender",
        "age",
        "loyalty_points",
        "preferred_language",
        "home_city",
        "home_state",
        "country",
    }
)
CAMPAIGN_PERFORMANCE_MART: Final[MartSpec] = MartSpec(
    source_id=f"{LAKEHOUSE_SOURCE_ID_PREFIX}.campaign_performance",
    relation_name="mart_campaign_performance",
    domain_tag="marketing_campaigns",
    signature="534bca09ce00ab8ad7383a27c7191228",
    columns=_columns(
        ("campaign_id", "text"),
        ("member_type", "text"),
        ("campaign_name", "text"),
        ("campaign_type", "text"),
        ("channel", "text"),
        ("traffic_source", "text"),
        ("target_segment", "text"),
        ("campaign_status", "text"),
        ("ab_test_group", "text"),
        ("campaign_start_date", "date"),
        ("campaign_end_date", "date"),
        ("campaign_budget", "numeric"),
        ("total_spend", "numeric"),
        ("budget_remaining", "numeric"),
        ("impressions", "bigint"),
        ("clicks", "bigint"),
        ("ad_platform_conversions", "bigint"),
        ("web_event_count", "bigint"),
        ("session_count", "bigint"),
        ("engaged_customer_count", "bigint"),
        ("purchase_event_count", "bigint"),
        ("order_count", "bigint"),
        ("purchasing_customer_count", "bigint"),
        ("warehouse_conversion_count", "bigint"),
        ("attributed_revenue", "numeric"),
        ("net_sales", "numeric"),
        ("refund_amount", "numeric"),
        ("platform_attributed_revenue", "numeric"),
        ("warehouse_conversion_value", "numeric"),
        ("average_order_value", "numeric"),
        ("cancelled_order_count", "bigint"),
        ("cancelled_amount", "numeric"),
        ("returned_order_count", "bigint"),
        ("returned_amount", "numeric"),
        ("platform_roas", "numeric"),
        ("roas", "numeric"),
        ("click_through_rate_pct", "numeric"),
        ("cost_per_click", "numeric"),
        ("cost_per_order", "numeric"),
        ("session_to_order_conversion_rate_pct", "numeric"),
        ("avg_engagement_score", "numeric"),
        ("avg_purchase_probability", "numeric"),
    ),
    read_columns=(
        "campaign_id",
        "member_type",
        "campaign_name",
        "campaign_type",
        "channel",
        "traffic_source",
        "target_segment",
        "campaign_status",
        "ab_test_group",
        "campaign_start_date",
        "campaign_end_date",
        "campaign_budget",
        "total_spend",
        "budget_remaining",
        "impressions",
        "clicks",
        "ad_platform_conversions",
        "order_count",
        "purchasing_customer_count",
        "warehouse_conversion_count",
        "attributed_revenue",
        "net_sales",
        "refund_amount",
        "platform_attributed_revenue",
        "warehouse_conversion_value",
        "average_order_value",
        "cancelled_order_count",
        "cancelled_amount",
        "returned_order_count",
        "returned_amount",
        "platform_roas",
        "roas",
        "click_through_rate_pct",
        "cost_per_click",
        "cost_per_order",
    ),
    key_column="campaign_id",
)

PRODUCT_SALES_MART: Final[MartSpec] = MartSpec(
    source_id=f"{LAKEHOUSE_SOURCE_ID_PREFIX}.product_sales",
    relation_name="mart_product_sales",
    domain_tag="product_sales",
    signature="3c67e6af455dfa20a831caa9ea715f51",
    columns=_columns(
        ("product_id", "text"),
        ("member_type", "text"),
        ("product_name", "text"),
        ("category", "text"),
        ("brand", "text"),
        ("product_status", "text"),
        ("original_price", "numeric"),
        ("current_price", "numeric"),
        ("inventory_remaining", "integer"),
        ("order_count", "bigint"),
        ("purchasing_customer_count", "bigint"),
        ("units_sold", "bigint"),
        ("product_revenue", "numeric"),
        ("net_sales", "numeric"),
        ("refund_amount", "numeric"),
        ("average_selling_price", "numeric"),
        ("first_sold_timestamp", "timestamp with time zone"),
        ("last_sold_timestamp", "timestamp with time zone"),
        ("cancelled_units", "bigint"),
        ("returned_units", "bigint"),
        ("returned_amount", "numeric"),
        ("product_web_event_count", "bigint"),
        ("product_session_count", "bigint"),
        ("product_view_event_count", "bigint"),
        ("cart_event_count", "bigint"),
        ("purchase_event_count", "bigint"),
        ("product_conversion_rate_pct", "numeric"),
        ("avg_product_engagement_score", "numeric"),
        ("category_revenue_rank", "bigint"),
        ("category_revenue_share_pct", "numeric"),
    ),
    read_columns=(
        "product_id",
        "member_type",
        "product_name",
        "category",
        "brand",
        "product_status",
        "original_price",
        "current_price",
        "inventory_remaining",
        "order_count",
        "purchasing_customer_count",
        "units_sold",
        "product_revenue",
        "net_sales",
        "refund_amount",
        "average_selling_price",
        "first_sold_timestamp",
        "last_sold_timestamp",
        "cancelled_units",
        "returned_units",
        "returned_amount",
        "category_revenue_rank",
        "category_revenue_share_pct",
    ),
    key_column="product_id",
)

REVENUE_DAILY_MART: Final[MartSpec] = MartSpec(
    source_id=f"{LAKEHOUSE_SOURCE_ID_PREFIX}.revenue_daily",
    relation_name="mart_revenue_daily",
    domain_tag="daily_revenue",
    signature="c5d3c2f686e85881b588107fb1752edb",
    columns=_columns(
        ("revenue_date", "date"),
        ("day_name", "text"),
        ("day_of_week", "integer"),
        ("week_of_year", "integer"),
        ("month_number", "integer"),
        ("month_name", "text"),
        ("quarter_number", "integer"),
        ("year_number", "integer"),
        ("is_weekend", "boolean"),
        ("order_count", "bigint"),
        ("purchasing_customer_count", "bigint"),
        ("repeat_customer_count", "bigint"),
        ("item_count", "bigint"),
        ("gross_revenue", "numeric"),
        ("discount_amount", "numeric"),
        ("net_revenue", "numeric"),
        ("tax_amount", "numeric"),
        ("shipping_amount", "numeric"),
        ("total_amount", "numeric"),
        ("cancelled_order_count", "bigint"),
        ("cancelled_amount", "numeric"),
        ("returned_order_count", "bigint"),
        ("returned_amount", "numeric"),
        ("refund_amount", "numeric"),
        ("net_revenue_after_refunds", "numeric"),
        ("average_order_value", "numeric"),
        ("repeat_customer_rate_pct", "numeric"),
    ),
    read_columns=(
        "revenue_date",
        "day_name",
        "day_of_week",
        "week_of_year",
        "month_number",
        "month_name",
        "quarter_number",
        "year_number",
        "is_weekend",
        "order_count",
        "purchasing_customer_count",
        "repeat_customer_count",
        "item_count",
        "gross_revenue",
        "discount_amount",
        "net_revenue",
        "tax_amount",
        "shipping_amount",
        "total_amount",
        "cancelled_order_count",
        "cancelled_amount",
        "returned_order_count",
        "returned_amount",
        "refund_amount",
        "net_revenue_after_refunds",
        "average_order_value",
        "repeat_customer_rate_pct",
    ),
    key_column="revenue_date",
)

MARKETING_FUNNEL_MART: Final[MartSpec] = MartSpec(
    source_id=f"{LAKEHOUSE_SOURCE_ID_PREFIX}.marketing_funnel",
    relation_name="mart_marketing_funnel",
    domain_tag="marketing_funnel",
    signature="5fac13337da547dee67341e46cd0982c",
    columns=_columns(
        ("event_date", "date"),
        ("month_number", "integer"),
        ("month_name", "text"),
        ("quarter_number", "integer"),
        ("year_number", "integer"),
        ("channel_name", "text"),
        ("channel_group", "text"),
        ("campaign_id", "text"),
        ("member_type", "text"),
        ("campaign_name", "text"),
        ("campaign_type", "text"),
        ("traffic_source", "text"),
        ("target_segment", "text"),
        ("total_event_count", "bigint"),
        ("session_count", "bigint"),
        ("engaged_customer_count", "bigint"),
        ("awareness_event_count", "bigint"),
        ("consideration_event_count", "bigint"),
        ("product_view_event_count", "bigint"),
        ("cart_event_count", "bigint"),
        ("checkout_event_count", "bigint"),
        ("purchase_event_count", "bigint"),
        ("purchase_session_count", "bigint"),
        ("funnel_conversion_rate_pct", "numeric"),
        ("avg_engagement_score", "numeric"),
        ("avg_purchase_probability", "numeric"),
        ("avg_cart_abandonment_probability", "numeric"),
    ),
    read_columns=(),
    key_column=None,
)

CUSTOMER_360_MART: Final[MartSpec] = MartSpec(
    source_id=f"{LAKEHOUSE_SOURCE_ID_PREFIX}.customer_360",
    relation_name="mart_customer_360",
    domain_tag="customer_value",
    signature="b517cb043d2f8a438c1805922b0d3553",
    columns=_columns(
        ("customer_id", "text"),
        ("member_type", "text"),
        ("customer_name", "text"),
        ("email", "text"),
        ("gender", "text"),
        ("age", "integer"),
        ("membership_tier", "text"),
        ("loyalty_points", "integer"),
        ("preferred_language", "text"),
        ("customer_segment", "text"),
        ("is_prime_user", "boolean"),
        ("home_city", "text"),
        ("home_state", "text"),
        ("country", "text"),
        ("total_order_count", "bigint"),
        ("gross_revenue", "numeric"),
        ("total_discount_amount", "numeric"),
        ("lifetime_value", "numeric"),
        ("net_sales", "numeric"),
        ("refund_amount", "numeric"),
        ("average_order_value", "numeric"),
        ("cancelled_order_count", "bigint"),
        ("cancelled_amount", "numeric"),
        ("returned_order_count", "bigint"),
        ("returned_amount", "numeric"),
        ("total_units_purchased", "bigint"),
        ("product_categories_purchased", "bigint"),
        ("distinct_products_purchased", "bigint"),
        ("first_order_timestamp", "timestamp with time zone"),
        ("last_order_timestamp", "timestamp with time zone"),
        ("days_since_last_order", "integer"),
        ("repeat_purchase_signal", "boolean"),
        ("customer_value_segment", "text"),
        ("web_event_count", "bigint"),
        ("session_count", "bigint"),
        ("purchase_intent_event_count", "bigint"),
        ("customer_conversion_rate_pct", "numeric"),
        ("avg_engagement_score", "numeric"),
        ("avg_purchase_probability", "numeric"),
        ("avg_cart_abandonment_probability", "numeric"),
    ),
    read_columns=(
        "customer_id",
        "member_type",
        "customer_segment",
        "is_prime_user",
        "total_order_count",
        "gross_revenue",
        "total_discount_amount",
        "lifetime_value",
        "net_sales",
        "refund_amount",
        "average_order_value",
        "cancelled_order_count",
        "cancelled_amount",
        "returned_order_count",
        "returned_amount",
        "total_units_purchased",
        "product_categories_purchased",
        "distinct_products_purchased",
        "first_order_timestamp",
        "last_order_timestamp",
        "days_since_last_order",
        "repeat_purchase_signal",
        "customer_value_segment",
    ),
    key_column="customer_id",
)

LAKEHOUSE_MARTS: Final[tuple[MartSpec, ...]] = (
    CAMPAIGN_PERFORMANCE_MART,
    PRODUCT_SALES_MART,
    REVENUE_DAILY_MART,
    MARKETING_FUNNEL_MART,
    CUSTOMER_360_MART,
)

# The marts whose rows become records, in the order they are read.
LAKEHOUSE_ROW_MARTS: Final[tuple[MartSpec, ...]] = tuple(
    mart for mart in LAKEHOUSE_MARTS if mart.read_columns
)

KPI_SUMMARY_SOURCE_ID: Final[str] = f"{LAKEHOUSE_SOURCE_ID_PREFIX}.kpi_summary"
KPI_SUMMARY_SOURCE_ENTITY: Final[str] = "marts_kpi_summary"
KPI_SUMMARY_DOMAIN_TAG: Final[str] = "marketing_kpi_summary"
