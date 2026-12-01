"""Deterministic templates for the Batch-Lakehouse-Marketing-Analytics mart records.

Two kinds of record are rendered here: a row of a mart (a campaign, a product,
a day of revenue, a customer) and a summary computed by one of the fixed
statements of sources/project2_summaries.py.

What the text states, so that a figure is never read as something else:

- Every record says the date it is as of: the last day the lakehouse holds
  revenue for.
- Every amount is written with its currency.
- "Attributed revenue" is the lakehouse's own figure, net sales minus refunds
  of the orders that carry the campaign. "Return on ad spend (ROAS)" is that
  revenue divided by the ad spend. The figures the ad platform reports for
  itself are written beside them and named as the ad platform's.
- A campaign with no spend has no return on ad spend. The mart stores 0 for
  it; the text says the rate is not defined.
- The two placeholder rows a mart keeps are not a campaign, product or
  customer. Their text says what they hold instead, and they carry no entity
  id.
- A summary says what it covers: named campaigns only, every day of the
  period, and so on. A month the data covers only in part says so.

Every text stays within MAX_RECORD_WORDS, the chunk size of the index, so a
record is one chunk. A ranking split over two chunks would show "Rank 4" without
saying what it ranks. Wide rows and long rankings are therefore written with
the fields that matter most, and the campaign totals are two records.

The text is the same whether the record comes straight from the reader or has
been through the extract file, where a number or a date is text.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from typing import Any, Final

from project5_ai.chunking.chunker import WordChunkingConfig
from project5_ai.serialization import scalar_to_text
from project5_ai.sources.project2_marts import (
    CAMPAIGN_PERFORMANCE_MART,
    CUSTOMER_360_MART,
    KPI_SUMMARY_DOMAIN_TAG,
    LAKEHOUSE_CURRENCY,
    MEMBER_INVALID_REFERENCE,
    MEMBER_KNOWN,
    MEMBER_UNKNOWN,
    PRODUCT_SALES_MART,
    REVENUE_DAILY_MART,
)

LAKEHOUSE_NAME: Final[str] = "Batch-Lakehouse-Marketing-Analytics"
AS_OF_KEY: Final[str] = "as_of_date"
SUMMARY_KIND_KEY: Final[str] = "summary_kind"
NOT_DEFINED_NO_SPEND: Final[str] = "not defined (no ad spend)"
PERSONAL_FIELDS_SENTENCE: Final[str] = "Name, e-mail and membership tier are not indexed."
# The most words a record may have: the default chunk size of the pipeline
# (scripts/chunk_documents.py), so a record is one chunk.
MAX_RECORD_WORDS: Final[int] = WordChunkingConfig().chunk_size_words

# How a value is written: as it is, as an amount of money, or as a percentage.
PLAIN: Final[str] = "plain"
MONEY: Final[str] = "money"
PERCENT: Final[str] = "percent"
# An amount of money in a list, where the currency is stated once for the record.
AMOUNT: Final[str] = "amount"
AMOUNTS_SENTENCE: Final[str] = f"Amounts are in {LAKEHOUSE_CURRENCY}."

Field = tuple[str, str, str]
_WHOLE_NUMBER: Final[re.Pattern[str]] = re.compile(r"[0-9]{1,12}")


def text_of(value: Any) -> str | None:
    """Return stable text for a value, or None when it is null or blank."""
    if value is None:
        return None
    scalar = scalar_to_text(value)
    if scalar is not None:
        return scalar
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    return text or None


def number_of(value: Any) -> Decimal | None:
    """Return a value as a Decimal, or None when it is null or not a number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def written(value: Any, kind: str) -> str | None:
    """Return a value as the text of a sentence, by its kind."""
    text = text_of(value)
    if text is None:
        return None
    if kind == MONEY:
        return f"{LAKEHOUSE_CURRENCY} {text}"
    if kind == PERCENT:
        return f"{text} percent"
    if kind == AMOUNT:
        return text
    return text


def sentence(label: str, value: Any, kind: str = PLAIN) -> str | None:
    """Return a "Label: value." sentence, or None when the value is null."""
    text = written(value, kind)
    if text is None:
        return None
    ending = "" if text.endswith((".", "!", "?")) else "."
    return f"{label}: {text}{ending}"


def sentences(payload: Mapping[str, Any], fields: Sequence[Field]) -> list[str | None]:
    """Return one sentence per field that is present."""
    return [sentence(label, payload.get(key), kind) for label, key, kind in fields]


def join(parts: Sequence[str | None]) -> str:
    """Join the sentences that are present, in order."""
    return " ".join(part for part in parts if part)


def roas_sentence(label: str, payload: Mapping[str, Any], key: str, spend_key: str) -> str | None:
    """Return a return-on-ad-spend sentence that is honest about a spend of zero."""
    spend = number_of(payload.get(spend_key))
    if spend is not None and spend == 0:
        return f"{label}: {NOT_DEFINED_NO_SPEND}."
    return sentence(label, payload.get(key))


def opening(kind: str, record: Mapping[str, Any], payload: Mapping[str, Any]) -> list[str | None]:
    """Return the sentences every lakehouse record starts with."""
    record_id = text_of(record.get("source_record_id")) or "unknown"
    entity = text_of(record.get("source_entity")) or "unknown"
    return [
        f"{LAKEHOUSE_NAME} {kind} {record_id} from {entity}.",
        sentence("Domain tag", record.get("domain_tag")),
        sentence("As of date", payload.get(AS_OF_KEY)),
    ]


def entity_sentences(entity_type: str, payload: Mapping[str, Any], key: str) -> list[str | None]:
    """Return the sentence that names a known member by its id, such as "Campaign id: 10."

    It is the form the named-id check of the API looks for ("campaign 10" in a
    question). It is not written as "Entity type: ... Entity id: ...": those
    words belong to the anomaly platform's predictions, and on 1 Dec they took
    ranking weight from them when every lakehouse record carried them too.
    """
    value = text_of(payload.get(key))
    if payload.get("member_type") != MEMBER_KNOWN or value is None:
        return []
    if _WHOLE_NUMBER.fullmatch(value):
        value = str(int(value))
    return [sentence(f"{entity_type.capitalize()} id", value)]


def placeholder_sentence(thing: str, payload: Mapping[str, Any]) -> str | None:
    """Return what a placeholder row holds, or None for a named member."""
    member_type = payload.get("member_type")
    if member_type == MEMBER_UNKNOWN:
        return f"This row is not a {thing}: it holds the activity that carries no {thing}."
    if member_type == MEMBER_INVALID_REFERENCE:
        return (
            f"This row is not a {thing}: it holds the activity whose {thing} id is not in "
            f"the {thing} list."
        )
    return None


CAMPAIGN_FIELDS: Final[tuple[Field, ...]] = (
    ("Campaign name", "campaign_name", PLAIN),
    ("Campaign type", "campaign_type", PLAIN),
    ("Channel", "channel", PLAIN),
    ("Campaign status", "campaign_status", PLAIN),
    ("Start date", "campaign_start_date", PLAIN),
    ("End date", "campaign_end_date", PLAIN),
    ("Campaign budget", "campaign_budget", MONEY),
    ("Ad spend", "total_spend", MONEY),
    ("Impressions", "impressions", PLAIN),
    ("Clicks", "clicks", PLAIN),
    ("Click-through rate", "click_through_rate_pct", PERCENT),
    ("Cost per click", "cost_per_click", MONEY),
    ("Orders", "order_count", PLAIN),
    ("Attributed revenue (net sales minus refunds)", "attributed_revenue", MONEY),
    ("Refund amount", "refund_amount", MONEY),
    ("Average order value", "average_order_value", MONEY),
)
CAMPAIGN_FIELDS_AFTER_ROAS: Final[tuple[Field, ...]] = (
    ("Revenue the ad platform attributes to itself", "platform_attributed_revenue", MONEY),
    ("Cost per order", "cost_per_order", MONEY),
)


def render_campaign(record: Mapping[str, Any]) -> str:
    """Render one row of the campaign performance mart."""
    payload = _payload(record)
    return join(
        [
            *opening("campaign performance record", record, payload),
            *entity_sentences("campaign", payload, "campaign_id"),
            placeholder_sentence("campaign", payload),
            *sentences(payload, CAMPAIGN_FIELDS),
            roas_sentence("Return on ad spend (ROAS)", payload, "roas", "total_spend"),
            roas_sentence("ROAS the ad platform reports", payload, "platform_roas", "total_spend"),
            *sentences(payload, CAMPAIGN_FIELDS_AFTER_ROAS),
        ]
    )


PRODUCT_FIELDS: Final[tuple[Field, ...]] = (
    ("Product name", "product_name", PLAIN),
    ("Category", "category", PLAIN),
    ("Brand", "brand", PLAIN),
    ("Product status", "product_status", PLAIN),
    ("Current price", "current_price", MONEY),
    ("Inventory remaining", "inventory_remaining", PLAIN),
    ("Orders", "order_count", PLAIN),
    ("Purchasing customers", "purchasing_customer_count", PLAIN),
    ("Units sold", "units_sold", PLAIN),
    ("Product revenue (net sales minus refunds)", "product_revenue", MONEY),
    ("Refund amount", "refund_amount", MONEY),
    ("Average selling price", "average_selling_price", MONEY),
    ("Cancelled units", "cancelled_units", PLAIN),
    ("Returned units", "returned_units", PLAIN),
    ("Revenue rank in its category", "category_revenue_rank", PLAIN),
    ("Share of its category's revenue", "category_revenue_share_pct", PERCENT),
)


def render_product(record: Mapping[str, Any]) -> str:
    """Render one row of the product sales mart."""
    payload = _payload(record)
    return join(
        [
            *opening("product sales record", record, payload),
            *entity_sentences("product", payload, "product_id"),
            placeholder_sentence("product", payload),
            *sentences(payload, PRODUCT_FIELDS),
        ]
    )


REVENUE_DAY_FIELDS: Final[tuple[Field, ...]] = (
    ("Revenue date", "revenue_date", PLAIN),
    ("Day", "day_name", PLAIN),
    ("Month", "month_name", PLAIN),
    ("Year", "year_number", PLAIN),
    ("Quarter", "quarter_number", PLAIN),
    ("Week of year", "week_of_year", PLAIN),
    ("Weekend", "is_weekend", PLAIN),
    ("Orders", "order_count", PLAIN),
    ("Purchasing customers", "purchasing_customer_count", PLAIN),
    ("Repeat customers", "repeat_customer_count", PLAIN),
    ("Repeat customer rate", "repeat_customer_rate_pct", PERCENT),
    ("Items sold", "item_count", PLAIN),
    ("Gross revenue", "gross_revenue", MONEY),
    ("Discount amount", "discount_amount", MONEY),
    ("Net revenue", "net_revenue", MONEY),
    ("Tax amount", "tax_amount", MONEY),
    ("Shipping amount", "shipping_amount", MONEY),
    ("Total amount charged", "total_amount", MONEY),
    ("Cancelled orders", "cancelled_order_count", PLAIN),
    ("Cancelled amount", "cancelled_amount", MONEY),
    ("Returned orders", "returned_order_count", PLAIN),
    ("Returned amount", "returned_amount", MONEY),
    ("Refund amount", "refund_amount", MONEY),
    ("Net revenue after refunds", "net_revenue_after_refunds", MONEY),
    ("Average order value", "average_order_value", MONEY),
)


def render_revenue_day(record: Mapping[str, Any]) -> str:
    """Render one row of the daily revenue mart."""
    payload = _payload(record)
    return join(
        [
            *opening("daily revenue record", record, payload),
            *sentences(payload, REVENUE_DAY_FIELDS),
        ]
    )


CUSTOMER_FIELDS: Final[tuple[Field, ...]] = (
    ("Customer segment", "customer_segment", PLAIN),
    ("Customer value segment", "customer_value_segment", PLAIN),
    ("Prime customer", "is_prime_user", PLAIN),
    ("Orders", "total_order_count", PLAIN),
    ("Lifetime value (net sales minus refunds)", "lifetime_value", MONEY),
    ("Refund amount", "refund_amount", MONEY),
    ("Average order value", "average_order_value", MONEY),
    ("Cancelled orders", "cancelled_order_count", PLAIN),
    ("Returned orders", "returned_order_count", PLAIN),
    ("Units purchased", "total_units_purchased", PLAIN),
    ("Product categories purchased", "product_categories_purchased", PLAIN),
    ("Distinct products purchased", "distinct_products_purchased", PLAIN),
    ("First order at", "first_order_timestamp", PLAIN),
    ("Last order at", "last_order_timestamp", PLAIN),
    ("Days since last order", "days_since_last_order", PLAIN),
    ("Repeat purchaser", "repeat_purchase_signal", PLAIN),
)


def render_customer(record: Mapping[str, Any]) -> str:
    """Render one row of the customer mart. It holds no personal field."""
    payload = _payload(record)
    return join(
        [
            *opening("customer value record", record, payload),
            *entity_sentences("customer", payload, "customer_id"),
            placeholder_sentence("customer", payload),
            *sentences(payload, CUSTOMER_FIELDS),
            PERSONAL_FIELDS_SENTENCE,
        ]
    )


def _payload(record: Mapping[str, Any]) -> Mapping[str, Any]:
    payload = record.get("payload", {})
    return payload if isinstance(payload, Mapping) else {}


def _rows(payload: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    rows = payload.get("rows")
    if not isinstance(rows, list | tuple):
        return []
    return [row for row in rows if isinstance(row, Mapping)]


def _ranked(rows: Sequence[Mapping[str, Any]], line: Callable[[Mapping[str, Any]], str]) -> str:
    """Return "Rank 1: ... Rank 2: ..." for the rows of a ranking, in order."""
    return " ".join(f"Rank {number}: {line(row)}" for number, row in enumerate(rows, start=1))


def _listed(parts: Sequence[str | None]) -> str:
    return ", ".join(part for part in parts if part) + "."


def _pair(label: str, value: Any, kind: str = PLAIN) -> str | None:
    text = written(value, kind)
    return None if text is None else f"{label} {text}"


def _row_roas(row: Mapping[str, Any]) -> str | None:
    spend = number_of(row.get("total_spend"))
    if spend is not None and spend == 0:
        return f"ROAS {NOT_DEFINED_NO_SPEND}"
    return _pair("ROAS", row.get("roas"))


def _campaign_name(row: Mapping[str, Any]) -> str:
    name = text_of(row.get("campaign_name")) or "unnamed"
    return f"campaign {text_of(row.get('campaign_id'))} ({name})"


def _summary_opening(
    title: str, record: Mapping[str, Any], payload: Mapping[str, Any]
) -> list[str | None]:
    record_id = text_of(record.get("source_record_id")) or "unknown"
    return [
        f"{LAKEHOUSE_NAME} KPI summary {record_id}: {title}.",
        sentence("Domain tag", record.get("domain_tag")),
        sentence("As of date", payload.get(AS_OF_KEY)),
    ]


def _first_row(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    return (_rows(payload) or [{}])[0]


NAMED_CAMPAIGNS_SCOPE: Final[str] = (
    "Named campaigns only: orders with no campaign or an unknown campaign id are left out."
)
NAMED_CAMPAIGNS_ONLY: Final[str] = "Named campaigns only."


def render_campaign_totals(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    row = _first_row(payload)
    return join(
        [
            *_summary_opening("marketing campaign totals", record, payload),
            "Overall marketing campaign performance, the totals of all named campaigns.",
            NAMED_CAMPAIGNS_SCOPE,
            sentence("Campaigns", row.get("campaign_count")),
            sentence("Campaigns with ad spend", row.get("campaign_with_spend_count")),
            sentence("Total campaign budget", row.get("campaign_budget"), MONEY),
            sentence("Total ad spend", row.get("total_spend"), MONEY),
            sentence("Total attributed revenue", row.get("attributed_revenue"), MONEY),
            roas_sentence("Overall return on ad spend (ROAS)", row, "roas", "total_spend"),
            sentence("Total impressions", row.get("impressions")),
            sentence("Total clicks", row.get("clicks")),
            sentence("Overall click-through rate", row.get("click_through_rate_pct"), PERCENT),
            sentence("Overall cost per click", row.get("cost_per_click"), MONEY),
            sentence("Orders", row.get("order_count")),
            sentence("Overall cost per order", row.get("cost_per_order"), MONEY),
            roas_sentence("ROAS the ad platform reports", row, "platform_roas", "total_spend"),
            "Rates are computed from the totals.",
        ]
    )


def render_campaign_attribution(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    row = _first_row(payload)
    return join(
        [
            *_summary_opening("revenue by campaign attribution", record, payload),
            "The revenue of all orders split by campaign attribution: named campaigns, no "
            "campaign, or a campaign id that is not in the campaign list.",
            sentence("Total revenue of all orders", row.get("all_rows_revenue"), MONEY),
            sentence(
                "Revenue through named campaigns", row.get("attributed_revenue"), MONEY
            ),
            sentence("Revenue of orders with no campaign", row.get("no_campaign_revenue"), MONEY),
            sentence(
                "Revenue of orders with an unknown campaign id",
                row.get("invalid_reference_revenue"),
                MONEY,
            ),
            sentence("Orders with no campaign", row.get("no_campaign_order_count")),
            sentence(
                "Orders with an unknown campaign id", row.get("invalid_reference_order_count")
            ),
            sentence(
                "Ad spend on an unknown campaign id", row.get("invalid_reference_spend"), MONEY
            ),
        ]
    )


def _by_revenue(row: Mapping[str, Any]) -> str:
    return _listed(
        [
            _campaign_name(row),
            _pair("attributed revenue", row.get("attributed_revenue"), AMOUNT),
            _row_roas(row),
        ]
    )


def _by_roas(row: Mapping[str, Any]) -> str:
    return _listed(
        [
            _campaign_name(row),
            _row_roas(row),
            _pair("revenue", row.get("attributed_revenue"), AMOUNT),
            _pair("spend", row.get("total_spend"), AMOUNT),
        ]
    )


def _by_clicks(row: Mapping[str, Any]) -> str:
    return _listed(
        [
            _campaign_name(row),
            _pair("clicks", row.get("clicks")),
            _pair("impressions", row.get("impressions")),
        ]
    )


def _by_spend(row: Mapping[str, Any]) -> str:
    return _listed(
        [
            _campaign_name(row),
            _pair("ad spend", row.get("total_spend"), AMOUNT),
            _row_roas(row),
        ]
    )


CAMPAIGN_RANKINGS: Final[dict[str, tuple[str, str, Callable[[Mapping[str, Any]], str]]]] = {
    "campaigns_top_revenue": (
        "top campaigns by attributed revenue",
        "In order of attributed revenue, top first.",
        _by_revenue,
    ),
    "campaigns_top_roas": (
        "top campaigns by return on ad spend (ROAS)",
        "In order of ROAS, top first; campaigns with no ad spend are left out.",
        _by_roas,
    ),
    "campaigns_lowest_roas": (
        "campaigns with the lowest return on ad spend (ROAS)",
        "In order of ROAS, lowest first; campaigns with no ad spend are left out.",
        _by_roas,
    ),
    "campaigns_top_clicks": (
        "top campaigns by clicks",
        "In order of clicks, top first.",
        _by_clicks,
    ),
    "campaigns_top_spend": (
        "top campaigns by ad spend",
        "In order of ad spend, top first.",
        _by_spend,
    ),
}


def render_campaign_ranking(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    title, lead, line = CAMPAIGN_RANKINGS[str(payload.get(SUMMARY_KIND_KEY))]
    return join(
        [
            *_summary_opening(title, record, payload),
            lead,
            NAMED_CAMPAIGNS_ONLY,
            AMOUNTS_SENTENCE,
            _ranked(_rows(payload), line),
        ]
    )


def render_campaign_channel(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    row = _first_row(payload)
    channel = text_of(row.get("channel")) or "unknown"
    return join(
        [
            *_summary_opening(f"marketing channel {channel}", record, payload),
            f"The totals of the named campaigns of the channel {channel}.",
            sentence("Campaigns", row.get("campaign_count")),
            sentence("Campaign budget", row.get("campaign_budget"), MONEY),
            sentence("Ad spend", row.get("total_spend"), MONEY),
            sentence("Attributed revenue", row.get("attributed_revenue"), MONEY),
            roas_sentence("Return on ad spend (ROAS)", row, "roas", "total_spend"),
            sentence("Impressions", row.get("impressions")),
            sentence("Clicks", row.get("clicks")),
            sentence("Click-through rate", row.get("click_through_rate_pct"), PERCENT),
            sentence("Cost per click", row.get("cost_per_click"), MONEY),
            sentence("Orders", row.get("order_count")),
            sentence("Cost per order", row.get("cost_per_order"), MONEY),
            roas_sentence("ROAS the ad platform reports", row, "platform_roas", "total_spend"),
        ]
    )


def render_campaign_channels_compared(record: Mapping[str, Any]) -> str:
    payload = _payload(record)

    def line(row: Mapping[str, Any]) -> str:
        return _listed(
            [
                text_of(row.get("channel")),
                _pair("revenue", row.get("attributed_revenue"), AMOUNT),
                _pair("spend", row.get("total_spend"), AMOUNT),
                _row_roas(row),
            ]
        )

    return join(
        [
            *_summary_opening("marketing channels compared", record, payload),
            "All marketing channels in order of attributed revenue, top first.",
            NAMED_CAMPAIGNS_ONLY,
            AMOUNTS_SENTENCE,
            _ranked(_rows(payload), line),
        ]
    )


def render_campaign_statuses(record: Mapping[str, Any]) -> str:
    payload = _payload(record)

    def line(row: Mapping[str, Any]) -> str:
        return _listed(
            [
                f"{text_of(row.get('campaign_status'))}: {text_of(row.get('campaign_count'))} "
                "campaigns",
                _pair("budget", row.get("campaign_budget"), AMOUNT),
                _pair("ad spend", row.get("total_spend"), AMOUNT),
                _pair("revenue", row.get("attributed_revenue"), AMOUNT),
            ]
        )

    return join(
        [
            *_summary_opening("campaigns by status", record, payload),
            "Named campaigns by campaign status.",
            AMOUNTS_SENTENCE,
            " ".join(line(row) for row in _rows(payload)),
        ]
    )


REVENUE_PERIOD_FIELDS: Final[tuple[Field, ...]] = (
    ("First day", "first_date", PLAIN),
    ("Last day", "last_date", PLAIN),
    ("Days with data", "day_count", PLAIN),
    ("Orders", "order_count", PLAIN),
    ("Items sold", "item_count", PLAIN),
    ("Gross revenue", "gross_revenue", MONEY),
    ("Discount amount", "discount_amount", MONEY),
    ("Net revenue", "net_revenue", MONEY),
    ("Refund amount", "refund_amount", MONEY),
    ("Net revenue after refunds", "net_revenue_after_refunds", MONEY),
    ("Average order value", "average_order_value", MONEY),
    ("Cancelled orders", "cancelled_order_count", PLAIN),
    ("Returned orders", "returned_order_count", PLAIN),
)


def render_revenue_totals(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    return join(
        [
            *_summary_opening("revenue and orders of the whole period", record, payload),
            "Total revenue and total orders of all days the lakehouse holds. Orders leave "
            "out cancelled orders.",
            *sentences(_first_row(payload), REVENUE_PERIOD_FIELDS),
        ]
    )


def render_revenue_month(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    row = _first_row(payload)
    month = f"{text_of(row.get('month_name'))} {text_of(row.get('year_number'))}"
    part = None
    if payload.get("is_part_month") is True:
        part = "The data covers only part of this month, so its totals are not a full month's."
    return join(
        [
            *_summary_opening(f"revenue of {month}", record, payload),
            part,
            *sentences(row, REVENUE_PERIOD_FIELDS),
        ]
    )


def render_revenue_days(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    best = payload.get(SUMMARY_KIND_KEY) == "revenue_best_days"
    title = "top days by net revenue" if best else "lowest days by net revenue"
    lead = (
        "In order of net revenue, top first." if best else "In order of net revenue, lowest first."
    )

    def line(row: Mapping[str, Any]) -> str:
        return _listed(
            [
                f"{text_of(row.get('revenue_date'))} ({text_of(row.get('day_name'))})",
                _pair("net revenue", row.get("net_revenue"), AMOUNT),
                _pair("orders", row.get("order_count")),
            ]
        )

    return join(
        [
            *_summary_opening(title, record, payload),
            lead,
            AMOUNTS_SENTENCE,
            _ranked(_rows(payload), line),
        ]
    )


FUNNEL_FIELDS: Final[tuple[Field, ...]] = (
    ("First day", "first_date", PLAIN),
    ("Last day", "last_date", PLAIN),
    ("Web events", "total_event_count", PLAIN),
    ("Sessions", "session_count", PLAIN),
    ("Awareness events", "awareness_event_count", PLAIN),
    ("Consideration events", "consideration_event_count", PLAIN),
    ("Product view events", "product_view_event_count", PLAIN),
    ("Add to cart events", "cart_event_count", PLAIN),
    ("Checkout events", "checkout_event_count", PLAIN),
    ("Purchase events", "purchase_event_count", PLAIN),
    ("Sessions with a purchase", "purchase_session_count", PLAIN),
    ("Funnel conversion rate", "funnel_conversion_rate_pct", PERCENT),
)
FUNNEL_RATE_SENTENCE: Final[str] = (
    "The funnel conversion rate is the sessions with a purchase divided by the sessions."
)


def render_funnel_totals(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    return join(
        [
            *_summary_opening("marketing funnel totals", record, payload),
            "The whole marketing funnel, from awareness to purchase, over all channels.",
            *sentences(_first_row(payload), FUNNEL_FIELDS),
            FUNNEL_RATE_SENTENCE,
        ]
    )


def render_funnel_channel(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    row = _first_row(payload)
    channel = text_of(row.get("channel_name")) or "unknown"
    return join(
        [
            *_summary_opening(f"marketing funnel of channel {channel}", record, payload),
            sentence("Channel group", row.get("channel_group")),
            *sentences(row, FUNNEL_FIELDS),
            FUNNEL_RATE_SENTENCE,
        ]
    )


def render_funnel_channels_compared(record: Mapping[str, Any]) -> str:
    payload = _payload(record)

    def line(row: Mapping[str, Any]) -> str:
        return _listed(
            [
                text_of(row.get("channel_name")),
                _pair("sessions", row.get("session_count")),
                _pair("conversion rate", row.get("funnel_conversion_rate_pct"), PERCENT),
            ]
        )

    return join(
        [
            *_summary_opening("marketing funnel channels compared", record, payload),
            "All channels of the marketing funnel in order of sessions, top first, with the "
            "funnel conversion rate.",
            _ranked(_rows(payload), line),
        ]
    )


def render_product_ranking(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    by_revenue = payload.get(SUMMARY_KIND_KEY) == "products_top_revenue"
    title = "top products by revenue" if by_revenue else "top products by units sold"
    lead = (
        "In order of product revenue, top first."
        if by_revenue
        else "In order of units sold, top first."
    )

    def line(row: Mapping[str, Any]) -> str:
        name = text_of(row.get("product_name")) or "unnamed"
        return _listed(
            [
                f"product {text_of(row.get('product_id'))} ({name})",
                text_of(row.get("category")),
                _pair("revenue", row.get("product_revenue"), AMOUNT),
                _pair("units", row.get("units_sold")),
            ]
        )

    return join(
        [
            *_summary_opening(title, record, payload),
            lead,
            AMOUNTS_SENTENCE,
            _ranked(_rows(payload), line),
        ]
    )


CATEGORY_FIELDS: Final[tuple[Field, ...]] = (
    ("Products", "product_count", PLAIN),
    ("Units sold", "units_sold", PLAIN),
    ("Product revenue (net sales minus refunds)", "product_revenue", MONEY),
    ("Net sales", "net_sales", MONEY),
    ("Refund amount", "refund_amount", MONEY),
    ("Share of all product revenue", "revenue_share_pct", PERCENT),
)


def render_product_category(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    row = _first_row(payload)
    category = text_of(row.get("category")) or "unknown"
    return join(
        [
            *_summary_opening(f"product category {category}", record, payload),
            f"The sales of the product category {category}.",
            *sentences(row, CATEGORY_FIELDS),
        ]
    )


def render_product_categories_compared(record: Mapping[str, Any]) -> str:
    payload = _payload(record)

    def line(row: Mapping[str, Any]) -> str:
        return _listed(
            [
                text_of(row.get("category")),
                _pair("revenue", row.get("product_revenue"), AMOUNT),
                _pair("share", row.get("revenue_share_pct"), PERCENT),
            ]
        )

    return join(
        [
            *_summary_opening("product categories compared", record, payload),
            "All product categories in order of product revenue, top first.",
            AMOUNTS_SENTENCE,
            _ranked(_rows(payload), line),
        ]
    )


CUSTOMER_GROUP_FIELDS: Final[tuple[Field, ...]] = (
    ("Customers", "customer_count", PLAIN),
    ("Customers with at least one order", "purchasing_customer_count", PLAIN),
    ("Orders", "total_order_count", PLAIN),
    ("Total lifetime value", "lifetime_value", MONEY),
    ("Average lifetime value of a customer", "average_lifetime_value", MONEY),
    (
        "Average lifetime value of a customer with at least one order",
        "average_lifetime_value_of_purchasers",
        MONEY,
    ),
)
ALL_CUSTOMERS_SCOPE: Final[str] = (
    "It covers all customers of the lakehouse. Lifetime value is net sales minus refunds."
)
CUSTOMER_GROUPING_TITLES: Final[dict[str, str]] = {
    "tier": "membership tier",
    "value_segment": "customer value segment",
    "customer_segment": "customer segment",
}


def render_customer_totals(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    return join(
        [
            *_summary_opening("all customers", record, payload),
            "The number of customers and their lifetime value.",
            ALL_CUSTOMERS_SCOPE,
            *sentences(_first_row(payload), CUSTOMER_GROUP_FIELDS),
        ]
    )


def render_customer_grouping(record: Mapping[str, Any]) -> str:
    payload = _payload(record)
    title = CUSTOMER_GROUPING_TITLES.get(str(payload.get("grouping_name")), "group")

    def line(row: Mapping[str, Any]) -> str:
        return _listed(
            [
                f"{text_of(row.get('group_value'))}: {text_of(row.get('customer_count'))} "
                "customers",
                _pair("lifetime value", row.get("lifetime_value"), AMOUNT),
                _pair("average", row.get("average_lifetime_value"), AMOUNT),
            ]
        )

    return join(
        [
            *_summary_opening(f"customers by {title}", record, payload),
            f"Customers and lifetime value of each {title}.",
            ALL_CUSTOMERS_SCOPE,
            AMOUNTS_SENTENCE,
            " ".join(line(row) for row in _rows(payload)),
        ]
    )


SUMMARY_RENDERERS: Final[dict[str, Callable[[Mapping[str, Any]], str]]] = {
    "campaign_totals": render_campaign_totals,
    "campaign_attribution": render_campaign_attribution,
    **{kind: render_campaign_ranking for kind in CAMPAIGN_RANKINGS},
    "campaign_channel": render_campaign_channel,
    "campaign_channels_compared": render_campaign_channels_compared,
    "campaign_statuses": render_campaign_statuses,
    "revenue_totals": render_revenue_totals,
    "revenue_month": render_revenue_month,
    "revenue_best_days": render_revenue_days,
    "revenue_lowest_days": render_revenue_days,
    "funnel_totals": render_funnel_totals,
    "funnel_channel": render_funnel_channel,
    "funnel_channels_compared": render_funnel_channels_compared,
    "products_top_revenue": render_product_ranking,
    "products_top_units": render_product_ranking,
    "product_category": render_product_category,
    "product_categories_compared": render_product_categories_compared,
    "customer_totals": render_customer_totals,
    "customer_grouping": render_customer_grouping,
}


def render_summary(record: Mapping[str, Any]) -> str:
    """Render one KPI summary record by its kind."""
    kind = _payload(record).get(SUMMARY_KIND_KEY)
    renderer = SUMMARY_RENDERERS.get(str(kind))
    if renderer is None:
        raise ValueError(f"unknown lakehouse summary kind: {kind!r}")
    return renderer(record)


LAKEHOUSE_RENDERERS: Final[dict[str, Callable[[Mapping[str, Any]], str]]] = {
    CAMPAIGN_PERFORMANCE_MART.domain_tag: render_campaign,
    PRODUCT_SALES_MART.domain_tag: render_product,
    REVENUE_DAILY_MART.domain_tag: render_revenue_day,
    CUSTOMER_360_MART.domain_tag: render_customer,
    KPI_SUMMARY_DOMAIN_TAG: render_summary,
}
