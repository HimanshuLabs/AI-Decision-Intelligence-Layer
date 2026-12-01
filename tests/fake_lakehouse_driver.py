"""A stand-in for the psycopg driver that holds a small lakehouse, used only by tests.

Tests copy this file to <directory>/psycopg/__init__.py and put the directory
first on PYTHONPATH, or load it as a module and call connect. It opens no
socket and no file.

Unlike the stand-in of the anomaly platform, this one runs SQL. The marts are
tables of an in-memory SQLite database attached under the name marts, filled
with the rows below, and every statement the reader issues is run by SQLite
with its exact text; only the parameter mark is replaced. So the summary
statements are tested as SQL: their filters, their sums, their rates and
their order.

SQLite is not PostgreSQL. It has no numeric type, so an amount comes back as a
float and is turned into a Decimal here, as the real driver returns one; the
amounts below are chosen so that their sums are exact. Dates and timestamps
are stored as ISO text and turned back. What this proves is the logic of the
statements; it does not prove their speed or their plan on the lakehouse.

The customer rows carry personal values that all start with LEAK_MARKER. No
test may ever find that marker in anything the reader or the pipeline writes.

Environment variables choose the failure to simulate: FAKE_LH_FAIL (connect,
drift, no_revenue, bad_member, wide_mart).
"""

from __future__ import annotations

import os
import sqlite3
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

from project5_ai.sources.project2_marts import (
    CAMPAIGN_PERFORMANCE_MART,
    CUSTOMER_360_MART,
    LAKEHOUSE_MARTS,
    MARKETING_FUNNEL_MART,
    PRODUCT_SALES_MART,
    REVENUE_DAILY_MART,
    MartSpec,
)
from project5_ai.sources.project4_reader import CATALOG_STATEMENT

__version__ = "0.0.0-test-stand-in"
IsolationLevel = SimpleNamespace(REPEATABLE_READ="repeatable read")
LEAK_MARKER = "personal-value"
CREDENTIAL_MARKER = "hunter2-value"
LEAKY_MESSAGE = (
    "connection to server at 127.0.0.1, port 5434 failed: FATAL: authentication "
    "failed for user p2_reader " + CREDENTIAL_MARKER
)
REFUSED_KEYWORDS = frozenset({"pass" + "word", "passfile", "conninfo", "dsn"})
FIRST_DAY = date(2026, 1, 30)
DAY_COUNT = 32  # 30 and 31 January, all of February, 1 and 2 March
LAST_DAY = FIRST_DAY + timedelta(days=DAY_COUNT - 1)
SOLD_AT = datetime(2026, 2, 3, 4, 5, 6, tzinfo=UTC)

# id, member_type, name, channel, status, budget, spend, impressions, clicks, orders, revenue,
# platform revenue
CAMPAIGNS: tuple[tuple[Any, ...], ...] = (
    ("10", "known", "Spring Sale", "facebook", "completed", 1000, 800, 40000, 2000, 40, 2400, 2000),
    ("11", "known", "Search Brand", "google", "active", 500, 200, 10000, 1000, 30, 1000, 900),
    ("12", "known", "Insta Reels", "facebook", "active", 600, 400, 30000, 600, 10, 200, 500),
    ("13", "known", "Newsletter", "email", "completed", 100, 100, 5000, 500, 20, 500, 450),
    ("14", "known", "Summer Teaser", "email", "planned", 300, 0, 0, 0, 0, 0, 0),
    ("15", "known", "Partner Push", "affiliate", "paused", 200, 100, 2000, 100, 2, 50, 80),
    ("UNKNOWN", "unknown_member", "Unknown", "Unknown", "Unknown", 0, 0, 0, 0, 500, 9000, 0),
    (
        "INVALID",
        "invalid_reference",
        "Invalid reference",
        "Invalid reference",
        "Invalid reference",
        0,
        50,
        1000,
        10,
        5,
        300,
        0,
    ),
)

# id, member_type, name, category, brand, status, units, orders, revenue, net sales, refunds
PRODUCTS: tuple[tuple[Any, ...], ...] = (
    ("101", "known", "Trail Shoe", "Footwear", "Northpeak", "active", 50, 45, 5000, 5200, 200),
    ("102", "known", "City Sneaker", "Footwear", "Urbano", "active", 80, 70, 4000, 4000, 0),
    ("103", "known", "Rain Jacket", "Outerwear", "Northpeak", "active", 20, 20, 6000, 6500, 500),
    ("104", "known", "Wool Cap", "Outerwear", "Hearth", "discontinued", 10, 10, 250, 250, 0),
    ("105", "known", "Desk Lamp", "Home", "Lumen", "active", 0, 0, 0, 0, 0),
    ("UNKNOWN", "unknown_member", "Unknown", "Unknown", "Unknown", "Unknown", 3, 3, 90, 90, 0),
    (
        "INVALID",
        "invalid_reference",
        "Invalid reference",
        "Invalid reference",
        "Invalid reference",
        "Invalid reference",
        1,
        1,
        30,
        30,
        0,
    ),
)

# id, member_type, tier, segment, value segment, orders, lifetime value
CUSTOMERS: tuple[tuple[Any, ...], ...] = (
    ("4", "known", "Gold", "Student", "High Value", 9, 900),
    ("5", "known", "Gold", "Student", "High Value", 4, 400),
    ("6", "known", "Silver", "Enterprise", "Low Value", 1, 100),
    ("7", "known", "Silver", "Student", "No Purchase Yet", 0, 0),
    ("1054", "known", "Bronze", "Enterprise", "Medium Value", 2, 200),
    ("1055", "known", "Bronze", "Student", "Medium Value", 3, 300),
    ("20000", "known", "Gold", "Enterprise", "High Value", 5, 600),
    ("UNKNOWN", "unknown_member", "Unknown", "Unknown", "No Purchase Yet", 0, 0),
    ("INVALID", "invalid_reference", "Invalid ref", "Invalid ref", "High Value", 7, 700),
)

# day offset, channel group, channel, campaign id, member_type, events, sessions,
# purchase sessions
FUNNEL: tuple[tuple[Any, ...], ...] = (
    (0, "Social", "facebook", "10", "known", 400, 200, 20),
    (1, "Social", "facebook", "12", "known", 200, 100, 5),
    (1, "Search", "google", "11", "known", 300, 100, 25),
    (2, "Email", "email", "13", "known", 100, 50, 10),
    (3, "Other", "organic", "UNKNOWN", "unknown_member", 600, 300, 30),
    (4, "Other", "unknown_channel", "UNKNOWN", "unknown_member", 50, 50, 0),
)


def _blank(mart: MartSpec) -> dict[str, Any]:
    """Return a row of a mart with a zero, an empty text or a null in every column."""
    row: dict[str, Any] = {}
    for column in mart.columns:
        if column.data_type in ("bigint", "integer", "numeric"):
            row[column.name] = 0
        elif column.data_type == "boolean":
            row[column.name] = False
        elif column.data_type == "text":
            row[column.name] = ""
        else:
            row[column.name] = None
    return row


def _rate(top: float, bottom: float, digits: int, factor: float = 1.0) -> float:
    return round(top * factor / bottom, digits) if bottom else 0.0


def campaign_rows() -> list[dict[str, Any]]:
    rows = []
    for (
        campaign_id,
        member_type,
        name,
        channel,
        status,
        budget,
        spend,
        impressions,
        clicks,
        orders,
        revenue,
        platform_revenue,
    ) in CAMPAIGNS:
        if os.environ.get("FAKE_LH_FAIL") == "bad_member" and campaign_id == "11":
            member_type = "surprise"
        row = _blank(CAMPAIGN_PERFORMANCE_MART)
        row.update(
            campaign_id=campaign_id,
            member_type=member_type,
            campaign_name=name,
            campaign_type="conversion",
            channel=channel,
            traffic_source=channel,
            target_segment="all",
            campaign_status=status,
            ab_test_group="A",
            campaign_start_date=FIRST_DAY,
            campaign_end_date=LAST_DAY,
            campaign_budget=float(budget),
            total_spend=float(spend),
            budget_remaining=float(budget - spend),
            impressions=impressions,
            clicks=clicks,
            order_count=orders,
            purchasing_customer_count=orders,
            attributed_revenue=float(revenue),
            net_sales=float(revenue),
            platform_attributed_revenue=float(platform_revenue),
            average_order_value=_rate(revenue, orders, 2),
            platform_roas=_rate(platform_revenue, spend, 4),
            roas=_rate(revenue, spend, 4),
            click_through_rate_pct=_rate(clicks, impressions, 2, 100.0),
            cost_per_click=_rate(spend, clicks, 4),
            cost_per_order=_rate(spend, orders, 4),
        )
        rows.append(row)
    return rows


def product_rows() -> list[dict[str, Any]]:
    rows = []
    for (
        product_id,
        member_type,
        name,
        category,
        brand,
        status,
        units,
        orders,
        revenue,
        net_sales,
        refunds,
    ) in PRODUCTS:
        row = _blank(PRODUCT_SALES_MART)
        row.update(
            product_id=product_id,
            member_type=member_type,
            product_name=name,
            category=category,
            brand=brand,
            product_status=status,
            original_price=120.0,
            current_price=100.0,
            inventory_remaining=7,
            order_count=orders,
            purchasing_customer_count=orders,
            units_sold=units,
            product_revenue=float(revenue),
            net_sales=float(net_sales),
            refund_amount=float(refunds),
            average_selling_price=100.0,
            first_sold_timestamp=SOLD_AT if units else None,
            last_sold_timestamp=SOLD_AT + timedelta(days=9) if units else None,
            category_revenue_rank=1,
            category_revenue_share_pct=50.0,
        )
        rows.append(row)
    return rows


def revenue_rows() -> list[dict[str, Any]]:
    rows = []
    for offset in range(DAY_COUNT):
        day = FIRST_DAY + timedelta(days=offset)
        orders = 10 + offset
        net = 100.0 * orders
        refund = 25.0 if offset % 4 == 0 else 0.0
        row = _blank(REVENUE_DAILY_MART)
        row.update(
            revenue_date=day,
            day_name=day.strftime("%A"),
            day_of_week=day.isoweekday(),
            week_of_year=day.isocalendar().week,
            month_number=day.month,
            month_name=day.strftime("%B"),
            quarter_number=(day.month - 1) // 3 + 1,
            year_number=day.year,
            is_weekend=day.isoweekday() >= 6,
            order_count=orders,
            purchasing_customer_count=orders,
            repeat_customer_count=2,
            item_count=orders * 2,
            gross_revenue=net + 50.0,
            discount_amount=50.0,
            net_revenue=net,
            tax_amount=0.0,
            shipping_amount=0.0,
            total_amount=net,
            cancelled_order_count=1,
            returned_order_count=1 if refund else 0,
            refund_amount=refund,
            net_revenue_after_refunds=net - refund,
            average_order_value=100.0,
            repeat_customer_rate_pct=_rate(2, orders, 2, 100.0),
        )
        rows.append(row)
    if os.environ.get("FAKE_LH_FAIL") == "no_revenue":
        return []
    return rows


def funnel_rows() -> list[dict[str, Any]]:
    rows = []
    for offset, group, channel, campaign_id, member_type, events, sessions, purchases in FUNNEL:
        day = FIRST_DAY + timedelta(days=offset)
        row = _blank(MARKETING_FUNNEL_MART)
        row.update(
            event_date=day,
            month_number=day.month,
            month_name=day.strftime("%B"),
            quarter_number=1,
            year_number=day.year,
            channel_name=channel,
            channel_group=group,
            campaign_id=campaign_id,
            member_type=member_type,
            campaign_name="",
            total_event_count=events,
            session_count=sessions,
            awareness_event_count=events // 2,
            consideration_event_count=events // 4,
            product_view_event_count=events // 5,
            cart_event_count=events // 10,
            checkout_event_count=events // 20,
            purchase_event_count=purchases,
            purchase_session_count=purchases,
            funnel_conversion_rate_pct=_rate(purchases, sessions, 2, 100.0),
        )
        rows.append(row)
    return rows


def customer_rows() -> list[dict[str, Any]]:
    rows = []
    for customer_id, member_type, tier, segment, value_segment, orders, lifetime in CUSTOMERS:
        row = _blank(CUSTOMER_360_MART)
        row.update(
            customer_id=customer_id,
            member_type=member_type,
            customer_name=f"{LEAK_MARKER} name {customer_id}",
            email=f"{LEAK_MARKER}-{customer_id}@example.invalid",
            gender=f"{LEAK_MARKER} gender",
            age=41,
            membership_tier=tier,
            loyalty_points=777,
            preferred_language=f"{LEAK_MARKER} language",
            customer_segment=segment,
            is_prime_user=orders > 3,
            home_city=f"{LEAK_MARKER} city",
            home_state=f"{LEAK_MARKER} state",
            country=f"{LEAK_MARKER} country",
            total_order_count=orders,
            gross_revenue=float(lifetime),
            lifetime_value=float(lifetime),
            net_sales=float(lifetime),
            average_order_value=_rate(lifetime, orders, 2),
            first_order_timestamp=SOLD_AT if orders else None,
            last_order_timestamp=SOLD_AT + timedelta(days=3) if orders else None,
            days_since_last_order=5 if orders else None,
            repeat_purchase_signal=orders > 1,
            customer_value_segment=value_segment,
        )
        rows.append(row)
    return rows


ROW_BUILDERS = {
    CAMPAIGN_PERFORMANCE_MART.relation_name: campaign_rows,
    PRODUCT_SALES_MART.relation_name: product_rows,
    REVENUE_DAILY_MART.relation_name: revenue_rows,
    MARKETING_FUNNEL_MART.relation_name: funnel_rows,
    CUSTOMER_360_MART.relation_name: customer_rows,
}
COLUMN_TYPES = {
    column.name: column.data_type for mart in LAKEHOUSE_MARTS for column in mart.columns
}
DATE_ALIASES = frozenset({"first_date", "last_date"})


def _stored(value: Any) -> Any:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return value


def build_database() -> sqlite3.Connection:
    """Return an in-memory SQLite database that holds the marts under the name marts."""
    database = sqlite3.connect(":memory:")
    database.create_collation("C", lambda left, right: (left > right) - (left < right))
    database.execute("ATTACH DATABASE ':memory:' AS marts")
    for mart in LAKEHOUSE_MARTS:
        names = ", ".join(f'"{name}"' for name in mart.column_names)
        database.execute(f'CREATE TABLE marts."{mart.relation_name}" ({names})')
        marks = ", ".join("?" for _ in mart.columns)
        rows = ROW_BUILDERS[mart.relation_name]()
        if os.environ.get("FAKE_LH_FAIL") == "wide_mart" and mart is PRODUCT_SALES_MART:
            rows = [{**rows[0], "product_id": str(2000 + number)} for number in range(40)]
        database.executemany(
            f'INSERT INTO marts."{mart.relation_name}" VALUES ({marks})',
            [tuple(_stored(row[name]) for name in mart.column_names) for row in rows],
        )
    return database


def returned(name: str, value: Any) -> Any:
    """Return a SQLite value as the type the real driver gives for a result column."""
    if value is None:
        return None
    kind = "date" if name in DATE_ALIASES else COLUMN_TYPES.get(name)
    if kind == "date":
        return date.fromisoformat(value)
    if kind == "timestamp with time zone":
        return datetime.fromisoformat(value)
    if kind == "boolean":
        return bool(value)
    if isinstance(value, float):
        return Decimal(repr(value))
    return value


class Cursor:
    def __init__(self, connection: Connection) -> None:
        self.connection = connection
        self.pending: list[tuple[Any, ...]] = []

    def execute(self, statement: str, parameters: tuple[Any, ...] = ()) -> None:
        self.pending = self.connection.answer(statement, tuple(parameters))

    def fetchmany(self, size: int) -> list[tuple[Any, ...]]:
        batch, self.pending = self.pending[:size], self.pending[size:]
        return batch

    def close(self) -> None:
        return None


class Connection:
    def __init__(self, user: str) -> None:
        self.user = user
        self.read_only = False
        self.isolation_level = None
        self.database = build_database()
        self.statements: list[str] = []

    def cursor(self) -> Cursor:
        return Cursor(self)

    def rollback(self) -> None:
        return None

    def close(self) -> None:
        self.database.close()

    def answer(self, statement: str, parameters: tuple[Any, ...]) -> list[tuple[Any, ...]]:
        self.statements.append(statement)
        if statement == "SELECT current_user":
            return [(self.user,)]
        if statement == "SHOW transaction_read_only":
            return [("on" if self.read_only else "off",)]
        if statement == "SHOW transaction_isolation":
            return [(self.isolation_level,)]
        if statement == CATALOG_STATEMENT:
            _schema, relation_name = parameters
            mart = next(item for item in LAKEHOUSE_MARTS if item.relation_name == relation_name)
            columns = [(column.name, column.data_type) for column in mart.columns]
            if os.environ.get("FAKE_LH_FAIL") == "drift" and mart is CUSTOMER_360_MART:
                columns.append(("phone_number", "text"))
            return columns

        result = self.database.execute(statement.replace("%s", "?"), parameters)
        names = [item[0] for item in result.description]
        if names == ['MAX("revenue_date")']:
            names = ["revenue_date"]
        return [
            tuple(returned(name, value) for name, value in zip(names, row, strict=True))
            for row in result.fetchall()
        ]


def connect(**keywords: Any) -> Connection:
    if REFUSED_KEYWORDS & set(keywords):
        raise AssertionError("the reader must not pass a credential or a connection string")
    if os.environ.get("FAKE_LH_FAIL") == "connect":
        raise RuntimeError(LEAKY_MESSAGE)
    return Connection(user=keywords["user"])
