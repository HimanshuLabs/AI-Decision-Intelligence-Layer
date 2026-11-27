"""Read-only reader for the Real-time-personalization-pipeline feature API.

AI-Decision-Intelligence-Layer reads the feature pipeline only through its HTTP API on the loopback
address: GET /health once, then GET /features page by page. It holds no
Real-time-personalization-pipeline database identity and opens no connection to the
Real-time-personalization-pipeline database or broker.

Rules this module keeps:

- The host is fixed to 127.0.0.1. Only the port can be given, and only so that
  tests can run a stand-in server. Proxies from the environment are not used
  and a redirect is an error, so a request cannot leave the loopback address.
- Only GET is sent. Every request has a timeout. Nothing is retried: one walk
  sends one health request and one request per page.
- A walk is not a database snapshot. The feature pipeline replaces its feature table when
  it publishes, so every row of one walk must carry the same
  features_computed_at. Two values mean the table changed during the walk, and
  the read fails.
- Every row must hold exactly the contract fields. A row with another field,
  such as user_name or membership_tier, or without one of them, stops the read.
- user_id must be an integer, greater than the one before it. Nothing assumes
  that the ids are contiguous or that the first one is 1.
- The read is a bounded slice: the first slice_limit users by ascending
  user_id, and nothing after them. The slice is a fixed choice in this module.
  When the feature pipeline holds more users, the read says so with truncated = True.
  That is decided from next_after_user_id of the last page read: the feature pipeline
  sets it only when a later user exists. No extra request is sent, and no
  row after the slice is requested or received.
- Every other limit is a hard stop: a response over max_response_bytes or a
  request over timeout_seconds fails the read; it never shortens it.
- There is no page limit any more, because the slice bounds the requests:
  every page but the last must be full, so a read sends at most
  slice_limit / page_limit page requests, rounded up.
- Either the whole slice is returned or an error is raised.

Error messages name the step, the HTTP status and field names. They never
carry a field value or the text of a response.

What a record keeps. recency_hours and features_computed_at change every time
the feature pipeline publishes, for every user, even when nothing else about the user
changed. They are kept beside the record as extraction metadata and left out
of its payload, so an unchanged user gives the same record hash and the same
document on every run. last_event_timestamp carries the same information as
recency_hours and does not move.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Final
from urllib.parse import urlencode

from project5_ai.sources.base import ExtractedSourceRecord

PROJECT1_API_HOST: Final[str] = "127.0.0.1"
PROJECT1_API_PORT: Final[int] = 8000
PROJECT1_FEATURES_SOURCE_ID: Final[str] = "project1.api.features"
PROJECT1_FEATURES_SOURCE_PROJECT: Final[str] = "project1"
PROJECT1_FEATURES_SOURCE_SYSTEM: Final[str] = "fastapi"
PROJECT1_FEATURES_SOURCE_ENTITY: Final[str] = "user_features"
PROJECT1_FEATURES_DOMAIN_TAG: Final[str] = "feature_store"
PROJECT1_FEATURES_SCHEMA_VERSION: Final[str] = "project1.features_api.v1"

HEALTH_PATH: Final[str] = "/health"
FEATURES_PATH: Final[str] = "/features"
PAGE_KEYS: Final[frozenset[str]] = frozenset({"items", "count", "next_after_user_id"})

USER_ID_FIELD: Final[str] = "user_id"
SNAPSHOT_FIELD: Final[str] = "features_computed_at"
EVENT_TIMESTAMP_FIELD: Final[str] = "last_event_timestamp"
INTEGER_FIELDS: Final[tuple[str, ...]] = (
    "total_events",
    "page_view_count",
    "product_view_count",
    "add_to_cart_count",
    "purchase_count",
    "search_count",
    "unique_products_interacted",
    "session_count",
)
NUMBER_FIELDS: Final[tuple[str, ...]] = (
    "avg_event_price",
    "max_event_price",
    "avg_engagement_score",
    "avg_purchase_probability",
    "total_spend",
    "recency_hours",
)
TIMESTAMP_FIELDS: Final[tuple[str, ...]] = (EVENT_TIMESTAMP_FIELD, SNAPSHOT_FIELD)
FEATURE_FIELDS: Final[tuple[str, ...]] = (
    "user_id",
    "total_events",
    "page_view_count",
    "product_view_count",
    "add_to_cart_count",
    "purchase_count",
    "search_count",
    "avg_event_price",
    "max_event_price",
    "last_event_timestamp",
    "unique_products_interacted",
    "avg_engagement_score",
    "avg_purchase_probability",
    "total_spend",
    "session_count",
    "recency_hours",
    "features_computed_at",
)
PER_PUBLISH_FIELDS: Final[tuple[str, ...]] = ("recency_hours", "features_computed_at")
PAYLOAD_FIELDS: Final[tuple[str, ...]] = tuple(
    name for name in FEATURE_FIELDS if name not in PER_PUBLISH_FIELDS
)

API_PAGE_LIMIT_MAX: Final[int] = 1_000
PROJECT1_SLICE_LIMIT: Final[int] = 1_000
FIELD_NAME_LIMIT: Final[int] = 40
FIELD_NAMES_SHOWN: Final[int] = 5


class Project1FeaturesReaderError(RuntimeError):
    """A Real-time-personalization-pipeline read was refused or failed. The message is
    safe to log."""


@dataclass(frozen=True, slots=True)
class Project1ReadSettings:
    """The slice of one read and its hard stops.

    slice_limit is how many users a read takes at most: the first ones by
    ascending user_id. With the defaults one page holds the whole slice, so a
    read sends one health request and one page request.
    """

    page_limit: int = API_PAGE_LIMIT_MAX
    slice_limit: int = PROJECT1_SLICE_LIMIT
    timeout_seconds: float = 5.0
    max_response_bytes: int = 2_000_000

    def __post_init__(self) -> None:
        for name in ("page_limit", "slice_limit", "max_response_bytes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if self.page_limit > API_PAGE_LIMIT_MAX:
            raise ValueError(f"page_limit must be at most {API_PAGE_LIMIT_MAX}.")
        timeout = self.timeout_seconds
        if isinstance(timeout, bool) or not isinstance(timeout, int | float) or timeout <= 0:
            raise ValueError("timeout_seconds must be positive.")


@dataclass(frozen=True, slots=True)
class Project1FeaturesRead:
    """The rows of one slice, with the one publish timestamp they share.

    truncated is True when the feature pipeline holds users after the last row read.
    slice_limit is the most rows this read could have taken.
    """

    rows: tuple[dict[str, Any], ...]
    features_computed_at: datetime
    page_count: int
    slice_limit: int
    truncated: bool

    @property
    def row_count(self) -> int:
        return len(self.rows)


class _RefuseRedirects(urllib.request.HTTPRedirectHandler):
    """Turn every redirect into an HTTP error instead of following it."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _build_opener() -> urllib.request.OpenerDirector:
    """Return an opener that uses no proxy and follows no redirect."""
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), _RefuseRedirects())


def _reject_constant(name: str) -> Any:
    raise ValueError(f"not a finite number: {name}")


def _safe_names(names: Sequence[Any]) -> str:
    """Return a few field names, shortened and printable. Never a value."""
    shown = []
    for name in sorted(str(item) for item in names)[:FIELD_NAMES_SHOWN]:
        text = name.encode("unicode_escape").decode("ascii")[:FIELD_NAME_LIMIT]
        shown.append(text)
    more = len(names) - len(shown)
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _is_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _parse_timestamp(value: Any, field_name: str) -> datetime:
    if not isinstance(value, str):
        raise Project1FeaturesReaderError(f"A row has a {field_name} that is not text.")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as error:
        raise Project1FeaturesReaderError(
            f"A row has a {field_name} that is not an ISO-8601 timestamp."
        ) from error
    if parsed.tzinfo is None or parsed.utcoffset() is None:
        raise Project1FeaturesReaderError(f"A row has a {field_name} without a time zone.")
    return parsed


def _checked_row(item: Any, previous_user_id: int) -> dict[str, Any]:
    """Return one row with typed values, or raise when it breaks the contract."""
    if not isinstance(item, dict):
        raise Project1FeaturesReaderError("An item is not a JSON object.")

    unexpected = [name for name in item if name not in FEATURE_FIELDS]
    missing = [name for name in FEATURE_FIELDS if name not in item]
    if unexpected:
        raise Project1FeaturesReaderError(
            f"A row carries fields outside the contract: {_safe_names(unexpected)}. "
            "Nothing was read."
        )
    if missing:
        raise Project1FeaturesReaderError(
            f"A row lacks contract fields: {_safe_names(missing)}. Nothing was read."
        )

    user_id = item[USER_ID_FIELD]
    if not _is_integer(user_id):
        raise Project1FeaturesReaderError("A row has a user_id that is not an integer.")
    if user_id <= previous_user_id:
        raise Project1FeaturesReaderError(
            "user_id values repeat or are out of order. Nothing was read."
        )

    row: dict[str, Any] = {USER_ID_FIELD: user_id}
    for name in INTEGER_FIELDS:
        value = item[name]
        if not _is_integer(value) or value < 0:
            raise Project1FeaturesReaderError(f"A row has a {name} that is not a count.")
        row[name] = value
    for name in NUMBER_FIELDS:
        value = item[name]
        is_number = _is_integer(value) or (isinstance(value, Decimal) and value.is_finite())
        if value is not None and not is_number:
            raise Project1FeaturesReaderError(f"A row has a {name} that is not a number.")
        row[name] = value
    for name in TIMESTAMP_FIELDS:
        row[name] = _parse_timestamp(item[name], name)

    return {name: row[name] for name in FEATURE_FIELDS}


@dataclass(frozen=True, slots=True)
class Project1FeaturesReader:
    """Read the first users of GET /features on the loopback address."""

    port: int = PROJECT1_API_PORT
    settings: Project1ReadSettings = Project1ReadSettings()

    def __post_init__(self) -> None:
        port = self.port
        if isinstance(port, bool) or not isinstance(port, int) or not 1 <= port <= 65_535:
            raise ValueError("port must be an integer between 1 and 65535.")

    @property
    def base_url(self) -> str:
        """Return the fixed loopback address of the Real-time-personalization-pipeline API."""
        return f"http://{PROJECT1_API_HOST}:{self.port}"

    def read_slice(self) -> Project1FeaturesRead:
        """Check health, then read the slice. Either the whole slice or an error."""
        opener = _build_opener()
        self._check_health(opener)

        rows: list[dict[str, Any]] = []
        snapshot: datetime | None = None
        after_user_id = 0
        page_count = 0
        slice_limit = self.settings.slice_limit
        truncated = False

        while True:
            # Never ask for a row after the slice.
            request_limit = min(self.settings.page_limit, slice_limit - len(rows))
            payload = self._get_json(
                opener,
                FEATURES_PATH,
                {"after_user_id": after_user_id, "limit": request_limit},
            )
            page_count += 1
            items, next_after_user_id = self._checked_page(payload, request_limit)

            for item in items:
                row = _checked_row(item, after_user_id)
                after_user_id = row[USER_ID_FIELD]
                if snapshot is None:
                    snapshot = row[SNAPSHOT_FIELD]
                elif row[SNAPSHOT_FIELD] != snapshot:
                    raise Project1FeaturesReaderError(
                        "Rows carry more than one features_computed_at: "
                        "Real-time-personalization-pipeline "
                        "published during the walk. Nothing was read. Run it again."
                    )
                rows.append(row)

            if next_after_user_id is None:
                break
            if next_after_user_id != after_user_id:
                raise Project1FeaturesReaderError(
                    "next_after_user_id is not the last user_id of its page. Nothing was read."
                )
            if len(rows) >= slice_limit:
                # The feature pipeline names a next page only when a later user exists.
                truncated = True
                break

        if snapshot is None:
            raise Project1FeaturesReaderError("GET /features returned no rows. Nothing was read.")
        return Project1FeaturesRead(
            rows=tuple(rows),
            features_computed_at=snapshot,
            page_count=page_count,
            slice_limit=slice_limit,
            truncated=truncated,
        )

    def _check_health(self, opener: urllib.request.OpenerDirector) -> None:
        payload = self._get_json(opener, HEALTH_PATH, {})
        if not isinstance(payload, dict) or payload.get("status") != "healthy":
            raise Project1FeaturesReaderError(
                "GET /health did not report a healthy service. Nothing was read."
            )

    def _checked_page(self, payload: Any, request_limit: int) -> tuple[list[Any], int | None]:
        if not isinstance(payload, dict) or set(payload) != PAGE_KEYS:
            raise Project1FeaturesReaderError(
                "A page does not have exactly the keys items, count and next_after_user_id."
            )
        items = payload["items"]
        count = payload["count"]
        next_after_user_id = payload["next_after_user_id"]

        if not isinstance(items, list) or not _is_integer(count) or count != len(items):
            raise Project1FeaturesReaderError("A page has a count that does not match its items.")
        if len(items) > request_limit:
            raise Project1FeaturesReaderError("A page holds more items than the requested limit.")
        if next_after_user_id is None:
            return items, None
        if not _is_integer(next_after_user_id):
            raise Project1FeaturesReaderError("next_after_user_id is not an integer or null.")
        if len(items) != request_limit:
            raise Project1FeaturesReaderError(
                "A page that is not full names a next page. Nothing was read."
            )
        return items, next_after_user_id

    def _get_json(
        self,
        opener: urllib.request.OpenerDirector,
        path: str,
        query: Mapping[str, int],
    ) -> Any:
        url = self.base_url + path + (f"?{urlencode(query)}" if query else "")
        request = urllib.request.Request(url=url, method="GET")
        limit = self.settings.max_response_bytes

        try:
            with opener.open(request, timeout=self.settings.timeout_seconds) as response:
                status = response.status
                body = response.read(limit + 1)
        except urllib.error.HTTPError as error:
            raise Project1FeaturesReaderError(
                f"GET {path} returned HTTP {error.code}. Nothing was read."
            ) from error
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            raise Project1FeaturesReaderError(
                f"GET {path} got no answer from {PROJECT1_API_HOST}:{self.port} "
                f"({type(error).__name__}). Nothing was read."
            ) from error

        if status != 200:
            raise Project1FeaturesReaderError(
                f"GET {path} returned HTTP {status}. Nothing was read."
            )
        if len(body) > limit:
            raise Project1FeaturesReaderError(
                f"GET {path} answered with more than {limit} bytes. Nothing was read."
            )
        try:
            return json.loads(
                body.decode("utf-8"),
                parse_float=Decimal,
                parse_constant=_reject_constant,
            )
        except ValueError as error:
            raise Project1FeaturesReaderError(
                f"GET {path} did not answer with JSON. Nothing was read."
            ) from error


def build_project1_feature_records(
    read: Project1FeaturesRead,
    *,
    pipeline_run_id: str | None = None,
) -> tuple[ExtractedSourceRecord, ...]:
    """Turn the rows of one read into source records, one per user.

    The payload holds the fields that only change when the user's data changes.
    recency_hours and features_computed_at are kept as extraction metadata.
    """
    records: list[ExtractedSourceRecord] = []

    for row in read.rows:
        if tuple(row) != FEATURE_FIELDS:
            raise Project1FeaturesReaderError("A row does not have the contract fields.")
        user_id = row[USER_ID_FIELD]
        records.append(
            ExtractedSourceRecord(
                source_id=PROJECT1_FEATURES_SOURCE_ID,
                source_project=PROJECT1_FEATURES_SOURCE_PROJECT,
                source_system=PROJECT1_FEATURES_SOURCE_SYSTEM,
                source_entity=PROJECT1_FEATURES_SOURCE_ENTITY,
                source_record_id=str(user_id),
                domain_tag=PROJECT1_FEATURES_DOMAIN_TAG,
                schema_version=PROJECT1_FEATURES_SCHEMA_VERSION,
                payload={name: row[name] for name in PAYLOAD_FIELDS},
                text=f"Real-time-personalization-pipeline user_features row {user_id}",
                event_timestamp=row[EVENT_TIMESTAMP_FIELD],
                pipeline_run_id=pipeline_run_id,
                extraction_metadata={name: row[name] for name in PER_PUBLISH_FIELDS},
            )
        )

    return tuple(records)
