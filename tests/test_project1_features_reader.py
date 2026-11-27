"""Tests for the Real-time-personalization-pipeline feature API reader and the project1 pipeline
mode.

No test needs the feature pipeline. Each one runs a stand-in server on a free loopback
port (tests/project1_api_stand_in.py) and points the reader at that port.
"""

from __future__ import annotations

import importlib.util
import json
import re
import socket
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

from project5_ai.documents import templates
from project5_ai.documents.generator import generate_rag_document
from project5_ai.documents.hashing import compute_document_content_hash
from project5_ai.sources import project1_features_reader as reader_module
from project5_ai.sources.project1_features_reader import (
    FEATURE_FIELDS,
    PAYLOAD_FIELDS,
    PER_PUBLISH_FIELDS,
    PROJECT1_API_HOST,
    PROJECT1_API_PORT,
    Project1FeaturesReader,
    Project1FeaturesReaderError,
    Project1ReadSettings,
    build_project1_feature_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = REPO_ROOT / "contracts" / "project1_sources.yaml"
EXPECTED_FIELDS = (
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
EXPECTED_TEXT = (
    "Real-time-personalization-pipeline user feature record 17 from user_features. Domain tag: "
    "feature_store. "
    "User id: 17. Last event timestamp: 2026-11-17T13:51:10.128874+00:00. "
    "Total events: 9. Page view count: 2. Product view count: 3. Add to cart count: 0. "
    "Purchase count: 1. Search count: 0. Average event price: 2660.21. "
    "Maximum event price: 2959.26. Unique products interacted: 1. "
    "Average engagement score: 22.68. Average purchase probability: 0.1297. "
    "Total spend: 0.0. Session count: 1."
)
LATER_PUBLISH = "2026-11-18T09:00:00.000001+00:00"
VERIFIED_ON = "2026-11-27"
PERSONAL_VALUE = "Zelda Quimby"


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"{name}_for_project1_reader_tests", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


STAND_IN = load_module("project1_api_stand_in", REPO_ROOT / "tests" / "project1_api_stand_in.py")
EXTRACT_SCRIPT = load_module("extract_sources", REPO_ROOT / "scripts" / "extract_sources.py")
RUNNER_SCRIPT = load_module("run_local_pipeline", REPO_ROOT / "scripts" / "run_local_pipeline.py")


@pytest.fixture
def api() -> Iterator[Any]:
    with STAND_IN.running_stand_in(row_count=5) as server:
        yield server


def read(server: Any, **settings: Any) -> Any:
    return Project1FeaturesReader(
        port=server.port,
        settings=Project1ReadSettings(**settings),
    ).read_slice()


def change_item(position: int, **changes: Any) -> Callable[[dict[str, Any], int], dict[str, Any]]:
    """Return a page hook that changes one item of every page."""

    def hook(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
        items = [dict(item) for item in page["items"]]
        if len(items) > position:
            items[position].update(changes)
        return {**page, "items": items}

    return hook


def drop_field(name: str) -> Callable[[dict[str, Any], int], dict[str, Any]]:
    def hook(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
        items = [
            {key: value for key, value in item.items() if key != name} for item in page["items"]
        ]
        return {**page, "items": items}

    return hook


def change_page(**changes: Any) -> Callable[[dict[str, Any], int], dict[str, Any]]:
    def hook(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
        return {**page, **changes}

    return hook


def second_page_publishes(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
    if after_user_id == 0:
        return page
    items = [{**item, "features_computed_at": LATER_PUBLISH} for item in page["items"]]
    return {**page, "items": items}


def next_id_on_the_last_page(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
    if page["next_after_user_id"] is not None:
        return page
    return {**page, "next_after_user_id": page["items"][-1]["user_id"]}


def reversed_items(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
    return {**page, "items": list(reversed(page["items"]))}


def repeated_item(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
    items = [page["items"][0], *page["items"]][: len(page["items"])]
    return {**page, "items": items}


ROW_FAILURES: dict[str, tuple[Callable[..., Any], str]] = {
    "a_user_name_field": (
        change_item(0, user_name=PERSONAL_VALUE),
        "outside the contract: user_name",
    ),
    "a_membership_tier_field": (
        change_item(1, membership_tier="premium"),
        "outside the contract: membership_tier",
    ),
    "an_unknown_field": (change_item(0, shoe_size=9), "outside the contract: shoe_size"),
    "a_missing_field": (drop_field("total_spend"), "lacks contract fields: total_spend"),
    "a_missing_publish_timestamp": (
        drop_field("features_computed_at"),
        "lacks contract fields: features_computed_at",
    ),
    "a_text_user_id": (change_item(0, user_id="user_001"), "user_id that is not an integer"),
    "a_boolean_user_id": (change_item(0, user_id=True), "user_id that is not an integer"),
    "a_decimal_user_id": (change_item(0, user_id=17.0), "user_id that is not an integer"),
    "a_repeated_user_id": (repeated_item, "repeat or are out of order"),
    "user_ids_out_of_order": (reversed_items, "repeat or are out of order"),
    "a_negative_count": (change_item(0, total_events=-1), "total_events that is not a count"),
    "a_decimal_count": (change_item(0, session_count=1.5), "session_count that is not a count"),
    "a_text_number": (change_item(0, total_spend="12.50"), "total_spend that is not a number"),
    "a_timestamp_without_a_zone": (
        change_item(0, last_event_timestamp="2026-11-17T13:51:10"),
        "last_event_timestamp without a time zone",
    ),
    "a_timestamp_that_is_not_one": (
        change_item(0, features_computed_at="yesterday"),
        "features_computed_at that is not an ISO-8601 timestamp",
    ),
    "a_null_timestamp": (
        change_item(0, last_event_timestamp=None),
        "last_event_timestamp that is not text",
    ),
    "two_publish_timestamps_in_one_page": (
        change_item(1, features_computed_at=LATER_PUBLISH),
        "more than one features_computed_at",
    ),
    "a_publish_between_two_pages": (second_page_publishes, "more than one features_computed_at"),
    "a_count_that_does_not_match": (change_page(count=99), "count that does not match"),
    "an_extra_page_key": (change_page(total=5), "exactly the keys"),
    "a_next_id_that_is_not_the_last": (
        change_page(next_after_user_id=3),
        "next_after_user_id is not the last user_id of its page",
    ),
    "a_next_id_on_a_page_that_is_not_full": (
        next_id_on_the_last_page,
        "A page that is not full names a next page",
    ),
    "a_text_next_id": (change_page(next_after_user_id="27"), "not an integer or null"),
    "items_that_are_not_a_list": (change_page(items={}, count=0), "count that does not match"),
}


def test_the_field_list_is_the_contract_of_project1() -> None:
    assert FEATURE_FIELDS == EXPECTED_FIELDS
    assert len(FEATURE_FIELDS) == 17
    assert PER_PUBLISH_FIELDS == ("recency_hours", "features_computed_at")
    assert PAYLOAD_FIELDS == tuple(
        name for name in EXPECTED_FIELDS if name not in ("recency_hours", "features_computed_at")
    )
    assert "user_name" not in FEATURE_FIELDS
    assert "membership_tier" not in FEATURE_FIELDS
    assert set(STAND_IN.feature_row(1)) == set(EXPECTED_FIELDS)


def test_the_host_is_fixed_to_loopback_and_only_the_port_can_be_given() -> None:
    assert (PROJECT1_API_HOST, PROJECT1_API_PORT) == ("127.0.0.1", 8000)
    assert Project1FeaturesReader().base_url == "http://127.0.0.1:8000"
    assert Project1FeaturesReader(port=8123).base_url == "http://127.0.0.1:8123"
    for forbidden in ("host", "base_url", "url"):
        with pytest.raises(TypeError):
            Project1FeaturesReader(**{forbidden: "http://example.invalid:8000"})
    for port in (0, 70_000, True, "8000", 8000.0):
        with pytest.raises(ValueError, match="port must be an integer"):
            Project1FeaturesReader(port=port)


def test_default_limits_and_their_validation() -> None:
    settings = Project1ReadSettings()

    assert (settings.page_limit, settings.slice_limit) == (1_000, 1_000)
    assert reader_module.PROJECT1_SLICE_LIMIT == 1_000
    assert settings.timeout_seconds == 5.0
    assert settings.max_response_bytes == 2_000_000
    assert not hasattr(settings, "max_rows")
    assert not hasattr(settings, "max_pages")
    for bad in (
        {"page_limit": 0},
        {"page_limit": 1_001},
        {"slice_limit": 0},
        {"slice_limit": True},
        {"timeout_seconds": 0},
        {"max_response_bytes": -1},
    ):
        with pytest.raises(ValueError):
            Project1ReadSettings(**bad)


def test_a_walk_reads_every_user_once_and_in_order(api: Any) -> None:
    result = read(api, page_limit=2)

    assert [row["user_id"] for row in result.rows] == [17, 27, 37, 47, 57]
    assert result.row_count == 5
    assert result.page_count == 3
    assert result.features_computed_at == datetime(2026, 11, 17, 14, 17, 0, 885962, tzinfo=UTC)
    assert api.requests == [
        ("GET", "/health"),
        ("GET", "/features?after_user_id=0&limit=2"),
        ("GET", "/features?after_user_id=27&limit=2"),
        ("GET", "/features?after_user_id=47&limit=2"),
    ]


def test_a_walk_that_ends_on_a_full_page_asks_for_no_page_after_it(api: Any) -> None:
    result = read(api, page_limit=5)

    assert result.page_count == 1
    assert len(api.requests) == 2


def test_values_keep_the_digits_the_api_sent(api: Any) -> None:
    row = read(api).rows[0]

    assert tuple(row) == EXPECTED_FIELDS
    assert row["avg_event_price"] == Decimal("2660.21")
    assert str(row["avg_purchase_probability"]) == "0.1297"
    assert str(row["total_spend"]) == "0.0"
    assert isinstance(row["total_events"], int)
    assert row["last_event_timestamp"] == datetime(2026, 11, 17, 13, 51, 10, 128874, tzinfo=UTC)


def test_a_null_number_is_kept_as_null(api: Any) -> None:
    api.change_page = change_item(0, avg_event_price=None, max_event_price=None)

    row = read(api).rows[0]

    assert row["avg_event_price"] is None
    assert row["max_event_price"] is None


@pytest.mark.parametrize("name", sorted(ROW_FAILURES))
def test_a_row_or_page_that_breaks_the_contract_stops_the_read(api: Any, name: str) -> None:
    hook, message = ROW_FAILURES[name]
    api.change_page = hook

    with pytest.raises(Project1FeaturesReaderError) as raised:
        read(api, page_limit=3)

    assert message in str(raised.value)
    assert PERSONAL_VALUE not in str(raised.value)
    assert "premium" not in str(raised.value)


def test_an_unhealthy_service_is_not_read(api: Any) -> None:
    api.health_status = 503
    api.health_body = {"detail": "database unavailable"}

    with pytest.raises(Project1FeaturesReaderError, match="GET /health returned HTTP 503"):
        read(api)

    assert api.paths() == ["/health"]


def test_a_health_answer_without_the_healthy_status_is_not_read(api: Any) -> None:
    api.health_body = {"status": "degraded"}

    with pytest.raises(Project1FeaturesReaderError, match="did not report a healthy service"):
        read(api)

    assert api.paths() == ["/health"]


@pytest.mark.parametrize("status", (422, 500, 503, 404))
def test_a_failed_page_is_an_error_and_is_asked_for_once(api: Any, status: int) -> None:
    api.features_status = status

    with pytest.raises(Project1FeaturesReaderError) as raised:
        read(api)

    assert f"GET /features returned HTTP {status}" in str(raised.value)
    assert "Feature lookup failed" not in str(raised.value)
    assert len([path for path in api.paths() if path.startswith("/features")]) == 1


def test_a_redirect_is_an_error_and_is_not_followed(api: Any) -> None:
    with STAND_IN.running_stand_in(row_count=2) as elsewhere:
        api.redirect_to = f"http://127.0.0.1:{elsewhere.port}/features?after_user_id=0&limit=100"

        with pytest.raises(Project1FeaturesReaderError, match="GET /features returned HTTP 302"):
            read(api)

        assert elsewhere.requests == []


@pytest.mark.parametrize(
    "body",
    (b"not json", b"[1, 2, 3]", b"{\"items\": [], \"count\": NaN, \"next_after_user_id\": null}"),
)
def test_a_body_that_is_not_the_expected_json_is_an_error(api: Any, body: bytes) -> None:
    api.raw_features_body = body

    with pytest.raises(Project1FeaturesReaderError):
        read(api)


def test_a_response_larger_than_the_limit_is_refused(api: Any) -> None:
    with pytest.raises(Project1FeaturesReaderError, match="more than 200 bytes"):
        read(api, max_response_bytes=200)


def test_a_slow_answer_times_out(api: Any) -> None:
    api.features_delay_seconds = 1.0

    with pytest.raises(Project1FeaturesReaderError, match="got no answer from 127.0.0.1"):
        read(api, timeout_seconds=0.2)

    assert len([path for path in api.paths() if path.startswith("/features")]) == 1


def test_a_closed_port_is_an_error() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        free_port = probe.getsockname()[1]

    with pytest.raises(Project1FeaturesReaderError, match="GET /health got no answer"):
        Project1FeaturesReader(port=free_port).read_slice()


def feature_paths(server: Any) -> list[str]:
    return [path for path in server.paths() if path.startswith("/features")]


def test_a_source_with_more_users_than_the_slice_gives_the_first_users_and_says_so() -> None:
    with STAND_IN.running_stand_in(row_count=2_500) as server:
        result = read(server)

        user_ids = [row["user_id"] for row in result.rows]
        assert user_ids == sorted(row["user_id"] for row in server.rows)[:1_000]
        assert (result.row_count, result.slice_limit, result.truncated) == (1_000, 1_000, True)
        assert result.page_count == 1
        # One health request and one page: no request finds out what comes after.
        assert server.requests == [
            ("GET", "/health"),
            ("GET", "/features?after_user_id=0&limit=1000"),
        ]


@pytest.mark.parametrize("user_count", (1_000, 999))
def test_a_source_that_fits_the_slice_is_not_truncated(user_count: int) -> None:
    with STAND_IN.running_stand_in(row_count=user_count) as server:
        result = read(server)

        assert (result.row_count, result.truncated) == (user_count, False)
        assert result.slice_limit == 1_000
        assert feature_paths(server) == ["/features?after_user_id=0&limit=1000"]


def test_a_slice_over_several_pages_never_asks_for_a_row_after_it() -> None:
    with STAND_IN.running_stand_in(row_count=7) as server:
        result = read(server, page_limit=2, slice_limit=5)

        assert [row["user_id"] for row in result.rows] == [17, 27, 37, 47, 57]
        assert (result.page_count, result.truncated) == (3, True)
        # The last request asks for the one row the slice still has room for.
        assert feature_paths(server) == [
            "/features?after_user_id=0&limit=2",
            "/features?after_user_id=27&limit=2",
            "/features?after_user_id=47&limit=1",
        ]


def test_a_slice_that_ends_with_the_source_is_not_truncated(api: Any) -> None:
    result = read(api, page_limit=2, slice_limit=5)

    assert (result.row_count, result.truncated) == (5, False)
    assert feature_paths(api)[-1] == "/features?after_user_id=47&limit=1"


def test_user_ids_need_not_be_contiguous_or_start_at_one(api: Any) -> None:
    user_ids = [400_123, 400_130, 400_977, 912_345, 2_000_000_011]
    api.rows = [STAND_IN.feature_row(user_id) for user_id in reversed(user_ids)]

    result = read(api, slice_limit=4, page_limit=3)
    records = build_project1_feature_records(result)

    assert [row["user_id"] for row in result.rows] == user_ids[:4]
    assert result.truncated is True
    assert [record.source_record_id for record in records] == [
        "400123",
        "400130",
        "400977",
        "912345",
    ]
    assert feature_paths(api) == [
        "/features?after_user_id=0&limit=3",
        "/features?after_user_id=400977&limit=1",
    ]


def test_two_reads_of_the_same_users_give_the_same_slice_and_the_same_hashes() -> None:
    with STAND_IN.running_stand_in(row_count=30) as server:
        first = build_project1_feature_records(read(server, slice_limit=10))
        second = build_project1_feature_records(read(server, slice_limit=10))

    assert [record.source_record_id for record in first] == [
        record.source_record_id for record in second
    ]
    assert [record.document_hash for record in first] == [
        record.document_hash for record in second
    ]
    assert len(first) == 10


def test_an_empty_table_is_an_error(api: Any) -> None:
    api.rows = []

    with pytest.raises(Project1FeaturesReaderError, match="returned no rows"):
        read(api)


def test_a_proxy_in_the_environment_is_not_used(api: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("http_proxy", "HTTP_PROXY", "all_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)

    assert read(api).row_count == 5


def test_only_get_requests_to_the_two_paths_are_sent(api: Any) -> None:
    read(api, page_limit=1)

    assert {method for method, _ in api.requests} == {"GET"}
    assert {path.split("?")[0] for path in api.paths()} == {"/health", "/features"}
    assert "5433" not in Path(reader_module.__file__).read_text(encoding="utf-8")
    assert "9092" not in Path(reader_module.__file__).read_text(encoding="utf-8")
    assert "psycopg" not in Path(reader_module.__file__).read_text(encoding="utf-8")


def test_one_record_per_user_with_the_stable_fields_as_payload(api: Any) -> None:
    records = build_project1_feature_records(read(api))
    first = records[0]

    assert len(records) == 5
    assert first.source_id == "project1.api.features"
    assert (first.source_project, first.source_system) == ("project1", "fastapi")
    assert (first.source_entity, first.domain_tag) == ("user_features", "feature_store")
    assert first.schema_version == "project1.features_api.v1"
    assert first.source_record_id == "17"
    assert first.event_timestamp == datetime(2026, 11, 17, 13, 51, 10, 128874, tzinfo=UTC)
    assert tuple(first.payload) == PAYLOAD_FIELDS
    assert set(first.extraction_metadata) == {"recency_hours", "features_computed_at"}
    assert "recency_hours" not in first.payload
    assert "features_computed_at" not in first.payload
    assert templates.PROJECT1_USER_FEATURES_DOMAIN_TAG == first.domain_tag


def test_the_document_text_of_one_user(api: Any) -> None:
    record = build_project1_feature_records(read(api))[0]
    line = json.loads(
        json.dumps(
            EXTRACT_SCRIPT.extracted_record_to_dict(record),
            default=EXTRACT_SCRIPT.json_default,
            sort_keys=True,
        )
    )
    document = generate_rag_document(line)

    assert document.text == EXPECTED_TEXT
    assert document.document_id == "ragdoc_project1_user_features_17"
    assert "recency" not in document.text.casefold()
    assert "2026-11-17T14:17:00" not in document.text
    assert len(document.text.split()) < 120


def test_a_null_number_leaves_its_sentence_out(api: Any) -> None:
    api.change_page = change_item(0, avg_event_price=None)
    record = build_project1_feature_records(read(api))[0]

    text = templates.render_source_record_text(
        {
            "source_project": record.source_project,
            "source_system": record.source_system,
            "source_entity": record.source_entity,
            "source_record_id": record.source_record_id,
            "domain_tag": record.domain_tag,
            "payload": dict(record.payload),
        }
    )

    assert "Average event price" not in text
    assert "Maximum event price: 2959.26." in text


def test_only_the_api_source_gets_the_user_feature_template(api: Any) -> None:
    record = build_project1_feature_records(read(api))[0]
    line = {
        "source_project": record.source_project,
        "source_system": record.source_system,
        "source_entity": record.source_entity,
        "source_record_id": record.source_record_id,
        "domain_tag": record.domain_tag,
        "payload": {"user_id": 17, "total_events": 9},
    }
    others = (
        {**line, "source_system": "postgresql"},
        {**line, "source_entity": "feature_api"},
        {key: value for key, value in line.items() if key != "source_system"},
        {key: value for key, value in line.items() if key != "source_entity"},
        {**line, "source_project": "project4"},
        {**line, "domain_tag": "online_serving"},
    )

    assert (
        templates.PROJECT1_USER_FEATURES_SOURCE_SYSTEM,
        templates.PROJECT1_USER_FEATURES_SOURCE_ENTITY,
    ) == (record.source_system, record.source_entity)
    assert templates.render_source_record_text(line).startswith(
        "Real-time-personalization-pipeline user feature record 17 from user_features."
    )
    for other in others:
        text = templates.render_source_record_text(other)

        assert not text.startswith("Real-time-personalization-pipeline user feature record")
        assert text.startswith("Source record 17 from ")
        assert "Payload: {\"total_events\":9,\"user_id\":17}." in text


def test_a_new_publish_of_unchanged_users_gives_the_same_hashes(api: Any) -> None:
    before = build_project1_feature_records(read(api))
    api.rows = [
        {**row, "features_computed_at": LATER_PUBLISH, "recency_hours": 19.5} for row in api.rows
    ]
    after = build_project1_feature_records(read(api))

    assert [record.document_hash for record in after] == [
        record.document_hash for record in before
    ]
    assert after[0].extraction_metadata != before[0].extraction_metadata

    def content_hash(record: Any) -> str:
        line = json.loads(
            json.dumps(
                EXTRACT_SCRIPT.extracted_record_to_dict(record),
                default=EXTRACT_SCRIPT.json_default,
                sort_keys=True,
            )
        )
        return compute_document_content_hash(generate_rag_document(line).to_dict())

    assert [content_hash(record) for record in after] == [
        content_hash(record) for record in before
    ]


def test_a_changed_value_changes_the_hash_of_that_user_only(api: Any) -> None:
    before = build_project1_feature_records(read(api))
    api.rows[2] = {**api.rows[2], "total_spend": 99.5}
    after = build_project1_feature_records(read(api))
    changed = [
        new.source_record_id
        for old, new in zip(before, after, strict=True)
        if old.document_hash != new.document_hash
    ]

    assert changed == ["37"]


def use_stand_in(monkeypatch: pytest.MonkeyPatch, server: Any) -> None:
    monkeypatch.setattr(
        EXTRACT_SCRIPT,
        "build_project1_features_reader",
        lambda: Project1FeaturesReader(port=server.port),
    )


def run_extract(output: Path) -> int:
    return EXTRACT_SCRIPT.main(
        [
            "--mode",
            "project1",
            "--output",
            str(output),
            "--summary-output",
            str(output.with_suffix(".summary.json")),
        ]
    )


def test_project1_mode_writes_one_record_per_user(
    api: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_stand_in(monkeypatch, api)
    output = tmp_path / "source_extracts.jsonl"

    assert run_extract(output) == 0

    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf-8"))
    assert [line["source_record_id"] for line in lines] == ["17", "27", "37", "47", "57"]
    assert {line["source_id"] for line in lines} == {"project1.api.features"}
    assert lines[0]["payload"]["avg_event_price"] == "2660.21"
    assert lines[0]["extraction_metadata"] == {
        "features_computed_at": "2026-11-17T14:17:00.885962+00:00",
        "recency_hours": "0.43",
    }
    assert summary["mode"] == "project1"
    assert summary["record_count"] == 5
    assert summary["results"][0]["message"] == (
        "Read 5 users in 1 pages from GET /features; "
        "features_computed_at 2026-11-17T14:17:00.885962+00:00; "
        "slice limit 1000, truncated false."
    )
    assert summary["results"][0]["record_count"] == 5
    assert summary["results"][0]["slice_limit"] == 1_000
    assert summary["results"][0]["truncated"] is False
    assert summary["truncated_source_count"] == 0


def test_project1_mode_says_in_the_summary_and_the_run_line_that_the_read_was_cut(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    output = tmp_path / "source_extracts.jsonl"

    with STAND_IN.running_stand_in(row_count=1_003) as server:
        use_stand_in(monkeypatch, server)
        assert run_extract(output) == 0
        last_user_read = sorted(row["user_id"] for row in server.rows)[999]

    lines = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    summary = json.loads(output.with_suffix(".summary.json").read_text(encoding="utf-8"))
    result = summary["results"][0]
    assert len(lines) == 1_000
    assert lines[-1]["source_record_id"] == str(last_user_read)
    assert (result["record_count"], result["slice_limit"], result["truncated"]) == (
        1_000,
        1_000,
        True,
    )
    assert result["message"].endswith("slice limit 1000, truncated true.")
    assert summary["truncated_source_count"] == 1
    assert capsys.readouterr().out.strip() == (
        "Extraction completed: mode=project1, sources=1, records=1000, skipped=0, "
        "failed=0, truncated=1"
    )


def test_a_failure_in_the_middle_of_a_read_writes_nothing(
    api: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(
        EXTRACT_SCRIPT,
        "build_project1_features_reader",
        lambda: Project1FeaturesReader(
            port=api.port, settings=Project1ReadSettings(page_limit=2)
        ),
    )
    output = tmp_path / "source_extracts.jsonl"
    output.write_text("previous extract\n", encoding="utf-8")

    def break_the_second_page(page: dict[str, Any], after_user_id: int) -> dict[str, Any]:
        if after_user_id == 0:
            return page
        return {**page, "items": [{**item, "user_name": PERSONAL_VALUE} for item in page["items"]]}

    api.change_page = break_the_second_page

    assert run_extract(output) == 1

    captured = capsys.readouterr()
    assert len(feature_paths(api)) == 2
    assert output.read_text(encoding="utf-8") == "previous extract\n"
    assert not output.with_suffix(".summary.json").exists()
    assert captured.err.startswith(
        "Real-time-personalization-pipeline extraction failed: A row carries fields outside"
    )
    assert PERSONAL_VALUE not in captured.err + captured.out


def test_a_failed_read_writes_nothing_and_keeps_the_previous_extract(
    api: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    use_stand_in(monkeypatch, api)
    output = tmp_path / "source_extracts.jsonl"
    output.write_text("previous extract\n", encoding="utf-8")
    api.change_page = change_item(0, user_name=PERSONAL_VALUE)

    assert run_extract(output) == 1

    captured = capsys.readouterr()
    assert output.read_text(encoding="utf-8") == "previous extract\n"
    assert not output.with_suffix(".summary.json").exists()
    assert captured.err.startswith(
        "Real-time-personalization-pipeline extraction failed: A row carries fields outside"
    )
    assert "Nothing was written; the previous extract file is untouched." in captured.err
    assert PERSONAL_VALUE not in captured.err + captured.out


def test_project1_mode_builds_no_other_source(
    api: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("project1 mode must not build this")

    use_stand_in(monkeypatch, api)
    for name in (
        "build_sample_extraction_results",
        "build_local_extraction_results",
        "build_project1_source_adapters",
        "build_project2_project3_source_adapters",
        "build_project4_source_adapters",
        "build_project4_view_reader",
        "build_project4_extraction_results",
    ):
        monkeypatch.setattr(EXTRACT_SCRIPT, name, refuse)

    assert run_extract(tmp_path / "source_extracts.jsonl") == 0


def test_other_modes_never_build_the_project1_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse() -> Any:
        raise AssertionError("only project1 mode may build the Real-time-personalization-pipeline "
            "reader")

    monkeypatch.setattr(EXTRACT_SCRIPT, "build_project1_features_reader", refuse)

    code = EXTRACT_SCRIPT.main(
        ["--mode", "sample", "--repo-root", str(REPO_ROOT), "--output", str(tmp_path / "s.jsonl")]
    )

    assert code == 0


def run_stage(name: str, *arguments: str) -> str:
    result = subprocess.run(
        [sys.executable, f"scripts/{name}.py", *arguments],
        cwd=REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, (name, result.stderr)
    return result.stdout


def index_extract(root: Path, extract: Path, *extra: str) -> dict[str, int]:
    """Run generate, validate, chunk and index on one extract file into the shared index."""
    documents = root / "documents.jsonl"
    validated = root / "documents_validated.jsonl"
    chunks = root / "chunks.jsonl"
    run_stage("generate_documents", "--input", str(extract), "--output", str(documents))
    run_stage("validate_documents", "--input", str(documents), "--output", str(validated))
    run_stage("chunk_documents", "--input", str(validated), "--output", str(chunks))
    output = run_stage(
        "incremental_index",
        "--chunks",
        str(chunks),
        "--index-dir",
        str(root / "vector_index"),
        "--state-dir",
        str(root / "state"),
        *extra,
    )
    return {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)\b", output)}


def indexed_sources(root: Path) -> dict[str, int]:
    counts: dict[str, int] = {}
    lines = (root / "vector_index" / "documents.jsonl").read_text(encoding="utf-8").splitlines()
    for line in lines:
        metadata = json.loads(line)["metadata"]
        key = f"{metadata['source_project']}.{metadata['source_entity']}"
        counts[key] = counts.get(key, 0) + 1
    return counts


def test_project1_users_join_the_index_without_removing_other_sources(
    api: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    use_stand_in(monkeypatch, api)
    sample = tmp_path / "sample_extracts.jsonl"
    features = tmp_path / "feature_extracts.jsonl"
    run_stage("extract_sources", "--mode", "sample", "--output", str(sample))

    first_sample = index_extract(tmp_path, sample)
    assert run_extract(features) == 0
    first_features = index_extract(tmp_path, features)

    assert (first_sample["upserted"], first_features["upserted"]) == (2, 5)
    assert first_features["deleted"] == 0
    assert indexed_sources(tmp_path) == {
        "project1.events_sample": 2,
        "project1.user_features": 5,
    }

    api.rows = [
        {**row, "features_computed_at": LATER_PUBLISH, "recency_hours": 19.5} for row in api.rows
    ]
    assert run_extract(features) == 0
    republished = index_extract(tmp_path, features)
    assert (republished["upserted"], republished["skipped"]) == (0, 5)

    api.rows[1] = {**api.rows[1], "purchase_count": 4}
    assert run_extract(features) == 0
    one_changed = index_extract(tmp_path, features)
    assert (one_changed["upserted"], one_changed["skipped"]) == (1, 4)

    again_sample = index_extract(tmp_path, sample)
    assert (again_sample["upserted"], again_sample["deleted"]) == (0, 0)
    assert indexed_sources(tmp_path)["project1.user_features"] == 5

    api.rows = api.rows[:-1]
    assert run_extract(features) == 0
    kept = index_extract(tmp_path, features)
    assert kept["deleted"] == 0
    assert indexed_sources(tmp_path)["project1.user_features"] == 5

    removed = index_extract(tmp_path, features, "--delete-missing")
    assert removed["deleted"] == 1
    assert indexed_sources(tmp_path) == {
        "project1.events_sample": 2,
        "project1.user_features": 4,
    }


def test_full_project1_run_has_no_evaluate_stage_and_other_modes_are_unchanged() -> None:
    assert RUNNER_SCRIPT.selected_stage_names("all", "project1") == [
        "preflight",
        "extract",
        "generate",
        "validate",
        "chunk",
        "index",
        "alerts",
        "status",
    ]
    assert RUNNER_SCRIPT.selected_stage_names(
        "all", "project4"
    ) == RUNNER_SCRIPT.selected_stage_names("all", "project1")
    assert "evaluate" in RUNNER_SCRIPT.selected_stage_names("all", "sample")
    assert "evaluate" in RUNNER_SCRIPT.selected_stage_names("all", "local")


def test_the_airflow_dag_does_not_run_project1_mode() -> None:
    text = (REPO_ROOT / "dags" / "project5_local_rag_pipeline.py").read_text(encoding="utf-8")

    assert re.findall(r'"--mode",\s*"(\w+)"', text) == ["sample"]
    assert "project1" not in text.replace("project1_events_sample", "")


def test_only_the_api_source_is_marked_verified() -> None:
    contract = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))
    sources = {item["source_id"]: item for item in contract["sources"]}
    api_source = sources.pop("project1.api.features")

    assert contract["contract_status"] == "api_features_verified"
    assert contract["runtime_availability"] == "unverified"
    assert api_source["availability"] == "verified"
    assert api_source["verified_on"] == VERIFIED_ON
    assert api_source["ingestion_mode"] == "snapshot_on_request"
    assert sorted(sources) == [
        "project1.files.bronze_silver_gold",
        "project1.kafka.user_events",
        "project1.kafka.user_events_dlq",
        "project1.postgres.user_features",
    ]
    for other in sources.values():
        assert other["availability"] == "unverified"
        assert "verified_on" not in other
        assert other["ingestion_mode"].startswith("planned_")


def test_verification_records_its_date_method_target_and_evidence() -> None:
    verification = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))["verification"]
    evidence = " ".join(verification["what_was_verified"])

    assert verification["verified_on"] == VERIFIED_ON
    assert "project1.api.features" in verification["scope"]
    assert "No other source in this file." in verification["scope"]
    assert "Unauthenticated GET requests." in verification["read_with"]
    assert "no Real-time-personalization-pipeline database identity" in verification["read_with"]
    assert "used no credential" in verification["read_with"]
    assert verification["verified_against"] == (
        "http://127.0.0.1:8000, with Real-time-personalization-pipeline at commit fad69ef"
    )
    assert "GET /health answered with status healthy." in evidence
    assert "read 1,000 users in 1 page of 1,000" in evidence
    assert "user ids 5 to 1054" in evidence
    assert "was truncated: Real-time-personalization-pipeline held later users" in evidence
    assert "exactly the 17 contract fields" in evidence
    assert "user_id was an increasing integer" in evidence
    assert "the same features_computed_at: 2026-11-25T18:45:34.214822+00:00" in evidence
    assert "One pipeline run read the API" in evidence
    assert "It upserted 1,000 and deleted 0" in evidence
    assert "from 2,271 to 3,271 documents" in evidence
    assert "user_name or membership_tier" in evidence
    assert 2271 + 1000 == 3271


def test_verification_says_what_it_does_not_assert() -> None:
    verification = yaml.safe_load(CONTRACT_PATH.read_text(encoding="utf-8"))["verification"]
    not_asserted = " ".join(verification["not_asserted"])
    asserted = " ".join(
        [
            verification["scope"],
            verification["read_with"],
            verification["verified_against"],
            *verification["what_was_verified"],
        ]
    )

    assert "Not a database snapshot." in verification["what_a_walk_covers"]
    assert "running or reachable now" in not_asserted
    assert "correct or complete" in not_asserted
    assert "That a walk is a database snapshot." in not_asserted
    assert "Kafka, PostgreSQL or file sources of Real-time-personalization-pipeline" in not_asserted
    assert (
        "Batch-Lakehouse-Marketing-Analytics (with its warehouse layer) or "
        "ML-Pipeline-Anomaly-Detection"
    ) in not_asserted
    for other in (
        "Project 2",
        "Project 3",
        "Project 4",
        "project2",
        "project3",
        "project4",
        "Batch-Lakehouse-Marketing-Analytics",
        "ML-Pipeline-Anomaly-Detection",
    ):
        assert other not in asserted
    for other in ("Kafka", "PostgreSQL", "parquet", "5433", "9092"):
        assert other not in asserted
    for claim in ("correct", "complete", "running", "available"):
        assert claim not in asserted


def test_the_contract_describes_the_api_source() -> None:
    text = CONTRACT_PATH.read_text(encoding="utf-8")
    contract = yaml.safe_load(text)
    sources = {item["source_id"]: item for item in contract["sources"]}
    source = sources["project1.api.features"]
    settings = Project1ReadSettings()

    assert (source["source_system"], source["source_entity"]) == ("fastapi", "user_features")
    assert (source["domain_tag"], source["schema_version"]) == (
        "feature_store",
        "project1.features_api.v1",
    )
    assert source["expected_url_hint"] == "http://127.0.0.1:8000"
    assert source["endpoints_read"] == ["/health", "/features"]
    assert source["endpoints_never_called"] == ["/features/{user_id}", "/metrics"]
    assert source["field_count"] == 17
    assert tuple(item["name"] for item in source["fields"]) == FEATURE_FIELDS
    assert source["fields_never_accepted"] == ["user_name", "membership_tier"]
    assert tuple(source["fields_not_in_documents"]) == PER_PUBLISH_FIELDS
    assert source["read_limits"] == {
        "page_limit": settings.page_limit,
        "slice_limit": settings.slice_limit,
        "timeout_seconds": settings.timeout_seconds,
        "retries": 0,
    }
    assert (
        "AI-Decision-Intelligence-Layer does not read this table"
    ) in sources["project1.postgres.user_features"][
        "description"
    ]
    assert "No Project 1 connector." not in text
    assert "No Real-time-personalization-pipeline connector." not in text
    assert "No API probe." not in text
    assert "No RAG indexing." not in text
    assert "run with --mode project1" in text
    assert "No live run is recorded here yet." not in text
    assert "The live run is recorded under verification." in text
    assert "No PostgreSQL reader." in text
    assert "No Kafka consumer." in text
