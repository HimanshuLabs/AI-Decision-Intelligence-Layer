"""A stand-in for the Real-time-personalization-pipeline feature API, for tests only.

It listens on 127.0.0.1 on a free port and answers GET /health and
GET /features the way the feature pipeline does: keyset pages by integer user_id, with
items, count and next_after_user_id. A test changes its behaviour through the
attributes of the server object. Every request it receives is recorded.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

FEATURES_COMPUTED_AT = "2026-11-17T14:17:00.885962+00:00"
PAGE_LIMIT_MAX = 1000


def feature_row(user_id: int, **overrides: Any) -> dict[str, Any]:
    """Return one row in the shape of GET /features, with made-up values."""
    row: dict[str, Any] = {
        "user_id": user_id,
        "total_events": 7 + user_id % 5,
        "page_view_count": user_id % 3,
        "product_view_count": 3,
        "add_to_cart_count": 0,
        "purchase_count": user_id % 2,
        "search_count": 0,
        "avg_event_price": 2660.21,
        "max_event_price": 2959.26,
        "last_event_timestamp": "2026-11-17T13:51:10.128874+00:00",
        "unique_products_interacted": 1,
        "avg_engagement_score": 22.68,
        "avg_purchase_probability": 0.1297,
        "total_spend": 0.0,
        "session_count": 1,
        "recency_hours": 0.43,
        "features_computed_at": FEATURES_COMPUTED_AT,
    }
    row.update(overrides)
    return row


class StandInServer(ThreadingHTTPServer):
    """Server state a test can change."""

    daemon_threads = True

    def __init__(self) -> None:
        super().__init__(("127.0.0.1", 0), StandInHandler)
        self.rows: list[dict[str, Any]] = []
        self.requests: list[tuple[str, str]] = []
        self.health_status = 200
        self.health_body: Any = {"status": "healthy", "postgres": "connected"}
        self.features_status = 200
        self.features_delay_seconds = 0.0
        self.redirect_to: str | None = None
        self.raw_features_body: bytes | None = None
        self.change_page: Callable[[dict[str, Any], int], dict[str, Any]] | None = None

    def handle_error(self, request: Any, client_address: Any) -> None:
        """A client that closes the connection early is not an error of the stand-in."""
        if isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)

    @property
    def port(self) -> int:
        return int(self.server_address[1])

    def paths(self) -> list[str]:
        return [path for _, path in self.requests]

    def page(self, after_user_id: int, limit: int) -> dict[str, Any]:
        ordered = sorted(self.rows, key=lambda row: row["user_id"])
        later = [row for row in ordered if row["user_id"] > after_user_id]
        items = later[:limit]
        has_more = len(later) > limit
        return {
            "items": items,
            "count": len(items),
            "next_after_user_id": items[-1]["user_id"] if has_more else None,
        }


class StandInHandler(BaseHTTPRequestHandler):
    server: StandInServer

    def log_message(self, format: str, *args: object) -> None:
        """Keep the test output quiet."""

    def _send(self, status: int, body: bytes, content_type: str = "application/json") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, payload: Any) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"))

    def _record(self) -> None:
        self.server.requests.append((self.command, self.path))

    def do_POST(self) -> None:  # noqa: N802 - name required by http.server
        self._record()
        self._send_json(405, {"detail": "Method Not Allowed"})

    def do_GET(self) -> None:  # noqa: N802 - name required by http.server
        self._record()
        server = self.server
        parts = urlsplit(self.path)

        if parts.path == "/health":
            self._send_json(server.health_status, server.health_body)
            return
        if parts.path != "/features":
            self._send_json(404, {"detail": "Not Found"})
            return

        if server.features_delay_seconds:
            time.sleep(server.features_delay_seconds)
        if server.redirect_to is not None:
            self.send_response(302)
            self.send_header("Location", server.redirect_to)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if server.features_status != 200:
            self._send_json(server.features_status, {"detail": "Feature lookup failed"})
            return
        if server.raw_features_body is not None:
            self._send(200, server.raw_features_body)
            return

        query = parse_qs(parts.query)
        try:
            after_user_id = int(query["after_user_id"][0])
            limit = int(query["limit"][0])
        except (KeyError, ValueError):
            self._send_json(422, {"detail": "bad parameters"})
            return
        if after_user_id < 0 or not 1 <= limit <= PAGE_LIMIT_MAX:
            self._send_json(422, {"detail": "bad parameters"})
            return

        page = server.page(after_user_id, limit)
        if server.change_page is not None:
            page = server.change_page(page, after_user_id)
        self._send_json(200, page)


@contextmanager
def running_stand_in(row_count: int = 0) -> Iterator[StandInServer]:
    """Run the stand-in on a free loopback port for the length of the block."""
    server = StandInServer()
    server.rows = [feature_row(10 * number + 7) for number in range(1, row_count + 1)]
    thread = threading.Thread(
        target=server.serve_forever,
        kwargs={"poll_interval": 0.01},
        daemon=True,
    )
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
