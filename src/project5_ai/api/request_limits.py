"""Limits on what one request may send and on what one refusal may send back.

Both numbers are fixed in the code. They are not settings: no operator needs a
larger request than the API accepts, and a limit that can be switched off is
not a limit.

MAX_REQUEST_BODY_BYTES. The largest valid request is a /answer body whose
query is 2,000 characters long. Written as JSON with every character escaped
that is 12,000 bytes, and the other fields add a few hundred. 65,536 bytes is
more than five times that, and small enough that refusing a body costs little.

MAX_VALIDATION_ERROR_ITEMS. A valid request has at most a dozen fields, so 20
items name every field a careful client can get wrong. A body with thousands
of unknown fields gets 20 items and one more that says how many were left out.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, MutableMapping
from typing import Any, Final

MAX_REQUEST_BODY_BYTES: Final[int] = 65_536
MAX_VALIDATION_ERROR_ITEMS: Final[int] = 20
BODY_METHODS: Final[frozenset[str]] = frozenset({"POST", "PUT", "PATCH", "DELETE"})

Scope = MutableMapping[str, Any]
Message = MutableMapping[str, Any]
Receive = Callable[[], Awaitable[Message]]
Send = Callable[[Message], Awaitable[None]]
# Called with the scope and the declared length (None when the body was sent
# without one). It sends the whole refusal.
RejectBody = Callable[[Scope, int | None, Send], Awaitable[None]]


class _BodyTooLarge(Exception):
    """Raised inside the application when the body passes the limit while it is read."""


def declared_content_length(scope: Scope) -> int | None:
    """Return the Content-Length of a request, or None when there is no usable one."""
    for name, value in scope.get("headers", ()):
        if name.lower() == b"content-length":
            text = value.decode("latin-1").strip()
            return int(text) if text.isdigit() else None
    return None


class RequestBodyLimitMiddleware:
    """Refuse a request whose body is larger than the limit.

    A request that declares its length is refused before any of its body is
    read. A request that declares none (a chunked body) is counted as it
    arrives and refused as soon as the count passes the limit; the rest of the
    body is not read. Requests without a body, such as every GET, pass through
    untouched, and no response is ever limited.
    """

    def __init__(self, app: Any, *, max_bytes: int, reject: RejectBody) -> None:
        self._app = app
        self._max_bytes = max_bytes
        self._reject = reject

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope.get("type") != "http" or scope.get("method") not in BODY_METHODS:
            await self._app(scope, receive, send)
            return

        declared = declared_content_length(scope)
        if declared is not None and declared > self._max_bytes:
            await self._reject(scope, declared, send)
            return

        received = 0
        over_limit = False
        response_started = False

        async def limited_receive() -> Message:
            nonlocal received, over_limit
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self._max_bytes:
                    over_limit = True
                    raise _BodyTooLarge
            return message

        async def guarded_send(message: Message) -> None:
            # The web framework turns an error while a body is read into a
            # response of its own. Once the body is over the limit, that
            # response is dropped: the refusal below is the only answer.
            nonlocal response_started
            if over_limit and not response_started:
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self._app(scope, limited_receive, guarded_send)
        except _BodyTooLarge:
            if response_started:
                raise

        if over_limit and not response_started:
            await self._reject(scope, declared, send)
