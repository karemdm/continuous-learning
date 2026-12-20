"""The size limit of a request body: a body larger than ``BODY_BYTES_MAX`` is refused before a route reads it.

The largest real body is a polygon-and-mask label sent as JSON, with each mask a PNG in base64. A body that
says its size (``Content-Length``) is refused at once; one that does not is counted while it arrives and
refused when it passes the limit, so the server never holds more than the limit. Both answer 413
``request_too_large``. An upload of files (``multipart/form-data``) is not counted here: its files go to disk
as they arrive, and the parser of the framework limits the number of parts (``web/errors.py`` names that).
"""

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from continuous_learning.core.errors_labels import RequestTooLarge
from continuous_learning.web.errors import error_response, pick_language

MIB = 1024 * 1024
BODY_BYTES_MAX = 96 * MIB  # above the masks of one image at their total limit, in base64
MULTIPART = "multipart/form-data"


def declared_size(headers: Headers) -> int | None:
    """Read the size a request says its body has.

    Args:
        headers: the request headers.

    Returns:
        The ``Content-Length`` in bytes, or None when it is missing or not a number.
    """
    value = headers.get("content-length")
    if value is None or not value.isdigit():
        return None
    return int(value)


async def read_body(receive: Receive, limit: int) -> list[Message] | None:
    """Read the whole body of a request, up to a limit.

    Args:
        receive: the ASGI receive channel.
        limit: the most bytes to read.

    Returns:
        The messages read, in order, or None as soon as the body passes ``limit``.
    """
    messages: list[Message] = []
    size = 0
    while True:
        message = await receive()
        messages.append(message)
        if message["type"] != "http.request":
            return messages
        size += len(message.get("body", b""))
        if size > limit:
            return None
        if not message.get("more_body", False):
            return messages


class BodyLimit:
    """ASGI middleware that answers 413 for a body larger than the limit.

    Attributes:
        app: the wrapped application.
        limit: the most bytes a body may have.
        language: the language of the refusal when the request names none.
    """

    def __init__(self, app: ASGIApp, language: str, limit: int = BODY_BYTES_MAX) -> None:
        self.app = app
        self.limit = limit
        self.language = language

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request on, or answer 413 when its body is too large.

        Args:
            scope: the ASGI scope; only ``http`` requests are checked.
            receive: the ASGI receive channel.
            send: the ASGI send channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        if headers.get("content-type", "").lower().startswith(MULTIPART):
            await self.app(scope, receive, send)
            return
        size = declared_size(headers)
        messages = None if size is not None and size > self.limit else await read_body(receive, self.limit)
        if messages is None:
            await self.refuse(scope, receive, send, headers)
            return
        await self.app(scope, Replay(messages, receive), send)

    async def refuse(self, scope: Scope, receive: Receive, send: Send, headers: Headers) -> None:
        """Answer 413 ``request_too_large``.

        Args:
            scope: the ASGI scope.
            receive: the ASGI receive channel.
            send: the ASGI send channel.
            headers: the request headers (for the language).
        """
        error = RequestTooLarge()
        lang = pick_language(headers.get("accept-language"), self.language)
        response = error_response(error.code, error.params, lang)
        response.headers["connection"] = "close"  # the rest of the body is not read
        await response(scope, receive, send)


class Replay:
    """A receive channel that hands out the messages already read, then those of the live channel.

    Attributes:
        pending: the messages read by ``read_body`` and not handed out yet.
        receive: the live channel (for the disconnect after the body).
    """

    def __init__(self, messages: list[Message], receive: Receive) -> None:
        self.pending = list(messages)
        self.receive = receive

    async def __call__(self) -> Message:
        """Give the next message.

        Returns:
            The next message read before, else the next one of the live channel.
        """
        return self.pending.pop(0) if self.pending else await self.receive()
