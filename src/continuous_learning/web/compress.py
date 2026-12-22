"""Compression of the JSON answers of the API: a big list or the dictionary of texts travels as gzip.

Only a request that asks for JSON (``Accept: application/json``, as ``shell/api.js`` does) under ``/api/`` is
compressed. Images, thumbnails and downloads are left as they are: they are already compressed, and a range
of a file must stay a range. An answer under ``MINIMUM_BYTES`` is sent as it is.
"""

from starlette.datastructures import Headers
from starlette.middleware.gzip import GZipMiddleware
from starlette.types import ASGIApp, Receive, Scope, Send

MINIMUM_BYTES = 1024
LEVEL = 5  # between the speed of 1 and the size of 9: a 360 KB dictionary takes a few milliseconds


def wants_json(scope: Scope) -> bool:
    """Tell whether a request is one the API answers in JSON.

    Args:
        scope: the ASGI scope of the request.

    Returns:
        True for a request under ``/api/`` that accepts ``application/json``.
    """
    accept = Headers(scope=scope).get("accept", "")
    return str(scope["path"]).startswith("/api/") and "application/json" in accept


class JsonGzip:
    """Compress the JSON answers of the API for a client that accepts gzip.

    Args:
        app: the application to wrap.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.gzip = GZipMiddleware(app, minimum_size=MINIMUM_BYTES, compresslevel=LEVEL)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Pass the request through gzip when it asks for JSON, else straight to the application.

        Args:
            scope: the ASGI scope.
            receive: receives the events of the request.
            send: sends the events of the answer.
        """
        if scope["type"] == "http" and wants_json(scope):
            await self.gzip(scope, receive, send)
        else:
            await self.app(scope, receive, send)
