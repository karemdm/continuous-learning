"""The security headers of every answer: what a page of the application may load, and who may frame it.

- ``Content-Security-Policy``: scripts, styles, fonts and requests come from the server itself; images also
  from ``data:`` and ``blob:`` URLs (the masks and the canvas exports); no other site may frame a page, and
  forms post only to the server. The interface has no inline script or ``style`` attribute
  (``shell/dom.js`` sets the style through the CSSOM, which the policy allows); its one JSON data block
  (``page-modules`` in ``base.html``) is never run, so the policy has nothing to allow for it.
- ``X-Frame-Options: DENY`` for browsers that do not read ``frame-ancestors``.
- ``X-Content-Type-Options: nosniff``: a file is used only as the type the server names.
- ``Referrer-Policy: same-origin``: another site never gets the address of a page. ``no-referrer`` is not
  used because it makes the browser send ``Origin: null`` on the application's own changes, which the
  local-only guard refuses (``guard.py``).
- ``Cross-Origin-Resource-Policy: same-origin``: a page of another site cannot load an image, a mask or an
  answer of the API as an ``<img>`` or ``<script>`` (the browser blocks it), so it cannot tell from a load
  or an error which projects and images exist, nor show the images of the person.
- ``Cross-Origin-Opener-Policy: same-origin``: a page of another site that opens the application in a window
  gets no handle on it.

A header a route already set is kept.
"""

from functools import partial

from starlette.datastructures import MutableHeaders
from starlette.types import ASGIApp, Message, Receive, Scope, Send

CONTENT_SECURITY_POLICY = "; ".join(
    (
        "default-src 'self'",
        "img-src 'self' data: blob:",
        "style-src 'self'",
        "script-src 'self'",
        "frame-ancestors 'none'",
        "base-uri 'none'",
        "form-action 'self'",
    )
)
SECURITY_HEADERS: dict[str, str] = {
    "Content-Security-Policy": CONTENT_SECURITY_POLICY,
    "X-Frame-Options": "DENY",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Cross-Origin-Opener-Policy": "same-origin",
}


async def send_with_headers(send: Send, message: Message) -> None:
    """Send an ASGI message, adding ``SECURITY_HEADERS`` to the start of an answer.

    Args:
        send: the ASGI send channel.
        message: the message.
    """
    if message["type"] == "http.response.start":
        headers = MutableHeaders(scope=message)
        for name, value in SECURITY_HEADERS.items():
            headers.setdefault(name, value)
    await send(message)


class SecurityHeaders:
    """ASGI middleware that adds ``SECURITY_HEADERS`` to every HTTP answer.

    Attributes:
        app: the wrapped application.
    """

    def __init__(self, app: ASGIApp) -> None:
        """Wrap an application.

        Args:
            app: the application.
        """
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the application and add the headers to the start of each HTTP answer.

        Args:
            scope: the ASGI scope.
            receive: the ASGI receive channel.
            send: the ASGI send channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        await self.app(scope, receive, partial(send_with_headers, send))
