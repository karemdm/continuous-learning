"""The local-only guard: only this server's own pages may talk to it.

Three checks run before any route:

- the ``Host`` header must be ``127.0.0.1:<port>`` or ``localhost:<port>``; otherwise a page on another
  name that resolves to the server (DNS rebinding) could read the API: 403 ``host_not_allowed``;
- a request that changes data (POST, PUT, PATCH, DELETE) must not carry an ``Origin`` or ``Referer`` of
  another site (cross-site request forgery): 403 ``origin_not_allowed``. A request with neither header (a
  script such as ``curl``) is allowed: browsers always send ``Origin`` on a cross-site change;
- a request to the API that the browser marks as sent by a page of another site or of another port
  (``Sec-Fetch-Site`` other than ``same-origin`` or ``none``) is refused whatever its method: 403
  ``origin_not_allowed``. A page of another site could otherwise make the server read through an ``<img>``
  (a ``GET`` carries no ``Origin``), for example list a network folder and so hand the credentials of the
  person to that network host. A navigation to the page itself is still allowed, and a request without the
  header (a script, an older browser) passes.
"""

from urllib.parse import urlsplit

from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send

from continuous_learning.core.errors_labels import HostNotAllowed, OriginNotAllowed
from continuous_learning.web.errors import error_response, pick_language

LOOPBACK_NAMES: tuple[str, ...] = ("127.0.0.1", "localhost")
UNSAFE_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
API_PREFIX = "/api/"
# The Sec-Fetch-Site values of a request the person or this server's own pages made
OWN_FETCH_SITES: frozenset[str] = frozenset({"same-origin", "none"})


def allowed_hosts(port: int) -> frozenset[str]:
    """Give the ``Host`` values that name this server.

    Args:
        port: the port of the server.

    Returns:
        ``127.0.0.1:<port>`` and ``localhost:<port>``.
    """
    return frozenset(f"{name}:{port}" for name in LOOPBACK_NAMES)


def is_own_origin(value: str, hosts: frozenset[str]) -> bool:
    """Tell whether an ``Origin`` or ``Referer`` URL belongs to this server.

    Args:
        value: the header value (``null`` and unparsable values are foreign).
        hosts: the ``Host`` values of this server.

    Returns:
        True if the scheme is http and the host and port are this server's.
    """
    try:
        parts = urlsplit(value)
    except ValueError:
        return False
    return parts.scheme == "http" and parts.netloc.lower() in hosts


class LocalOnly:
    """ASGI middleware that refuses foreign ``Host`` and cross-site ``Origin`` / ``Referer`` headers.

    Attributes:
        app: the wrapped application.
        hosts: the ``Host`` values accepted.
        language: the language of the refusal when the request names none.
    """

    def __init__(self, app: ASGIApp, port: int, language: str) -> None:
        self.app = app
        self.hosts = allowed_hosts(port)
        self.language = language

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        """Run the checks, then pass the request on or answer 403.

        Args:
            scope: the ASGI scope; only ``http`` requests are checked (the app has no other kind).
            receive: the ASGI receive channel.
            send: the ASGI send channel.
        """
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = Headers(scope=scope)
        error = self._refusal(scope["method"], scope["path"], headers)
        if error is None:
            await self.app(scope, receive, send)
            return
        lang = pick_language(headers.get("accept-language"), self.language)
        response = error_response(error.code, error.params, lang)
        await response(scope, receive, send)

    def _refusal(self, method: str, path: str, headers: Headers) -> HostNotAllowed | OriginNotAllowed | None:
        """Decide whether a request is refused.

        Args:
            method: the HTTP method.
            path: the path of the request.
            headers: the request headers.

        Returns:
            The error to answer with, or None when the request may pass.
        """
        host = headers.get("host", "")
        if host.lower() not in self.hosts:
            return HostNotAllowed(host)
        if method in UNSAFE_METHODS:
            for name in ("origin", "referer"):
                value = headers.get(name)
                if value is not None and not is_own_origin(value, self.hosts):
                    return OriginNotAllowed(value)
        site = headers.get("sec-fetch-site")
        if site is not None and site.lower() not in OWN_FETCH_SITES and path.startswith(API_PREFIX):
            return OriginNotAllowed(headers.get("origin") or headers.get("referer") or site)
        return None
