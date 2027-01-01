"""How a command reaches the API: the running server, or the same app run inside the command.

A command asks for ``connect`` and calls ``Transport.call``; it never knows which one answers. When a server
answers on the port, the command is a client of it. When none does, the app starts in the process of the
command (its lifespan opens the workspace, so only one instance holds it, as with ``serve``) and stops at the
end. Either way the routes, the errors and the jobs are the ones of the interface.

The server is reached directly, never through a proxy of the environment (``HTTP_PROXY``): a proxy would get
every request and answer of the command, and could not reach the loopback address of this computer anyway.
"""

import importlib
import json
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, MutableMapping
from contextlib import AbstractContextManager, contextmanager
from typing import TYPE_CHECKING, Any, Protocol

from continuous_learning.core.config import Settings
from continuous_learning.core.errors import Params
from continuous_learning.core.errors_projects import ServerLost, ServerOtherWorkspace
from continuous_learning.core.logs import silent_logging
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import workspace_key

if TYPE_CHECKING:
    import asyncio

    from fastapi import FastAPI

    from continuous_learning.core.scheduler import Scheduler

PROBE_SECONDS = 5.0  # no server refuses at once; only one busy with an import answers late
CALL_SECONDS = 600.0  # a route that works (an import) may take a while
START_SECONDS = 30.0  # a server that holds the workspace and does not listen yet is still starting
POLL_SECONDS = 0.5
HEALTH = "/api/health"
# the modules of the API routes the commands call (``web/app.py``): the app a command runs inside itself reads
# and builds only these, not the ~240 routes of the whole app
COMMAND_ROUTERS = (
    "projects.projects_api",
    "projects.types_api",
    "projects.archive_api",
    "images.images_import_api",
    "images.images_notes_api",
    "imports.labeled_import_api",
    "imports.boxes_import_api",
    "imports.shapes_import_api",
    "imports.export_api",
    "imports.results_export_api",
    "models.learn_api",
    "models.models_api",
    "system.jobs_api",
    "system.ml_api",
    "system.cleanup_api",
    "system.trash_api",
    "system.server_api",
)
# Opens the URLs of the local server, ignoring the proxies of the environment
LOCAL = urllib.request.build_opener(urllib.request.ProxyHandler({}))

JsonValue = Any


class ApiError(Exception):
    """An error answered by the API: the status, the stable code, its parameters and the translated text."""

    def __init__(self, status: int, code: str, detail: str, params: Params | None = None) -> None:
        """Keep what the API answered.

        Args:
            status: the HTTP status.
            code: the stable error code (``{detail, code, params}`` of the API).
            detail: the text in the language of the request.
            params: the values of the error.
        """
        super().__init__(detail)
        self.status = status
        self.code = code
        self.detail = detail
        self.params = params or {}


class Exchange:
    """One request seen from the app side of ASGI: it gives the body to read and keeps the answer.

    Attributes:
        status: the HTTP status of the answer.
        chunks: the pieces of the body of the answer.
    """

    def __init__(self, data: bytes) -> None:
        """Prepare the request body.

        Args:
            data: the body of the request.
        """
        self.pending = [{"type": "http.request", "body": data, "more_body": False}]
        self.status = 200
        self.chunks: list[bytes] = []

    async def receive(self) -> MutableMapping[str, Any]:
        """Give the next event of the request (the body, then a disconnect).

        Returns:
            The ASGI event.
        """
        return self.pending.pop(0) if self.pending else {"type": "http.disconnect"}

    async def send(self, message: MutableMapping[str, Any]) -> None:
        """Take one event of the answer.

        Args:
            message: the ASGI event (start with the status, or a piece of the body).
        """
        if message["type"] == "http.response.start":
            self.status = message["status"]
        elif message["type"] == "http.response.body":
            self.chunks.append(message.get("body", b""))


class Transport(Protocol):
    """Something that sends a request to the API and gives back its answer."""

    def call(self, method: str, path: str, body: JsonValue = None) -> JsonValue:
        """Send one request.

        Args:
            method: ``GET``, ``POST``...
            path: the path under the host, such as ``/api/projects``.
            body: a JSON value for the body, or None.

        Returns:
            The decoded JSON of the answer (None when it has none).

        Raises:
            ApiError: if the API answers with an error status.
            ServerLost: if the running server stops answering.
        """


def reply_or_error(status: int, raw: bytes) -> JsonValue:
    """Turn the status and the bytes of an answer into its JSON, or into an ``ApiError``.

    Args:
        status: the HTTP status.
        raw: the body of the answer.

    Returns:
        The decoded JSON (None for an empty body).

    Raises:
        ApiError: if the status is 300 or more (a redirect is not an answer to what was asked).
    """
    try:
        data = json.loads(raw) if raw else None
    except ValueError:
        data = None
    if status < 300:
        return data
    fields = data if isinstance(data, dict) else {}
    detail = fields.get("detail")
    raise ApiError(
        status,
        str(fields.get("code", "unknown")),
        detail if isinstance(detail, str) else f"HTTP {status}",
        fields.get("params") or {},
    )


class HttpTransport:
    """Calls a server that is already running on the loopback address."""

    def __init__(self, settings: Settings) -> None:
        """Keep where the server is.

        Args:
            settings: the host, the port and the language of the requests.
        """
        self.base = f"http://{settings.host}:{settings.port}"
        self.port = settings.port
        self.language = settings.language

    def call(self, method: str, path: str, body: JsonValue = None) -> JsonValue:
        """Send one request to the server.

        Args:
            method: the HTTP method.
            path: the path under the host.
            body: a JSON value for the body, or None.

        Returns:
            The decoded JSON of the answer.

        Raises:
            ApiError: if the server answers with an error status.
            ServerLost: if the server does not answer (it stopped, or the connection broke or timed out).
        """
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(
            self.base + path,
            data=data,
            method=method,
            headers={"Content-Type": "application/json", "Accept-Language": self.language},
        )
        try:
            with LOCAL.open(request, timeout=CALL_SECONDS) as answer:
                return reply_or_error(answer.status, answer.read())
        except urllib.error.HTTPError as error:
            return reply_or_error(error.code, error.read())
        except OSError as error:  # refused, reset or timed out: the server went away
            raise ServerLost(self.port) from error


class InProcessTransport:
    """Calls the app run inside this process, through ASGI, with no socket."""

    def __init__(self, app: "FastAPI", settings: Settings, loop: "asyncio.AbstractEventLoop") -> None:
        """Keep the app, which the caller started with its lifespan.

        Args:
            app: the running application.
            settings: the port (for the ``Host`` the guard accepts) and the language.
            loop: the event loop that runs the requests.
        """
        self.app = app
        self.host = f"{settings.host}:{settings.port}"
        self.language = settings.language
        self.loop = loop

    def hold_jobs(self) -> AbstractContextManager[None]:
        """Keep the app from starting any job while the block lasts: a job queued meanwhile only waits.

        Returns:
            A context manager for the block that queues without running.
        """
        scheduler: Scheduler = self.app.state.scheduler
        return scheduler.hold()

    def call(self, method: str, path: str, body: JsonValue = None) -> JsonValue:
        """Send one request to the app.

        Args:
            method: the HTTP method.
            path: the path under the host.
            body: a JSON value for the body, or None.

        Returns:
            The decoded JSON of the answer.

        Raises:
            ApiError: if the app answers with an error status.
        """
        data = b"" if body is None else json.dumps(body).encode()
        done = self.loop.run_until_complete(self.asgi(method, path, data))
        return reply_or_error(done.status, b"".join(done.chunks))

    async def asgi(self, method: str, path: str, data: bytes) -> Exchange:
        """Run one request through the ASGI interface of the app.

        Args:
            method: the HTTP method.
            path: the path, with an optional query.
            data: the body.

        Returns:
            The exchange, which holds the status and the body of the answer.
        """
        route, _, query = path.partition("?")
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": method,
            "scheme": "http",
            "path": route,
            "raw_path": route.encode(),
            "query_string": query.encode(),
            "headers": [
                (b"host", self.host.encode()),
                (b"content-type", b"application/json"),
                (b"content-length", str(len(data)).encode()),
                (b"accept-language", self.language.encode()),
            ],
            "server": (self.host.split(":")[0], int(self.host.split(":")[1])),
            "client": ("127.0.0.1", 0),
        }
        exchange = Exchange(data)
        await self.app(scope, exchange.receive, exchange.send)
        return exchange


def health_of(settings: Settings) -> JsonObject | None:
    """Ask the server on the port of the settings how it is.

    Args:
        settings: the host and the port.

    Returns:
        The answer of ``/api/health`` if it says ``ok``, else None (nothing or something else answers).
    """
    try:
        with LOCAL.open(f"http://{settings.host}:{settings.port}{HEALTH}", timeout=PROBE_SECONDS) as answer:
            data = json.loads(answer.read())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("status") == "ok" else None


def wait_for_server(settings: Settings, seconds: float = START_SECONDS) -> bool:
    """Wait for the server that holds the workspace to start listening on the port.

    The server opens the workspace (and takes its lock) before it listens, so for a few seconds the lock is
    held while nothing answers.

    Args:
        settings: the host and the port.
        seconds: how long to wait at most.

    Returns:
        True as soon as the server answers, False if it does not within ``seconds``.
    """
    deadline = time.monotonic() + seconds
    while health_of(settings) is None:
        if time.monotonic() >= deadline:
            return False
        time.sleep(POLL_SECONDS)
    return True


def build_app(settings: Settings, *, warm: bool = False, routers: tuple[str, ...] | None = None) -> "FastAPI":
    """Build the web application, reading its modules only now.

    The web application and the modules it loads are the slowest part of the start-up, so the command line
    reads them only for a command that runs the app itself (``serve``, or a command with no server on the
    port): ``--help``, ``--version`` and the commands that ask a running server do not wait for them.

    Args:
        settings: the process settings.
        warm: prepare at the start what the first visit needs (``serve`` does).
        routers: None for the whole app (``serve``); else the modules of the only API routes to build.

    Returns:
        The FastAPI application, not started yet.
    """
    module = importlib.import_module("continuous_learning.web.app")
    app: FastAPI = module.create_app(settings, warm=warm, routers=routers)
    return app


@contextmanager
def connect(settings: Settings) -> Iterator[Transport]:
    """Give a transport to the API: the running server, or the app started for the length of the block.

    Args:
        settings: the process settings; the port tells where to look for the server.

    Yields:
        The transport.

    Raises:
        AppError: ``ServerOtherWorkspace`` if the server on the port works on another data folder;
            ``WorkspaceInUse`` (from the lifespan) if no server answers and the workspace is held.
    """
    health = health_of(settings)
    if health is not None:
        served = health.get("workspace")
        # a server that does not tell its folder is trusted, as before
        if served is not None and served != workspace_key(settings.workspace):
            raise ServerOtherWorkspace(settings.port)
        yield HttpTransport(settings)
        return
    with silent_logging():
        app = build_app(settings, routers=COMMAND_ROUTERS)
        loop = importlib.import_module("asyncio").new_event_loop()  # only the in-process transport needs it
        context = app.router.lifespan_context(app)
        try:
            loop.run_until_complete(context.__aenter__())
            try:
                yield InProcessTransport(app, settings, loop)
            finally:
                loop.run_until_complete(context.__aexit__(None, None, None))
        finally:
            loop.close()
