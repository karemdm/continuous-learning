import json
import logging
import socket
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
import uvicorn
from starlette.routing import Match

from continuous_learning.cli_api.transport import (
    COMMAND_ROUTERS,
    ApiError,
    HttpTransport,
    connect,
    health_of,
    reply_or_error,
    wait_for_server,
)
from continuous_learning.core.config import Settings
from continuous_learning.core.errors import AppError
from continuous_learning.core.workspace import Workspace
from continuous_learning.web.app import API_ROUTERS, create_app

# what the commands call (cli_api/*_cmd.py), with an id in place of each value
COMMAND_CALLS = [
    ("GET", "/api/health"),
    ("GET", "/api/projects"),
    ("POST", "/api/projects"),
    ("GET", "/api/projects/p"),
    ("GET", "/api/projects/p/types/t"),
    ("DELETE", "/api/projects/p"),
    ("POST", "/api/projects/p/images/import-folder"),
    ("POST", "/api/projects/p/labeled-import/folder/preview"),
    ("POST", "/api/projects/p/labeled-import/folder"),
    ("POST", "/api/projects/p/labeled-import/csv"),
    ("POST", "/api/projects/p/labeled-import/boxes"),
    ("POST", "/api/projects/p/labeled-import/shapes/preview"),
    ("POST", "/api/projects/p/labeled-import/shapes"),
    ("GET", "/api/projects/p/types/t/notes"),
    ("POST", "/api/projects/p/types/t/learn"),
    ("POST", "/api/projects/p/types/t/train"),
    ("POST", "/api/projects/p/types/t/predict"),
    ("GET", "/api/projects/p/types/t/models"),
    ("GET", "/api/projects/p/types/t/models/current"),
    ("POST", "/api/projects/p/types/t/models/1/current"),
    ("POST", "/api/projects/p/types/t/models/1/measure"),
    ("POST", "/api/projects/p/types/t/models/1/export"),
    ("POST", "/api/projects/p/export"),
    ("POST", "/api/projects/p/export/training-set"),
    ("POST", "/api/projects/p/export/results"),
    ("POST", "/api/projects/p/archive"),
    ("POST", "/api/archives/import"),
    ("GET", "/api/families"),
    ("GET", "/api/jobs"),
    ("GET", "/api/jobs/j"),
    ("POST", "/api/jobs/j/cancel"),
    ("DELETE", "/api/jobs"),
    ("GET", "/api/trash"),
    ("POST", "/api/trash/c/restore"),
    ("DELETE", "/api/trash/c"),
    ("POST", "/api/storage/trash/clear"),
    ("POST", "/api/server/stop"),
]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def settings(tmp_path):
    return Settings(workspace=tmp_path / "home", port=free_port())


@pytest.fixture
def quiet(tmp_path):
    """Settings whose port is held, so nothing listens on it and no other test can be given it (a port from
    ``free_port`` may be taken by a server of a test running beside this one, and would then answer)."""
    with socket.socket() as held:
        held.bind(("127.0.0.1", 0))
        yield Settings(workspace=tmp_path / "home", port=held.getsockname()[1])


def test_an_error_status_becomes_an_api_error():
    raw = json.dumps({"detail": "Not here", "code": "project_not_found", "params": {"id": "x"}}).encode()
    with pytest.raises(ApiError) as info:
        reply_or_error(404, raw)
    assert (info.value.status, info.value.code, info.value.detail) == (404, "project_not_found", "Not here")
    assert info.value.params == {"id": "x"}


def test_an_error_status_without_json_still_raises():
    with pytest.raises(ApiError) as info:
        reply_or_error(500, b"<html>")
    assert (info.value.code, info.value.detail) == ("unknown", "HTTP 500")


def test_a_redirect_is_not_a_success():
    with pytest.raises(ApiError) as info:
        reply_or_error(307, b"")
    assert (info.value.status, info.value.detail) == (307, "HTTP 307")


def test_a_good_status_gives_the_json_or_none():
    assert reply_or_error(200, b'{"a": 1}') == {"a": 1}
    assert reply_or_error(204, b"") is None


def test_no_server_means_not_running(quiet):
    assert health_of(quiet) is None


def test_waiting_for_a_server_that_never_starts_gives_up(settings):
    assert wait_for_server(settings, seconds=0.2) is False


def test_waiting_for_a_server_that_starts_late_returns_as_soon_as_it_answers(settings):
    started = []
    timer = threading.Timer(1.0, lambda: started.append(start_server(settings)))
    timer.start()
    try:
        assert wait_for_server(settings, seconds=30) is True
    finally:
        timer.join()
        server, thread = started[0]
        server.should_exit = True
        thread.join(timeout=30)


def test_a_busy_server_that_answers_late_is_still_a_running_server(settings):
    class Slow(BaseHTTPRequestHandler):
        def do_GET(self):
            time.sleep(1.5)  # longer than the one second the probe once waited
            body = b'{"status": "ok"}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer((settings.host, settings.port), Slow)
    threading.Thread(target=server.handle_request, daemon=True).start()
    try:
        assert health_of(settings) == {"status": "ok"}
    finally:
        server.server_close()


def test_without_a_server_the_app_runs_inside_the_command(quiet):
    with connect(quiet) as api:
        created = api.call("POST", "/api/projects", {"name": "Demo"})
        listing = api.call("GET", "/api/projects")
        with pytest.raises(ApiError) as info:
            api.call("GET", "/api/projects/nope")
    assert [project["id"] for project in listing["projects"]] == [created["id"]]
    assert info.value.status == 404
    assert info.value.code


def test_only_one_instance_holds_the_workspace(quiet):
    held = Workspace.open(quiet.workspace)
    try:
        with pytest.raises(AppError) as info, connect(quiet):
            pass
    finally:
        held.close()
    assert info.value.code == "workspace_in_use"


def start_server(settings: Settings) -> tuple[uvicorn.Server, threading.Thread]:
    config = uvicorn.Config(create_app(settings), host=settings.host, port=settings.port, log_level="error")
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):
        if health_of(settings) is not None:
            break
        time.sleep(0.1)
    return server, thread


def test_a_server_of_another_data_folder_is_refused_and_left_alone(settings, tmp_path):
    server, thread = start_server(settings)
    other = replace(settings, workspace=tmp_path / "other")
    try:
        with pytest.raises(AppError) as info, connect(other):
            pass
        with connect(settings) as api:
            assert api.call("GET", "/api/projects")["projects"] == []
    finally:
        server.should_exit = True
        thread.join(timeout=30)
    assert info.value.code == "server_other_workspace"
    assert info.value.params == {"port": settings.port}
    assert not other.workspace.exists()


def test_with_a_server_the_command_is_its_client_even_with_a_proxy_set(settings, monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")  # nothing listens there: a proxied call would fail
    server, thread = start_server(settings)
    try:
        with connect(settings) as api:
            assert isinstance(api, HttpTransport)
            api.call("POST", "/api/projects", {"name": "Remote"})
            assert api.call("GET", "/api/projects")["projects"][0]["name"] == "Remote"
            with pytest.raises(ApiError) as info:
                api.call("GET", "/api/projects/nope")
            assert info.value.status == 404
    finally:
        server.should_exit = True
        thread.join(timeout=30)


def test_the_app_run_inside_the_command_prints_no_raw_error_lines(settings, capsys):
    root = logging.getLogger()
    held = root.handlers[:]
    root.handlers.clear()  # a command line process has no handler: warnings would reach the last resort
    try:
        with connect(settings):
            logging.getLogger("x").warning("folder_not_found: path=/secret")
    finally:
        root.handlers[:] = held
    assert capsys.readouterr().err == ""


def test_a_server_that_stops_answering_becomes_server_lost(quiet):
    with pytest.raises(AppError) as info:
        HttpTransport(quiet).call("GET", "/api/projects")
    assert info.value.code == "server_lost"
    assert info.value.params == {"port": quiet.port}


def router_of(app, method, path):
    # the router of a ``web/api`` module that answers the path first (inside it, its routes keep their order)
    scope = {"type": "http", "method": method, "path": path, "root_path": ""}
    route = next(route for route in app.routes if route.matches(dict(scope))[0] is Match.FULL)
    return route.original_router


@pytest.fixture(scope="module")
def apps(tmp_path_factory):
    settings = Settings(workspace=tmp_path_factory.mktemp("home"))
    return create_app(settings, routers=COMMAND_ROUTERS), create_app(settings)


@pytest.mark.parametrize(("method", "path"), COMMAND_CALLS)
def test_the_app_of_a_command_matches_each_call_to_the_route_of_the_whole_app(apps, method, path):
    command, whole = apps
    assert router_of(command, method, path) is router_of(whole, method, path)


def test_the_app_of_a_command_reads_only_routes_of_the_whole_app():
    assert set(COMMAND_ROUTERS) < set(API_ROUTERS)
