"""Fixtures of the browser tests: a real server on a free port, a headless Chromium and a page per test.

The tests skip when Playwright or its browser is not installed (``pip install -e ".[e2e]"`` and
``playwright install chromium``); with ``CL_REQUIRE_E2E=1``, as in CI, a missing browser fails the run
instead.
"""

import os
import socket
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest
from tests.e2e.helpers import ServerInfo
from tests.e2e.seed import seed_projects

HEALTH_SECONDS = 120
VIEWPORT = {"width": 1280, "height": 800}
ARTIFACTS = Path(os.environ.get("CL_E2E_ARTIFACTS", "e2e-artifacts"))


def free_port() -> int:
    """Ask the system for a port nobody listens on.

    Returns:
        A free TCP port of the loopback address.
    """
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_health(base: str, process: subprocess.Popen[bytes]) -> None:
    """Wait until the server answers its health route.

    Args:
        base: the address of the server.
        process: the server process; one that exits stops the wait.
    """
    deadline = time.monotonic() + HEALTH_SECONDS
    while time.monotonic() < deadline and process.poll() is None:
        try:
            with urllib.request.urlopen(f"{base}/api/health", timeout=2):
                return
        except OSError:
            time.sleep(0.5)
    pytest.fail("the server did not answer in time")


@contextmanager
def running_server(home: Path) -> Iterator[ServerInfo]:
    """Run the application on a free port over a data folder, and stop it afterwards.

    Args:
        home: the data folder of the server.

    Yields:
        Where the server listens.
    """
    port = free_port()
    env = {key: value for key, value in os.environ.items() if not key.startswith("CONTINUOUS_LEARNING_")}
    log = (home / "server.log").open("wb")
    command = [sys.executable, "-m", "continuous_learning", "serve", "--port", str(port), "--home", str(home)]
    process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        wait_for_health(base, process)
        yield ServerInfo(base=base, home=home)
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
        log.close()


@pytest.fixture(scope="session")
def server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[ServerInfo]:
    """Run the application on a free port with an empty temporary data folder.

    Args:
        tmp_path_factory: the pytest factory of temporary folders.

    Yields:
        Where the server listens (the one of ``CL_E2E_BASE`` when that variable names a running server).
    """
    running = os.environ.get("CL_E2E_BASE")  # a server the developer started: skips the slow start
    home = tmp_path_factory.mktemp("e2e-home")
    if running:
        yield ServerInfo(base=running.rstrip("/"), home=home)
        return
    with running_server(home) as info:
        yield info


@pytest.fixture(scope="module")
def review_server(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[ServerInfo, dict[str, str]]]:
    """Run the application over a data folder whose projects already hold suggestions to review.

    The suggestions are written before the server starts (a model would need downloads); they are the
    stored form a learned version leaves.

    Args:
        tmp_path_factory: the pytest factory of temporary folders.

    Yields:
        Where the server listens and the project ids by name (see ``tests.e2e.seed.seed_projects``).
    """
    home = tmp_path_factory.mktemp("e2e-review-home")
    projects = seed_projects(home, tmp_path_factory.mktemp("e2e-review-images"))
    with running_server(home) as info:
        yield info, projects


@pytest.fixture(scope="session")
def browser() -> Iterator[object]:
    """Start a headless Chromium for the whole run.

    Yields:
        The Playwright browser; the tests skip (or fail with ``CL_REQUIRE_E2E=1``) when it cannot start.
    """
    sync_api = pytest.importorskip("playwright.sync_api")
    with sync_api.sync_playwright() as playwright:
        try:
            chromium = playwright.chromium.launch()
        except sync_api.Error as error:
            if os.environ.get("CL_REQUIRE_E2E") == "1":
                raise
            pytest.skip(f"Chromium is not installed (playwright install chromium): {error}")
        yield chromium
        chromium.close()


@pytest.fixture
def page(browser: object, server: ServerInfo, request: pytest.FixtureRequest) -> Iterator[object]:
    """Open a page in a fresh browser context (empty storage, English), and check it ended without errors.

    A failed test leaves a screenshot in the artifacts folder (``CL_E2E_ARTIFACTS``, default
    ``e2e-artifacts``).

    Args:
        browser: the running browser.
        server: where the application listens.
        request: the pytest request of the test.

    Yields:
        The page; it carries ``errors``, the console errors and uncaught exceptions it saw.
    """
    context = browser.new_context(viewport=VIEWPORT, locale="en-US")
    context.set_default_timeout(15000)
    tab = context.new_page()
    tab.errors = []
    tab.on("pageerror", lambda error: tab.errors.append(str(error)))
    tab.on("console", lambda message: tab.errors.append(message.text) if message.type == "error" else None)
    yield tab
    failed = getattr(request.node, "rep_call", None) is not None and request.node.rep_call.failed
    if failed:
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        tab.screenshot(path=str(ARTIFACTS / f"{request.node.name}.png"), timeout=10000)
    context.close()
    assert failed or not tab.errors, f"the page logged errors: {tab.errors}"


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo[None]) -> Iterator[None]:
    """Keep the report of each phase on the test, so the ``page`` fixture knows whether it failed.

    Args:
        item: the test.
        call: the phase being reported.

    Yields:
        Nothing; the report is passed through.
    """
    report = yield
    setattr(item, f"rep_{report.when}", report)
    return report
