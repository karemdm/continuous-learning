import json
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from continuous_learning.core.config import Settings
from continuous_learning.web.app import create_app

PORT = 8096  # the port of the tests; no real server is ever started
BASE_URL = f"http://127.0.0.1:{PORT}"


@pytest.fixture
def settings(tmp_path):
    return Settings(workspace=tmp_path / "ws", port=PORT, language="en")


@pytest.fixture
def app(settings):
    return create_app(settings)


@pytest.fixture
def client(app):
    with TestClient(app, base_url=BASE_URL) as opened:
        yield opened


def wait_for_job(client, job_id, timeout=60):
    """Wait for a job through the scheduler (no polling) and read it through the API.

    Args:
        client: the test client of the app.
        job_id: the job.
        timeout: seconds to wait at most.

    Returns:
        The job as the API shows it, finished unless the timeout passed first.
    """
    client.app.state.scheduler.wait(job_id, timeout)
    return client.get(f"/api/jobs/{job_id}").json()


class SeededWorkspaces:
    """Workspaces a builder made once per process (versions learned by real jobs), copied for each test.

    The only absolute path a workspace keeps is the folder of the source images in ``images.json``; a copy
    gets the images copied next to it and that path rewritten.
    """

    def __init__(self, root: Path) -> None:
        self.root = root
        self.built: dict[str, tuple[Path, object]] = {}

    def open(self, key: str, build, target: Path):
        """Open an app on a copy of the workspace ``build`` made for ``key``.

        Args:
            key: the name of the scenario; one workspace is built for each.
            build: ``build(client, folder)`` makes the scenario in a fresh app and gives what the tests need.
            target: the folder of the test; ``ws`` and ``src`` of the template are copied into it.

        Returns:
            ``(client, built)``, the client of the copy (entered) and what ``build`` gave.
        """
        if key not in self.built:
            folder = self.root / key
            with TestClient(create_app(self._settings(folder)), base_url=BASE_URL) as client:
                self.built[key] = (folder, build(client, folder))
        folder, built = self.built[key]
        for name in ("ws", "src"):
            shutil.copytree(folder / name, target / name)
        old, new = (json.dumps(str(base / "src"))[1:-1] for base in (folder, target))
        for path in (target / "ws").rglob("images.json"):
            path.write_text(path.read_text(encoding="utf-8").replace(old, new), encoding="utf-8")
        client = TestClient(create_app(self._settings(target)), base_url=BASE_URL)
        client.__enter__()
        return client, built

    @staticmethod
    def _settings(folder: Path) -> Settings:
        return Settings(workspace=folder / "ws", port=PORT, language="en")


@pytest.fixture(scope="session")
def seeded_workspaces(tmp_path_factory):
    """The seeded workspaces of this process."""
    return SeededWorkspaces(tmp_path_factory.mktemp("seeded"))


class SeededCopies:
    """The copies of seeded workspaces one test opened, closed when the test ends."""

    def __init__(self, workspaces: SeededWorkspaces, target: Path) -> None:
        self.workspaces = workspaces
        self.target = target
        self.clients: list[TestClient] = []

    def __call__(self, key: str, build):
        client, built = self.workspaces.open(key, build, self.target)
        self.clients.append(client)
        return client, built

    def close(self) -> None:
        """Close the apps of the copies."""
        for client in self.clients:
            client.__exit__(None, None, None)


@pytest.fixture
def seeded(seeded_workspaces, tmp_path):
    """Open a copy of a workspace built once per process: ``seeded(key, build)`` gives ``(client, built)``."""
    copies = SeededCopies(seeded_workspaces, tmp_path)
    yield copies
    copies.close()
