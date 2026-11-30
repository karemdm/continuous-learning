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
