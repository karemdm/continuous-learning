import argparse

import pytest

from continuous_learning.cli_api import stop_cmd
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.core.config import ENV_HOME, ENV_LANGUAGE, ENV_PORT, load_settings
from continuous_learning.core.workspace import workspace_key

STOPS: list[tuple[str, str]] = []
HEALTH: list[dict | None] = []
ANSWER: list[object] = []


class FakeTransport:
    """Stands in for ``HttpTransport``: records the call and answers what ``ANSWER`` holds."""

    def __init__(self, settings):
        self.settings = settings

    def call(self, method, path, body=None):
        STOPS.append((method, path))
        if isinstance(ANSWER[0], ApiError):
            raise ANSWER[0]
        HEALTH[:] = [None]  # the server is gone after the answer
        return ANSWER[0]


def fake_health(settings):
    return HEALTH[0]


@pytest.fixture
def home(tmp_path, monkeypatch):
    folder = tmp_path / "home"
    monkeypatch.setenv(ENV_HOME, str(folder))
    monkeypatch.delenv(ENV_PORT, raising=False)
    monkeypatch.delenv(ENV_LANGUAGE, raising=False)
    monkeypatch.setattr(stop_cmd, "health_of", fake_health)
    monkeypatch.setattr(stop_cmd, "HttpTransport", FakeTransport)
    STOPS.clear()
    HEALTH[:] = [{"status": "ok", "workspace": workspace_key(folder)}]
    ANSWER[:] = [{"stopping": True}]
    return folder


def stop(port=None):
    return stop_cmd.run(argparse.Namespace(port=port, home=None))


def test_stops_the_server_of_the_same_data_folder(home, capsys):
    assert stop(8128) == 0
    assert STOPS == [("POST", "/api/server/stop")]
    assert "port 8128 stopped" in capsys.readouterr().out


def test_nothing_answering_on_the_port_is_said(home, capsys):
    HEALTH[:] = [None]
    assert stop() == 1
    assert STOPS == [] and "8095" in capsys.readouterr().err


def test_a_server_of_another_data_folder_is_left_running(home, capsys):
    HEALTH[:] = [{"status": "ok", "workspace": "another"}]
    assert stop(8128) == 1
    assert STOPS == [] and "another data folder" in capsys.readouterr().err


def test_a_server_that_does_not_tell_its_folder_is_trusted(home):
    HEALTH[:] = [{"status": "ok"}]
    assert stop() == 0 and STOPS


def test_an_app_not_run_by_serve_cannot_be_stopped(home, capsys):
    ANSWER[:] = [{"stopping": False}]
    assert stop() == 1
    assert "not started by serve" in capsys.readouterr().err


def test_a_refusal_of_the_server_is_printed(home, capsys):
    ANSWER[:] = [ApiError(403, "origin_not_allowed", "Refused")]
    assert stop() == 1
    assert "Refused" in capsys.readouterr().err


def test_a_server_that_still_answers_is_said(home, monkeypatch, capsys):
    monkeypatch.setattr(stop_cmd, "wait_until_down", lambda settings: False)
    assert stop() == 1
    assert "still answers" in capsys.readouterr().err


def test_wait_until_down_gives_up_after_the_time(home):
    settings = load_settings()
    assert stop_cmd.wait_until_down(settings, seconds=0) is False
    HEALTH[:] = [None]
    assert stop_cmd.wait_until_down(settings, seconds=0) is True


def test_the_text_follows_the_language(home, monkeypatch, capsys):
    monkeypatch.setenv(ENV_LANGUAGE, "pt")
    assert stop() == 0
    assert "foi encerrado" in capsys.readouterr().out


def test_invalid_settings_are_printed(home, monkeypatch, capsys):
    monkeypatch.setenv(ENV_PORT, "1")
    assert stop() == 1
    assert capsys.readouterr().err
