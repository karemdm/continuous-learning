import argparse
import subprocess
import sys

import psutil
import pytest

from continuous_learning.cli_api import stop_cmd
from continuous_learning.cli_api.transport import ApiError
from continuous_learning.core.config import ENV_HOME, ENV_LANGUAGE, ENV_PORT, load_settings
from continuous_learning.core.workspace import Workspace, workspace_key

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


def test_the_port_of_the_server_of_the_data_folder_is_named(home, capsys):
    HEALTH[:] = [None]
    with Workspace.open(home, port=18405):
        assert stop(18406) == 1
        assert stop(18405) == 1  # its own port, not answering yet: nothing to stop there
    err = capsys.readouterr().err
    assert "on port 18405, not on 18406" in err and "--port 18405" in err
    assert "Nothing answers on port 18405" in err and STOPS == []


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


def test_the_process_of_the_server_is_awaited(home, monkeypatch, capsys):
    ANSWER[:] = [{"stopping": True, "pid": 4242}]
    waited: list[object] = []
    monkeypatch.setattr(stop_cmd, "family_of", lambda pid: [pid])
    monkeypatch.setattr(stop_cmd, "wait_until_gone", lambda family: waited.append(family) or True)
    assert stop() == 0 and waited == [[4242]]
    monkeypatch.setattr(stop_cmd, "wait_until_gone", lambda family: False)
    monkeypatch.setattr(stop_cmd, "end_family", lambda family: False)
    HEALTH[:] = [{"status": "ok"}]
    assert stop() == 1
    assert "process 4242 still runs and could not be ended" in capsys.readouterr().err


def test_a_server_that_does_not_stop_in_time_is_ended_with_its_workers(home, monkeypatch, capsys):
    ANSWER[:] = [{"stopping": True, "pid": 4242}]
    ended: list[object] = []
    monkeypatch.setattr(stop_cmd, "family_of", lambda pid: [pid])
    monkeypatch.setattr(stop_cmd, "wait_until_gone", lambda family: False)
    monkeypatch.setattr(stop_cmd, "end_family", lambda family: ended.append(family) or True)
    assert stop() == 0 and ended == [[4242]]
    assert "process 4242 and the processes it started were ended" in capsys.readouterr().out


def test_end_family_ends_the_server_and_its_workers():
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    server = subprocess.Popen(sleeper)
    worker = subprocess.Popen(sleeper)
    family = [psutil.Process(server.pid), psutil.Process(worker.pid)]
    assert stop_cmd.end_family(family, seconds=10) is True
    assert server.wait(timeout=30) is not None and worker.wait(timeout=30) is not None
    assert stop_cmd.end_family(family, seconds=0) is True  # already gone


def test_a_gone_or_unknown_process_has_no_family():
    assert stop_cmd.family_of(2**31 - 1) == []
    assert stop_cmd.wait_until_gone([]) is True


def test_the_workers_left_by_a_gone_server_are_ended():
    sleeper = [sys.executable, "-c", "import time; time.sleep(60)"]
    server = subprocess.Popen(sleeper)
    worker = subprocess.Popen(sleeper)
    family = [psutil.Process(server.pid), psutil.Process(worker.pid)]
    assert stop_cmd.wait_until_gone(family, seconds=0) is False  # the server still runs: nothing is ended
    assert worker.poll() is None
    server.kill()
    server.wait()
    assert stop_cmd.wait_until_gone(family, seconds=5) is True
    assert worker.wait(timeout=30) is not None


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
