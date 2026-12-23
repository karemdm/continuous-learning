import subprocess
import sys
import threading
from pathlib import Path

import pytest

from continuous_learning.core.errors_install import (
    ExtraInstallFailed,
    MlEnvBusy,
    MlEnvConsentRequired,
    MlEnvCreateFailed,
    MlEnvExternal,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog.install import PipRun
from continuous_learning.ml.envs import envs, files
from continuous_learning.ml.envs import rebuild as env_rebuild
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.ml.envs.envs import EnvState, env_dir, read_state, venv_python, write_state
from continuous_learning.ml.envs.rebuild import (
    DELETE,
    REBUILD,
    reinstall,
    run_delete,
    run_rebuild,
    submit_change,
)

WAIT = 30
SERVER = Path("server") / "python"
CPU = Device("cpu", "cpu", "x86", None, 8)
GPU = Device("cuda:0", "cuda", "gpu", 8000, None)


class Devices:
    """A device probe that records the Python it is told to use."""

    def __init__(self, python=SERVER, found=(CPU,)):
        self.python = python
        self.found = found
        self.used = []
        self.refreshed = 0

    def get(self, refresh=False):
        self.refreshed += int(refresh)
        return Probe(python=str(self.python), ok=True, torch="2.5", devices=self.found)

    def use(self, python):
        self.used.append(python)
        self.python = python


class Context:
    """A job context that records the progress."""

    job_id = "j0001"

    def __init__(self):
        self.steps = []

    def progress(self, done, total, unit="items", phase=None):
        self.steps.append((done, total, unit))

    def cancelled(self):
        return False


class FollowPip:
    """A stand-in for ``follow_pip`` that answers ``run`` and records the commands."""

    def __init__(self, run):
        self.run = run
        self.commands = []

    def __call__(self, command, context, steps, timeout=0, marker=None):
        self.commands.append(list(command))
        if isinstance(self.run, Exception):
            raise self.run
        return self.run


class MakeVenv:
    """A stand-in for ``make_venv`` that lays out a venv with (or without) pip."""

    def __init__(self, with_pip=True, error=None):
        self.with_pip = with_pip
        self.error = error
        self.calls = 0

    def __call__(self, server, folder):
        self.calls += 1
        if self.error is not None:
            raise self.error
        fake_venv(folder, self.with_pip)


def fake_venv(folder, with_pip=True):
    python = venv_python(folder)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (folder / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    if with_pip:
        posix = folder / "lib" / "python3.12" / "site-packages"
        site = folder / "Lib" / "site-packages" if sys.platform == "win32" else posix
        (site / "pip").mkdir(parents=True)
        (site / "pip" / "__init__.py").write_text("", encoding="utf-8")
    return python


def held(folder):
    raise PermissionError("held")


def ok(code=0, cancelled=False):
    return PipRun(code, cancelled, False, "", 1)


@pytest.fixture
def old_env(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "stop_env_processes", lambda folder: 0)
    monkeypatch.setattr(envs, "nvidia_gpu", lambda: False)
    monkeypatch.setattr(env_rebuild.platform, "system", lambda: "Linux")
    folder = env_dir(tmp_path)
    python = fake_venv(folder)
    (folder / "old-package.txt").write_text("x", encoding="utf-8")
    write_state(folder, EnvState(("ml", "sam"), "cpu"))
    return python


@pytest.fixture
def queue(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield scheduler
        scheduler.shutdown()


def test_the_rebuild_makes_the_venv_again_and_installs_the_recorded_extras(tmp_path, old_env, monkeypatch):
    monkeypatch.setattr(env_rebuild, "make_venv", MakeVenv())
    follow = FollowPip(ok())
    monkeypatch.setattr(env_rebuild, "follow_pip", follow)
    devices = Devices(old_env, found=(GPU, CPU))
    result = run_rebuild(tmp_path, SERVER, devices, Context())
    assert result == {"cancelled": False, "extras": ["ml", "sam"], "torch_index": "cu126"}
    folder = env_dir(tmp_path)
    assert not (folder / "old-package.txt").exists()
    assert read_state(folder) == EnvState(("ml", "sam"), "cu126")
    torch, rest = follow.commands
    assert torch[torch.index("--index-url") + 1].endswith("/cu126")
    assert "--extra-index-url" not in torch and "torch>=2.8,<2.16" in torch and "timm>=1.0.20" not in torch
    assert "--index-url" not in rest and "--extra-index-url" not in rest
    assert "timm>=1.0.20" in rest and "hydra-core>=1.3.2" in rest and "torch>=2.8,<2.16" not in rest
    command = rest
    assert command[command.index("--cache-dir") + 1] == str(tmp_path / "cache" / "pip")
    assert devices.used == [venv_python(folder)] and devices.refreshed == 1


def test_a_cancelled_rebuild_keeps_the_extras_to_install_again(tmp_path, old_env, monkeypatch):
    monkeypatch.setattr(env_rebuild, "make_venv", MakeVenv())
    monkeypatch.setattr(env_rebuild, "follow_pip", FollowPip(ok(-9, cancelled=True)))
    result = run_rebuild(tmp_path, SERVER, Devices(old_env), Context())
    assert result["cancelled"] is True and result["extras"] == []
    state = read_state(env_dir(tmp_path))
    assert state.extras == () and state.pending == ("ml", "sam")


@pytest.mark.parametrize(
    ("run", "code"),
    [
        (ok(1), "extra_install_failed"),
        (PipRun(1, False, False, "OSError: [Errno 28] No space left", 1), "extra_install_disk_full"),
        (PipRun(None, False, True, "", 1), "extra_install_timeout"),
        (OSError("C:/secret"), "extra_install_failed"),
    ],
)
def test_a_failed_reinstall_is_an_error_and_asks_the_probe_again(tmp_path, old_env, monkeypatch, run, code):
    monkeypatch.setattr(env_rebuild, "make_venv", MakeVenv())
    monkeypatch.setattr(env_rebuild, "follow_pip", FollowPip(run))
    devices = Devices(old_env)
    with pytest.raises(ExtraInstallFailed) as caught:
        run_rebuild(tmp_path, SERVER, devices, Context())
    assert caught.value.code == code
    assert "secret" not in str(caught.value.public_params) and devices.refreshed == 1
    state = read_state(env_dir(tmp_path))
    assert state.extras == () and state.pending == ("ml", "sam")


def test_a_rebuild_after_a_failed_one_installs_the_extras_it_kept(tmp_path, old_env, monkeypatch):
    monkeypatch.setattr(env_rebuild, "make_venv", MakeVenv())
    monkeypatch.setattr(env_rebuild, "follow_pip", FollowPip(ok(1)))
    with pytest.raises(ExtraInstallFailed):
        run_rebuild(tmp_path, SERVER, Devices(old_env), Context())
    monkeypatch.setattr(env_rebuild, "follow_pip", FollowPip(ok()))
    result = run_rebuild(tmp_path, SERVER, Devices(old_env), Context())
    assert result["extras"] == ["ml", "sam"]
    assert read_state(env_dir(tmp_path)) == EnvState(("ml", "sam"), "cpu")


def test_an_environment_without_extras_needs_no_pip(tmp_path, monkeypatch):
    monkeypatch.setattr(env_rebuild, "follow_pip", FollowPip(AssertionError("pip ran")))
    assert reinstall(SERVER, tmp_path, EnvState((), "cpu"), Context()) is False


@pytest.mark.parametrize("make", [MakeVenv(error=MlEnvCreateFailed()), MakeVenv(with_pip=False)])
def test_a_venv_that_cannot_be_made_again_falls_back_to_the_server(tmp_path, old_env, monkeypatch, make):
    monkeypatch.setattr(env_rebuild, "make_venv", make)
    devices = Devices(old_env)
    with pytest.raises(MlEnvCreateFailed):
        run_rebuild(tmp_path, SERVER, devices, Context())
    assert devices.used == [SERVER] and devices.refreshed == 1


def test_a_folder_that_stays_held_fails_the_rebuild(tmp_path, old_env, monkeypatch):
    monkeypatch.setattr(env_rebuild, "remove_env_dir", held)
    devices = Devices(old_env)
    with pytest.raises(MlEnvCreateFailed):
        run_rebuild(tmp_path, SERVER, devices, Context())
    assert devices.refreshed == 1


def test_the_delete_removes_the_folder_and_uses_the_server_python(tmp_path, old_env):
    devices = Devices(old_env)
    context = Context()
    assert run_delete(tmp_path, SERVER, devices, context) == {"deleted": True}
    assert not env_dir(tmp_path).exists() and (tmp_path / "envs").is_dir()
    assert devices.used == [SERVER] and devices.refreshed == 1 and context.steps[-1] == (1, 1, "steps")


def test_deleting_a_missing_environment_does_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(files, "stop_env_processes", lambda folder: 0)
    assert run_delete(tmp_path, SERVER, Devices(), Context()) == {"deleted": False}


def test_a_held_folder_fails_the_delete(tmp_path, old_env, monkeypatch):
    monkeypatch.setattr(env_rebuild, "remove_env_dir", held)
    devices = Devices(old_env)
    with pytest.raises(MlEnvCreateFailed):
        run_delete(tmp_path, SERVER, devices, Context())
    assert devices.refreshed == 1


def test_a_linked_environment_is_never_deleted(tmp_path, monkeypatch):
    if sys.platform != "win32":
        pytest.skip("junctions exist only on Windows")
    sentinel = tmp_path / "sentinel"
    sentinel.mkdir()
    (sentinel / "keep.txt").write_text("keep", encoding="utf-8")
    home = tmp_path / "home"
    env_dir(home).parent.mkdir(parents=True)
    subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(env_dir(home)), str(sentinel)], check=True, capture_output=True
    )
    with pytest.raises(MlEnvExternal):
        run_delete(home, SERVER, Devices(), Context())
    assert (sentinel / "keep.txt").is_file()


@pytest.mark.parametrize("kind", [REBUILD, DELETE])
def test_a_change_needs_consent_and_no_external_setting(queue, kind):
    with pytest.raises(MlEnvConsentRequired) as refused:
        submit_change(queue, Devices(), None, False, kind)
    assert refused.value.code == f"ml_env_{kind.removeprefix('ml_env_')}_consent_required"
    with pytest.raises(MlEnvExternal):
        submit_change(queue, Devices(), Path("elsewhere"), True, kind)
    assert queue.list() == []


def test_the_delete_job_runs_on_the_cpu_lane_without_params(queue, monkeypatch):
    monkeypatch.setattr(files, "stop_env_processes", lambda folder: 0)
    fake_venv(env_dir(queue.workspace.root))
    job = submit_change(queue, Devices(), None, True, DELETE)
    done = queue.wait(job.id, WAIT)
    assert (done.kind, done.state, done.lane, done.params) == (DELETE, "done", "cpu", {})
    assert not env_dir(queue.workspace.root).exists()


def test_a_change_is_refused_while_an_ml_job_runs(queue):
    release = threading.Event()
    busy = queue.submit("ml_predict", lambda context: release.wait(WAIT) and {}, None, {}, lane="cpu")
    try:
        with pytest.raises(MlEnvBusy):
            submit_change(queue, Devices(), None, True, REBUILD)
    finally:
        release.set()
    queue.wait(busy.id, WAIT)
