import subprocess
import threading
from pathlib import Path

import pytest

from continuous_learning.core.errors import message
from continuous_learning.core.errors_install import (
    ExtraInUse,
    ExtraUninstallFailed,
    MlEnvBusy,
    MlEnvExternal,
    UninstallConsentRequired,
)
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog import install, uninstall
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.install import PipRun, run_install
from continuous_learning.ml.catalog.uninstall import (
    UNINSTALL,
    ExtraImpact,
    check_uninstall,
    extra_impact,
    run_uninstall,
    submit_uninstall,
)
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.ml.envs.envs import EnvState, env_dir, read_state, venv_python, write_state

WAIT = 30
CPU = Device("cpu", "cpu", "x86", None, 8)
NONE = ExtraImpact()


class Devices:
    """A device probe of the managed environment that counts how often it is asked again."""

    def __init__(self, python):
        self.python = python
        self.refreshed = 0

    def get(self, refresh=False):
        self.refreshed += int(refresh)
        return Probe(
            python=str(self.python),
            ok=True,
            devices=(CPU,),
            modules={"torch": "2.5", "timm": "1", "sam2": "1"},
        )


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
    """A stand-in for ``follow_pip`` that answers the given runs in turn and records the commands."""

    def __init__(self, *runs):
        self.runs = list(runs)
        self.commands = []

    def __call__(self, command, context, steps, timeout=0, phase="pip_download", marker=None):
        self.commands.append(list(command))
        found = self.runs.pop(0)
        if isinstance(found, Exception):
            raise found
        return found


class Project:
    """A project of the fake catalogue: its name and annotation types."""

    def __init__(self, project_id, name, types):
        self.id = project_id
        self.name = name
        self.types = types


class FakeProjects:
    """The projects ``extra_impact`` reads: their list and their folders."""

    def __init__(self, items):
        self.items = items

    def list_projects(self):
        return self.items

    def path_of(self, project_id):
        return Path(project_id)


def ok(code=0):
    return PipRun(code, False, False, "C:/secret/path line", 1)


def fake_venv(folder):
    python = venv_python(folder)
    python.parent.mkdir(parents=True, exist_ok=True)
    python.write_bytes(b"")
    (folder / "pyvenv.cfg").write_text("home = x\n", encoding="utf-8")
    return python


@pytest.fixture
def managed(tmp_path, monkeypatch):
    monkeypatch.setattr(uninstall, "stop_env_processes", lambda folder: 0)
    monkeypatch.setattr(uninstall, "RETRY_WAIT", 0)
    python = fake_venv(env_dir(tmp_path))
    write_state(env_dir(tmp_path), EnvState(("ml", "sam"), "cu126"))
    return python


@pytest.fixture
def queue(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield scheduler
        scheduler.shutdown()


def cards_of(folder, annotation_type):
    found = {
        ("p1", "classification"): [
            {"number": 1, "family": "cls-finetune-timm"},
            {"number": 2, "family": "x"},
        ],
        ("p1", "detection"): [{"number": 3, "family": "det-matching-ntt"}],
        ("p2", "classification"): [{"number": 4, "family": "cls-memory-timm"}],
    }
    return found.get((str(folder), annotation_type), [])


def current_of(folder, annotation_type):
    if str(folder) == "p2":
        raise DamagedFile(Path("current.json"))
    return 1 if annotation_type == "classification" else None


def test_the_impact_counts_the_versions_and_the_current_ones(monkeypatch):
    monkeypatch.setattr(uninstall, "list_cards", cards_of)
    monkeypatch.setattr(uninstall, "read_current", current_of)
    projects = FakeProjects(
        [
            Project("p1", "Bolts", ("classification", "detection")),
            Project("p2", "apples", ("classification",)),
        ]
    )
    assert extra_impact(projects, Families(), "ml") == ExtraImpact(2, 1, ("apples", "Bolts"))
    assert extra_impact(projects, Families(), "sam") == ExtraImpact(1, 0, ("Bolts",))
    assert extra_impact(projects, Families(), "onnx") == ExtraImpact()


def test_removing_ml_with_sam_installed_keeps_torch(tmp_path, managed, monkeypatch):
    monkeypatch.setattr(uninstall, "follow_pip", FollowPip())
    devices = Devices(managed)
    result = run_uninstall(tmp_path, devices, "ml", Context())
    assert result == {"extra": "ml", "cancelled": False, "removed": 0}
    assert read_state(env_dir(tmp_path)) == EnvState(("sam",), "cu126") and devices.refreshed == 1


def test_removing_sam_removes_only_its_own_packages(tmp_path, managed, monkeypatch):
    follow = FollowPip(ok())
    monkeypatch.setattr(uninstall, "follow_pip", follow)
    devices = Devices(managed)
    context = Context()
    result = run_uninstall(tmp_path, devices, "sam", context)
    assert result == {"extra": "sam", "cancelled": False, "removed": 3}
    command = follow.commands[0]
    assert command[:4] == [str(managed), "-m", "pip", "uninstall"] and "--yes" in command
    assert command[-3:] == ["hydra-core", "iopath", "sam-2"]
    assert read_state(env_dir(tmp_path)) == EnvState(("ml",), "cu126")
    assert devices.refreshed == 1 and context.steps[-1] == (1, 1, "steps")


def test_a_pip_that_fails_once_runs_again_after_the_processes_are_stopped(tmp_path, managed, monkeypatch):
    stops = []
    monkeypatch.setattr(uninstall, "stop_env_processes", stops.append)
    follow = FollowPip(ok(1), ok())
    monkeypatch.setattr(uninstall, "follow_pip", follow)
    run_uninstall(tmp_path, Devices(managed), "sam", Context())
    assert len(follow.commands) == 2 and len(stops) == 2
    assert read_state(env_dir(tmp_path)).extras == ("ml",)


def test_a_pip_that_keeps_failing_is_an_error_without_its_text(tmp_path, managed, monkeypatch):
    monkeypatch.setattr(uninstall, "follow_pip", FollowPip(ok(1), PipRun(None, False, True, "x", 1)))
    devices = Devices(managed)
    with pytest.raises(ExtraUninstallFailed) as caught:
        run_uninstall(tmp_path, devices, "sam", Context())
    assert caught.value.params["extra"] == "sam" and "secret" not in str(caught.value.params)
    assert read_state(env_dir(tmp_path)).extras == ("ml", "sam") and devices.refreshed == 1


def test_a_pip_that_does_not_start_is_an_error(tmp_path, managed, monkeypatch):
    monkeypatch.setattr(uninstall, "follow_pip", FollowPip(OSError("C:/secret")))
    with pytest.raises(ExtraUninstallFailed) as caught:
        run_uninstall(tmp_path, Devices(managed), "sam", Context())
    assert "secret" not in message(caught.value.code, caught.value.params, "en")


def test_a_cancel_keeps_the_extra_recorded_and_asks_the_probe_again(tmp_path, managed, monkeypatch):
    monkeypatch.setattr(uninstall, "follow_pip", FollowPip(PipRun(-9, True, False, "", 1)))
    devices = Devices(managed)
    result = run_uninstall(tmp_path, devices, "sam", Context())
    assert result["cancelled"] is True and devices.refreshed == 1
    assert read_state(env_dir(tmp_path)).extras == ("ml", "sam")


def test_the_job_refuses_an_environment_that_disappeared(tmp_path):
    with pytest.raises(MlEnvExternal):
        run_uninstall(tmp_path, Devices(Path("p")), "ml", Context())


def test_reinstalling_after_a_removal_works(tmp_path, managed, monkeypatch):
    monkeypatch.setattr(uninstall, "follow_pip", FollowPip(ok()))
    devices = Devices(managed)
    run_uninstall(tmp_path, devices, "sam", Context())
    assert read_state(env_dir(tmp_path)).extras == ("ml",)
    follow = FollowPip(ok())
    monkeypatch.setattr(install, "follow_pip", follow)
    family = Families().get("det-matching-ntt")
    result = run_install(
        managed, devices, family, ["hydra-core>=1.3.2"], Context(), state_dir=env_dir(tmp_path)
    )
    assert result["installed"] is True and follow.commands[0][-1] == "hydra-core>=1.3.2"
    assert read_state(env_dir(tmp_path)).extras == ("ml", "sam")


@pytest.mark.parametrize("extra", ["nope", "..", "/abs", "dev"])
def test_an_unknown_extra_is_refused(tmp_path, managed, extra):
    with pytest.raises(InvalidRequest):
        check_uninstall(tmp_path, None, managed, extra)


def test_an_extra_the_environment_did_not_record_is_refused(tmp_path, managed):
    write_state(env_dir(tmp_path), EnvState(("sam",), "cpu"))
    with pytest.raises(InvalidRequest):
        check_uninstall(tmp_path, None, managed, "ml")


def test_an_extra_whose_packages_all_serve_another_recorded_extra_is_refused(tmp_path, managed):
    with pytest.raises(InvalidRequest):
        check_uninstall(tmp_path, None, managed, "ml")
    check_uninstall(tmp_path, None, managed, "sam")


def test_an_external_or_server_python_never_loses_packages(tmp_path, managed):
    with pytest.raises(MlEnvExternal):
        check_uninstall(tmp_path, Path("elsewhere"), managed, "ml")
    with pytest.raises(MlEnvExternal):
        check_uninstall(tmp_path, None, Path("server") / "python", "ml")


def queue_env(queue):
    root = queue.workspace.root
    python = fake_venv(env_dir(root))
    write_state(env_dir(root), EnvState(("ml", "onnx"), "cpu"))
    return Devices(python)


def test_the_removal_needs_consent_and_says_what_stops_working(queue):
    devices = queue_env(queue)
    with pytest.raises(UninstallConsentRequired) as caught:
        submit_uninstall(queue, devices, ExtraImpact(3, 1, ("Bolts",)), None, "ml", False, False)
    assert caught.value.params == {"extra": "ml", "versions": 3, "current": 1, "projects": ["Bolts"]}
    assert queue.list() == []


def test_a_current_version_needs_the_reinforced_consent(queue):
    devices = queue_env(queue)
    with pytest.raises(ExtraInUse) as caught:
        submit_uninstall(queue, devices, ExtraImpact(3, 1, ("Bolts",)), None, "ml", True, False)
    assert caught.value.code == "extra_in_use" and caught.value.params["current"] == 1
    assert queue.list() == []


def test_the_job_runs_on_the_cpu_lane_with_the_extra_only(queue, monkeypatch):
    monkeypatch.setattr(uninstall, "stop_env_processes", lambda folder: 0)
    monkeypatch.setattr(uninstall, "follow_pip", FollowPip(ok()))
    devices = queue_env(queue)
    job = submit_uninstall(queue, devices, ExtraImpact(3, 1, ("Bolts",)), None, "ml", True, True)
    done = queue.wait(job.id, WAIT)
    assert (done.kind, done.state, done.lane, done.params) == (UNINSTALL, "done", "cpu", {"extra": "ml"})
    assert read_state(env_dir(queue.workspace.root)).extras == ("onnx",)


def test_the_removal_is_refused_while_an_ml_job_runs(queue):
    devices = queue_env(queue)
    release = threading.Event()
    busy = queue.submit("ml_train", lambda context: release.wait(WAIT) and {}, None, {}, lane="cuda:0")
    try:
        with pytest.raises(MlEnvBusy):
            submit_uninstall(queue, devices, NONE, None, "ml", True, False)
    finally:
        release.set()
    queue.wait(busy.id, WAIT)


def answer(stdout, code=0):
    def run(command, **options):
        run.command = command
        return subprocess.CompletedProcess(command, code, stdout.encode(), b"")

    return run


def test_the_dependencies_only_the_extra_needed_go_with_it(tmp_path, managed, monkeypatch):
    follow = FollowPip(ok())
    monkeypatch.setattr(uninstall, "follow_pip", follow)
    search = answer('["hydra-core", "iopath", "omegaconf", "sam-2"]')
    monkeypatch.setattr(uninstall.subprocess, "run", search)
    result = run_uninstall(tmp_path, Devices(managed), "sam", Context())
    assert result["removed"] == 4 and follow.commands[0][-4:] == [
        "hydra-core",
        "iopath",
        "omegaconf",
        "sam-2",
    ]
    assert search.command[1] == "-I" and "torch" in search.command[3].split(",")


@pytest.mark.parametrize("run", [answer("[]", 1), answer("not json"), answer('{"a": 1}'), answer("[1, 2]")])
def test_a_search_that_does_not_answer_removes_just_the_packages_of_the_extra(managed, monkeypatch, run):
    monkeypatch.setattr(uninstall.subprocess, "run", run)
    assert uninstall.with_dependencies(managed, ["sam-2", "iopath"], {"torch"}) == ["sam-2", "iopath"]


def test_a_search_that_cannot_run_removes_just_the_packages_of_the_extra(managed, monkeypatch):
    def refuse(command, **options):
        raise subprocess.TimeoutExpired(command, 1)

    monkeypatch.setattr(uninstall.subprocess, "run", refuse)
    assert uninstall.with_dependencies(managed, ["sam-2"], set()) == ["sam-2"]
