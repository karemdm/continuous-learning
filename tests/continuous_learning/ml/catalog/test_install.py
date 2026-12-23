import subprocess
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest

from continuous_learning.core.errors import message, private_keys
from continuous_learning.core.errors_install import (
    ExtraInstallFailed,
    ExtraInstallUnavailable,
    InstallConsentRequired,
    MlEnvBusy,
    MlEnvDamaged,
    MlEnvExternal,
    component_names,
)
from continuous_learning.core.errors_ml import MlPythonUnavailable
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.catalog import install
from continuous_learning.ml.catalog.extras import STANDALONE_EXTRAS, extra_requirements
from continuous_learning.ml.catalog.families import Families, availability
from continuous_learning.ml.catalog.install import (
    INSTALL,
    can_install,
    failure_cause,
    pip_environment,
    run_install,
    submit_install,
)
from continuous_learning.ml.envs import envs
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.ml.envs.envs import EnvState, env_dir, read_state, venv_python, write_state

WAIT = 30
FAILURE_CODES = (
    "extra_install_failed",
    "extra_install_offline",
    "extra_install_git_missing",
    "extra_install_disk_full",
    "extra_install_timeout",
)
CPU = Device("cpu", "cpu", "x86", None, 8)
BASE = {"torch": "2.5", "timm": "1.0", "sam2": None}
DONE = {"torch": "2.5", "timm": "1.0", "sam2": "1.0"}


class Probes:
    """A device probe that answers ``before`` until it is asked again, then ``after``."""

    def __init__(self, before=None, after=None, ok=True):
        self.python = Path("ml-python")
        self.state = dict(BASE if before is None else before)
        self.after = dict(DONE if after is None else after)
        self.ok = ok
        self.refreshed = 0

    def get(self, refresh=False):
        if refresh:
            self.refreshed += 1
            self.state = self.after
        return Probe(
            python="ml-python", ok=self.ok, devices=(CPU,), modules=self.state, error_params={"reason": "x"}
        )


class Context:
    """A job context that records the progress and says when to cancel."""

    job_id = "j0001"

    def __init__(self, cancel_after=None):
        self.steps = []
        self.phases = []
        self.cancel_after = cancel_after

    def progress(self, done, total, unit="items", phase=None):
        self.steps.append((done, total, unit))
        self.phases.append(phase)

    def cancelled(self):
        return self.cancel_after is not None and len(self.steps) > self.cancel_after


class Pip:
    """A stand-in for ``subprocess.Popen`` that prints the given lines and exits with ``code``.

    With ``hang`` it prints nothing more and never exits until it is killed.
    """

    pid = 4242

    def __init__(self, lines, code=0, hang=False):
        self.lines = lines
        self.code = code
        self.hang = hang
        self.killed = False
        self.returncode = None
        self.commands = []

    def __call__(self, command, **options):
        self.commands.append((command, options))
        self.stdout = iter(self.lines)
        self.killed = False
        self.returncode = None
        return self

    def wait(self, timeout=None):
        if self.hang and not self.killed:
            if timeout is None:
                raise AssertionError("waiting forever for a pip that was never killed")
            time.sleep(0.01)
            raise subprocess.TimeoutExpired("pip", timeout)
        self.returncode = -9 if self.killed else self.code
        return self.returncode


@pytest.fixture
def pip(monkeypatch):
    fake = Pip(["Collecting torch\n", "Collecting hydra-core\n", "Successfully installed torch\n"])
    monkeypatch.setattr(install.subprocess, "Popen", fake)
    monkeypatch.setattr(install, "POLL_SECONDS", 0.01)
    monkeypatch.setattr(envs, "can_receive_packages", lambda python: True)

    def kill(pid, timeout):
        assert pid == fake.pid
        fake.killed = True

    monkeypatch.setattr(install, "kill_tree", kill)
    return fake


@pytest.fixture
def matching():
    return Families().get("det-matching-ntt")


def test_the_requirements_of_an_extra_come_from_the_table():
    assert extra_requirements("onnx") == ["onnx>=1.17", "onnxruntime>=1.17"]
    assert extra_requirements("sam")[0] == "torch>=2.8,<2.16" and len(extra_requirements("sam")) == 5
    assert extra_requirements("none") == []


def test_the_real_family_that_needs_the_sam_extra_is_found_and_installable(matching):
    found = availability(matching, Probes().get())
    assert (found.status, found.missing, matching.extra) == ("needs_extra", ("sam2",), "sam")
    assert can_install(matching) is True


def test_a_family_without_an_extra_is_not_installable(matching):
    assert can_install(replace(matching, extra="")) is False
    assert can_install(replace(matching, extra="unknown")) is False


def test_pip_does_not_inherit_the_pip_variables():
    env = {"PIP_INDEX_URL": "x", "pip_cache_dir": "y", "PATH": "p", "HOME": "h"}
    assert pip_environment(env) == {"PATH": "p", "HOME": "h"}


def test_the_install_runs_pip_with_the_ml_python_and_asks_the_probe_again(pip, matching):
    devices, context = Probes(), Context()
    result = run_install(Path("ml-python"), devices, matching, ["torch>=2.8", "x"], context)
    assert result == {"extra": "sam", "cancelled": False, "installed": True}
    ((command, options),) = pip.commands
    assert command[:4] == ["ml-python", "-m", "pip", "install"] and command[-2:] == ["torch>=2.8", "x"]
    assert options["stderr"] == subprocess.STDOUT and "--no-input" in command
    assert devices.refreshed == 1
    assert context.steps[0] == (0, 0, "steps") and context.phases[0] == "pip_download"
    assert context.steps[-1] == (3, 3, "steps")  # a share only once it is done
    assert all(unit == "steps" for _, _, unit in context.steps)
    assert availability(matching, devices.get()).status == "installed"


def test_a_failed_pip_is_an_error_without_its_text(pip, matching):
    pip.code = 1
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), Probes(), matching, ["x"], Context())
    error = caught.value
    assert error.code == "extra_install_failed" and error.public_params["extra"] == "sam"
    assert private_keys(error.code, error.params) == ["reason"]
    assert "pip exited" not in message(error.code, error.public_params, "en")


def test_an_install_that_leaves_modules_missing_fails(pip, matching):
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), Probes(after=BASE), matching, ["x"], Context())
    assert caught.value.params["reason"] == "still missing sam2"


def test_a_python_that_cannot_start_is_an_error_without_the_path(monkeypatch, matching):
    def refuse(command, **options):
        raise OSError("no such file C:/secret/python.exe")

    monkeypatch.setattr(install.subprocess, "Popen", refuse)
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), Probes(), matching, ["x"], Context())
    assert caught.value.params["reason"] == "pip did not start"
    assert "secret" not in str(caught.value.params)


def test_pip_gets_its_own_cache_and_a_clean_environment(pip, matching, monkeypatch, tmp_path):
    monkeypatch.setenv("PIP_INDEX_URL", "https://example.invalid/simple")
    cache = tmp_path / "pip-cache"
    run_install(Path("ml-python"), Probes(), matching, ["x"], Context(), cache)
    ((command, options),) = pip.commands
    assert command[command.index("--cache-dir") + 1] == str(cache)
    assert "PIP_INDEX_URL" not in options["env"] and options["stdin"] == subprocess.DEVNULL


def test_a_cancel_stops_a_silent_pip_and_asks_the_probe_again(pip, matching):
    pip.hang, pip.lines = True, []
    devices = Probes()
    result = run_install(Path("ml-python"), devices, matching, ["x"], Context(cancel_after=0))
    assert result == {"extra": "sam", "cancelled": True, "installed": False}
    assert pip.killed is True and devices.refreshed == 1


def test_the_progress_names_the_step_and_never_a_share_while_pip_runs(pip, matching):
    pip.hang = True
    pip.lines = ["Collecting torch\n", "Collecting x\n", "Installing collected packages: torch, x\n"]
    context = Context(cancel_after=1)
    run_install(Path("ml-python"), Probes(), matching, ["torch", "x"], context)
    assert context.phases == ["pip_download", "pip_install"]
    assert all(total == 0 for _, total, _ in context.steps)


def test_a_pip_that_runs_too_long_is_stopped_and_fails(pip, matching, monkeypatch):
    pip.hang, pip.lines = True, []
    monkeypatch.setattr(install, "INSTALL_TIMEOUT", 0.05)
    devices = Probes()
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), devices, matching, ["x"], Context())
    assert caught.value.params["reason"] == "pip timed out" and pip.killed and devices.refreshed == 1


def test_a_failed_pip_asks_the_probe_again(pip, matching):
    pip.code = 1
    devices = Probes()
    with pytest.raises(ExtraInstallFailed):
        run_install(Path("ml-python"), devices, matching, ["x"], Context())
    assert devices.refreshed == 1


def test_the_texts_point_to_the_guide_and_never_give_a_command():
    for lang in ("pt", "en"):
        for code, params in (
            ("family_not_installed", {"family": "det", "extra": "sam", "missing": "sam2"}),
            ("component_not_installed", {"component": "sam21", "extra": "sam", "missing": "sam2"}),
            ("extra_install_unavailable", {"extra": "sam"}),
        ):
            text = message(code, params, lang)
            assert "README" in text and "pip" not in text and "python" not in text.lower()
        export = message("export_not_installed", {"extra": "onnx", "missing": "onnx"}, lang)
        assert "onnx" in export and "pip" not in export and "python" not in export.lower()


def test_a_failure_text_names_only_the_general_cause_and_no_command():
    for lang in ("pt", "en"):
        for code in (
            "extra_install_failed",
            "extra_install_offline",
            "extra_install_git_missing",
            "extra_install_disk_full",
            "extra_install_timeout",
        ):
            text = message(code, {"extra": "sam", "component": component_names("sam")}, lang)
            assert "pip" not in text and "SAM 2.1" in text and "extra" not in text
    assert "git" in message("extra_install_git_missing", {"extra": "sam"}, "en")


@pytest.mark.parametrize(
    ("lines", "cause"),
    [
        (["ERROR: Cannot find command 'git' - do you have 'git' installed and in your PATH?"], "git_missing"),
        (["WARNING: Failed to establish a new connection: getaddrinfo failed"], "offline"),
        (["ERROR: Could not install packages due to an OSError: [Errno 28] No space left"], "disk_full"),
        (["OSError: [WinError 112] There is not enough space on the disk"], "disk_full"),
        (["ERROR: something else"], ""),
    ],
)
def test_the_cause_of_a_pip_failure_comes_from_its_last_lines(lines, cause):
    assert failure_cause(lines) == cause


def test_a_failed_pip_without_git_has_its_own_code(pip, matching):
    pip.code, pip.lines = 1, ["ERROR: Cannot find command 'git'"]
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), Probes(), matching, ["x"], Context())
    assert caught.value.code == "extra_install_git_missing"
    assert caught.value.public_params["extra"] == "sam"


def test_the_sam_extra_installs_what_its_family_imports():
    names = {line.split(">")[0].split("@")[0].strip().lower() for line in extra_requirements("sam")}
    assert {"torch", "timm"} <= names


def test_the_consent_text_names_the_licence_and_no_package():
    text = message("install_consent_required", {"extra": "sam", "licence": "Apache-2.0"}, "en")
    assert "Apache-2.0" in text and "sam" not in text


@pytest.fixture
def queue(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield scheduler
        scheduler.shutdown()


def test_the_job_installs_on_the_cpu_lane_and_makes_the_family_usable(queue, pip, matching):
    devices = Probes()
    job = submit_install(queue, devices, matching, True)
    assert (job.kind, job.lane, job.project, job.params) == (INSTALL, "cpu", None, {"extra": "sam"})
    done = queue.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert done.result["installed"] is True and devices.refreshed == 1
    assert availability(matching, devices.get()).status == "installed"


def test_a_failed_job_reports_a_code_without_paths(queue, pip, matching):
    pip.code = 1
    done = queue.wait(submit_install(queue, Probes(), matching, True).id, WAIT)
    assert (done.state, done.error_code, done.error_params) == (
        "failed",
        "extra_install_failed",
        {"extra": "sam", "component": component_names("sam")},
    )


def test_the_same_extra_is_not_queued_twice(queue, pip, matching):
    devices = Probes()
    pip.hang, pip.lines = True, []
    one = submit_install(queue, devices, matching, True)
    two = submit_install(queue, devices, matching, True)
    assert one.id == two.id
    queue.cancel(one.id)
    assert queue.wait(one.id, WAIT).state in ("cancelled", "done")


@pytest.mark.parametrize("lane", ["cpu", "cuda:0", "mps"])
def test_the_install_is_refused_while_any_ml_job_is_active(queue, pip, matching, lane):
    release = threading.Event()
    busy = queue.submit("ml_train", lambda context: release.wait(WAIT) and {}, None, {}, lane=lane)
    try:
        with pytest.raises(MlEnvBusy) as caught:
            submit_install(queue, Probes(), matching, True)
        assert caught.value.code == "ml_env_busy" and pip.commands == []
    finally:
        release.set()
        queue.wait(busy.id, WAIT)


def test_a_light_job_does_not_block_the_install(queue, pip, matching):
    release = threading.Event()
    light = queue.submit("filler", lambda context: release.wait(WAIT) and {}, None, {})
    try:
        job = submit_install(queue, Probes(), matching, True)
        assert queue.wait(job.id, WAIT).state == "done"
    finally:
        release.set()
        queue.wait(light.id, WAIT)


def test_two_requests_at_once_make_one_job(queue, pip, matching):
    pip.hang, pip.lines = True, []
    devices, found, errors = Probes(), [], []

    def ask():
        try:
            found.append(submit_install(queue, devices, matching, True).id)
        except MlEnvBusy as error:
            errors.append(error)

    threads = [threading.Thread(target=ask) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(set(found)) == 1 and not errors
    queue.cancel(found[0])
    queue.wait(found[0], WAIT)


def test_the_job_gives_pip_the_cache_under_the_home_of_the_app(queue, pip, matching):
    job = submit_install(queue, Probes(), matching, True)
    queue.wait(job.id, WAIT)
    ((command, _),) = pip.commands
    assert Path(command[command.index("--cache-dir") + 1]) == queue.workspace.root / "cache" / "pip"


def test_the_install_is_refused_without_consent(queue, pip, matching):
    with pytest.raises(InstallConsentRequired) as caught:
        submit_install(queue, Probes(), matching, False)
    assert caught.value.params == {"extra": "sam", "licence": "Apache-2.0"}
    assert pip.commands == []


def test_the_install_is_refused_when_the_ml_python_does_not_answer(queue, pip, matching):
    with pytest.raises(MlPythonUnavailable):
        submit_install(queue, Probes(ok=False), matching, True)


def test_the_install_is_refused_when_the_app_does_not_know_the_extra(queue, pip, matching):
    with pytest.raises(ExtraInstallUnavailable):
        submit_install(queue, Probes(), replace(matching, extra="unknown"), True)
    assert pip.commands == []


def managed_env(root):
    folder = env_dir(root)
    python = venv_python(folder)
    python.parent.mkdir(parents=True)
    python.write_bytes(b"")
    write_state(folder, EnvState(("ml",), "cpu"))
    return python


def test_the_managed_environment_gets_the_torch_index_and_records_the_extra(queue, pip, matching):
    devices = Probes()
    devices.python = managed_env(queue.workspace.root)
    done = queue.wait(submit_install(queue, devices, matching, True).id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    (command, _), (rest, _) = pip.commands
    assert command[0] == str(devices.python) and rest[0] == str(devices.python)
    assert command[command.index("--index-url") + 1] == "https://download.pytorch.org/whl/cpu"
    assert "--extra-index-url" not in command + rest and "--index-url" not in rest
    assert read_state(env_dir(queue.workspace.root)).extras == ("ml", "sam")


def test_a_managed_environment_that_lost_its_pip_is_refused_and_nothing_runs(
    queue, pip, matching, monkeypatch
):
    monkeypatch.setattr(envs, "can_receive_packages", lambda python: False)
    devices = Probes()
    devices.python = managed_env(queue.workspace.root)
    with pytest.raises(MlEnvDamaged):
        submit_install(queue, devices, matching, True)
    assert pip.commands == [] and queue.list() == []


CUDA = "https://download.pytorch.org/whl/cu126"
PYTHON = Path("ml-python")


def test_torch_comes_from_the_torch_index_alone_and_the_rest_from_the_default_index():
    commands = install.pip_commands(PYTHON, ["--cache-dir", "c"], CUDA, ["torch>=2.8,<2.16", "timm>=1.0.20"])
    first, second = commands
    assert first[first.index("--index-url") + 1] == CUDA
    assert "torch>=2.8,<2.16" in first and "torchvision>=0.23,<0.30" in first and "timm>=1.0.20" not in first
    assert second[-1:] == ["timm>=1.0.20"] and "--index-url" not in second
    assert all("--extra-index-url" not in command for command in commands)
    assert all("--cache-dir" in command for command in commands)


def test_a_torchvision_pin_of_the_extra_is_kept_and_not_doubled():
    reqs = ["torch>=2.8,<2.16", "torchvision>=0.23,<0.30", "scipy>=1.11"]
    first, second = install.pip_commands(PYTHON, [], CUDA, reqs)
    assert first[-2:] == reqs[:2] and second[-1:] == ["scipy>=1.11"]


def test_an_extra_that_is_only_torch_is_one_command():
    (only,) = install.pip_commands(PYTHON, [], CUDA, ["torch>=2.8,<2.16"])
    assert "--index-url" in only


def test_no_torch_index_or_no_torch_is_one_plain_command():
    assert install.pip_commands(PYTHON, [], None, ["torch>=2.8", "timm"])[0][-2:] == ["torch>=2.8", "timm"]
    (plain,) = install.pip_commands(PYTHON, [], CUDA, ["transformers>=5.9"])
    assert "--index-url" not in plain and plain[-1] == "transformers>=5.9"


def test_the_commands_stop_at_the_first_that_fails():
    ran = []

    def run(command, context, steps):
        ran.append(command)
        return install.PipRun(1, False, False, "", steps)

    result = install.run_pip_commands([["a"], ["b"]], None, 2, run)
    assert ran == [["a"]] and result.code == 1


def test_another_python_gets_no_torch_index_and_no_state(queue, pip, matching):
    done = queue.wait(submit_install(queue, Probes(), matching, True).id, WAIT)
    ((command, _),) = pip.commands
    assert done.state == "done" and "--extra-index-url" not in command
    assert not env_dir(queue.workspace.root).exists()


def test_a_python_that_cannot_receive_packages_is_refused_and_nothing_runs(queue, pip, matching, monkeypatch):
    monkeypatch.setattr(envs, "can_receive_packages", lambda python: False)
    with pytest.raises(MlEnvExternal) as caught:
        submit_install(queue, Probes(), matching, True)
    assert caught.value.code == "ml_env_external" and caught.value.params == {}
    assert pip.commands == [] and queue.list() == []


def test_a_standalone_extra_installs_with_the_same_job_and_no_family(queue, pip):
    umap = STANDALONE_EXTRAS["umap"]
    devices = Probes(before={"umap": None}, after={"umap": "0.5", "sklearn": "1.5"})
    with pytest.raises(InstallConsentRequired):
        submit_install(queue, devices, umap, False)
    job = submit_install(queue, devices, umap, True)
    assert (job.kind, job.lane, job.params) == (INSTALL, "cpu", {"extra": "umap"})
    done = queue.wait(job.id, WAIT)
    assert done.state == "done" and done.result["installed"] is True and devices.refreshed == 1
    assert "umap-learn>=0.5" in pip.commands[0][0]


def test_a_standalone_extra_that_stays_missing_is_a_failed_install(queue, pip):
    devices = Probes(before={"umap": None}, after={"umap": None})
    done = queue.wait(submit_install(queue, devices, STANDALONE_EXTRAS["umap"], True).id, WAIT)
    assert (done.state, done.error_code) == ("failed", "extra_install_failed")
