import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from continuous_learning.core.errors_install import (
    MlEnvBusy,
    MlEnvConsentRequired,
    MlEnvCreateFailed,
    MlEnvDamaged,
    MlEnvExternal,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml.envs import envs
from continuous_learning.ml.envs.devices import Device, Probe
from continuous_learning.ml.envs.envs import (
    CREATE,
    EnvState,
    can_receive_packages,
    choose_index,
    clean_environment,
    env_dir,
    env_kind,
    forget_extra,
    has_pip,
    index_url,
    install_target,
    managed_python,
    nvidia_gpu,
    read_state,
    record_extra,
    removable_extras,
    resolve_ml_python,
    run_create,
    same_python,
    submit_create,
    torch_index,
    venv_python,
    venv_root,
    write_state,
)

WAIT = 30
SERVER = Path("server") / "python"
CPU = Device("cpu", "cpu", "x86", None, 8)
GPU = Device("cuda:0", "cuda", "gpu", 8000, None)


class Devices:
    """A device probe that records the Python it is told to use."""

    def __init__(self, found=(CPU,), ok=True):
        self.python = SERVER
        self.found = found
        self.ok = ok
        self.used = []
        self.refreshed = 0

    def get(self, refresh=False):
        self.refreshed += int(refresh)
        return Probe(python=str(self.python), ok=self.ok, devices=self.found)

    def use(self, python):
        self.used.append(python)
        self.python = python


class Context:
    """A job context that records the progress and may say it was cancelled."""

    job_id = "j0001"

    def __init__(self, cancel=False):
        self.steps = []
        self.cancel = cancel

    def progress(self, done, total, unit="items"):
        self.steps.append((done, total, unit))

    def cancelled(self):
        return self.cancel


class MakeVenv:
    """A stand-in for ``make_venv`` that lays out a venv with (or without) pip and records its calls."""

    def __init__(self, with_pip=True):
        self.with_pip = with_pip
        self.calls = []

    def __call__(self, server, folder):
        self.calls.append((server, folder))
        fake_venv(folder, self.with_pip)


class Completed:
    """A stand-in for ``subprocess.run`` that records the command and answers ``code``."""

    def __init__(self, code=0, error=None):
        self.code = code
        self.error = error
        self.commands = []

    def __call__(self, command, **options):
        self.commands.append((command, options))
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(command, self.code, b"", b"path/that/stays/in/the/log\n")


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


class Smi:
    """A stand-in for ``subprocess.run`` of ``nvidia-smi -L``."""

    def __init__(self, code=0, out=b"GPU 0: Some card (UUID: GPU-1)\n", error=None):
        self.code = code
        self.out = out
        self.error = error
        self.commands = []

    def __call__(self, command, **options):
        self.commands.append(command)
        if self.error is not None:
            raise self.error
        return subprocess.CompletedProcess(command, self.code, self.out, b"")


@pytest.fixture(autouse=True)
def no_nvidia(monkeypatch):
    monkeypatch.setattr(envs, "nvidia_gpu", lambda: False)


@pytest.fixture
def queue(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        scheduler.start()
        yield scheduler
        scheduler.shutdown()


def test_the_python_of_a_venv_depends_on_the_system(tmp_path):
    assert venv_python(tmp_path, "Windows") == tmp_path / "Scripts" / "python.exe"
    assert venv_python(tmp_path, "Linux") == tmp_path / "bin" / "python"
    assert env_dir(tmp_path) == tmp_path / "envs" / "ml"


def test_the_ml_python_is_the_setting_then_the_managed_environment_then_the_server(tmp_path):
    setting = Path("other") / "python"
    assert resolve_ml_python(None, tmp_path, SERVER) == SERVER
    python = fake_venv(env_dir(tmp_path))
    assert managed_python(tmp_path) == python
    assert resolve_ml_python(None, tmp_path, SERVER) == python
    assert resolve_ml_python(setting, tmp_path, SERVER) == setting


def test_the_kind_of_environment(tmp_path):
    assert env_kind(SERVER, None, tmp_path) == "server"
    python = fake_venv(env_dir(tmp_path))
    assert env_kind(python, None, tmp_path) == "managed"
    assert env_kind(SERVER, None, tmp_path) == "server"
    assert env_kind(python, python, tmp_path) == "external"


def test_the_managed_environment_is_found_whatever_the_spelling_of_its_python(tmp_path, monkeypatch):
    python = fake_venv(env_dir(tmp_path))
    other = python.parent / ".." / python.parent.name / python.name
    monkeypatch.chdir(tmp_path)
    relative = python.relative_to(tmp_path)
    assert env_kind(other, None, tmp_path) == "managed"
    assert env_kind(relative, None, tmp_path) == "managed"
    assert install_target(other, tmp_path).managed is True
    assert not same_python(python, tmp_path / "missing")


def test_only_a_venv_with_pip_receives_packages(tmp_path):
    loose = tmp_path / "loose" / "bin" / "python"
    assert venv_root(loose) is None and not can_receive_packages(loose)
    bare = fake_venv(tmp_path / "bare", with_pip=False)
    assert venv_root(bare) == tmp_path / "bare" and not has_pip(tmp_path / "bare")
    assert not can_receive_packages(bare)
    assert can_receive_packages(fake_venv(tmp_path / "full"))


def test_pip_is_found_in_both_layouts(tmp_path):
    windows = tmp_path / "w" / "Lib" / "site-packages" / "pip"
    posix = tmp_path / "p" / "lib" / "python3.12" / "site-packages" / "pip"
    for folder in (windows, posix):
        folder.mkdir(parents=True)
        (folder / "__init__.py").write_text("", encoding="utf-8")
    assert has_pip(tmp_path / "w") and has_pip(tmp_path / "p")


@pytest.mark.parametrize(
    ("system", "kinds", "index"),
    [
        ("Linux", {"cpu"}, "cpu"),
        ("Linux", {"cuda", "cpu"}, "cu126"),
        ("Windows", {"cpu"}, "pypi"),
        ("Windows", {"cuda", "cpu"}, "cu126"),
        ("Darwin", {"mps", "cpu"}, "pypi"),
        ("FreeBSD", set(), "cpu"),
    ],
)
def test_the_torch_index_follows_the_devices(system, kinds, index):
    assert torch_index(system, kinds) == index


def test_the_address_of_each_index():
    assert index_url("cpu") == "https://download.pytorch.org/whl/cpu"
    assert index_url("cu126") == "https://download.pytorch.org/whl/cu126"
    assert index_url("pypi") is None and index_url("unknown") is None


def test_the_state_is_written_read_and_extended(tmp_path):
    assert read_state(tmp_path) == EnvState()
    (tmp_path / "state.json").write_text("not json", encoding="utf-8")
    assert read_state(tmp_path) == EnvState()
    write_state(tmp_path, EnvState(("sam",), "cu126"))
    record_extra(tmp_path, "ml")
    record_extra(tmp_path, "ml")
    assert read_state(tmp_path) == EnvState(("ml", "sam"), "cu126")
    assert [item.name for item in tmp_path.iterdir()] == ["state.json"]


def test_the_extras_a_rebuild_has_not_installed_stay_listed_until_each_is_installed(tmp_path):
    write_state(tmp_path, EnvState((), "cpu", ("ml", "sam")))
    assert read_state(tmp_path).pending == ("ml", "sam")
    record_extra(tmp_path, "ml")
    assert read_state(tmp_path) == EnvState(("ml",), "cpu", ("sam",))
    forget_extra(tmp_path, "ml")
    assert read_state(tmp_path) == EnvState((), "cpu", ("sam",))
    record_extra(tmp_path, "sam")
    assert "pending" not in json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))


def test_an_older_state_file_is_read_without_a_warning_and_rewritten_once(tmp_path, caplog):
    (tmp_path / "state.json").write_text('{"extras": ["ml"], "torch_index": "cpu"}', encoding="utf-8")
    with caplog.at_level("WARNING"):
        assert read_state(tmp_path) == EnvState(("ml",), "cpu")
        assert read_state(tmp_path) == EnvState(("ml",), "cpu")
    assert "damaged_file" not in caplog.text
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8")) == {
        "format_version": 1,
        "extras": ["ml"],
        "torch_index": "cpu",
    }
    assert [item.name for item in tmp_path.iterdir()] == ["state.json"]


def test_the_state_carries_a_format_version_and_an_older_file_is_still_read(tmp_path):
    write_state(tmp_path, EnvState(("sam",), "cu126"))
    assert json.loads((tmp_path / "state.json").read_text(encoding="utf-8"))["format_version"] == 1
    (tmp_path / "state.json").write_text('{"extras": ["ml"], "torch_index": "cpu"}', encoding="utf-8")
    assert read_state(tmp_path) == EnvState(("ml",), "cpu")
    (tmp_path / "state.json").write_text('{"format_version": 99, "extras": ["ml"]}', encoding="utf-8")
    assert read_state(tmp_path) == EnvState()


def test_the_install_target(tmp_path):
    python = fake_venv(env_dir(tmp_path))
    write_state(env_dir(tmp_path), EnvState(("ml",), "cpu"))
    managed = install_target(python, tmp_path)
    assert (managed.managed, managed.index_url, managed.extras) == (True, index_url("cpu"), ("ml",))
    other = fake_venv(tmp_path / "other")
    assert install_target(other, tmp_path).managed is False
    assert install_target(other, tmp_path).index_url is None
    with pytest.raises(MlEnvExternal):
        install_target(tmp_path / "system" / "python", tmp_path)


def test_a_managed_environment_that_lost_its_pip_is_damaged(tmp_path):
    folder = env_dir(tmp_path)
    python = fake_venv(folder, with_pip=False)
    with pytest.raises(MlEnvDamaged) as caught:
        install_target(python, tmp_path)
    assert caught.value.code == "ml_env_damaged" and caught.value.params == {}


def test_venv_runs_without_the_variables_that_move_packages():
    clean = clean_environment({"PATH": "p", "pip_index_url": "x", "PYTHONPATH": "s", "VIRTUAL_ENV": "v"})
    assert clean == {"PATH": "p"}


def test_make_venv_runs_the_server_python(tmp_path, monkeypatch):
    completed = Completed()
    monkeypatch.setattr(envs.subprocess, "run", completed)
    envs.make_venv(SERVER, tmp_path / "new")
    envs.make_venv(SERVER, tmp_path)
    (first, options), (second, _) = completed.commands
    assert first == [str(SERVER), "-m", "venv", str(tmp_path / "new")]
    assert second == [str(SERVER), "-m", "venv", "--clear", str(tmp_path)]
    assert options["timeout"] == envs.CREATE_TIMEOUT and options["stdin"] == subprocess.DEVNULL


@pytest.mark.parametrize(
    "completed", [Completed(code=1), Completed(error=OSError("no such file: /x/python"))]
)
def test_a_failed_venv_is_a_generic_error(tmp_path, monkeypatch, completed):
    monkeypatch.setattr(envs.subprocess, "run", completed)
    with pytest.raises(MlEnvCreateFailed) as caught:
        envs.make_venv(SERVER, tmp_path / "new")
    assert caught.value.code == "ml_env_create_failed" and caught.value.params == {}


def test_the_job_makes_the_venv_records_the_index_and_switches_the_ml_python(tmp_path, monkeypatch):
    make = MakeVenv()
    monkeypatch.setattr(envs, "make_venv", make)
    monkeypatch.setattr(envs.platform, "system", lambda: "Linux")
    devices = Devices(found=(GPU, CPU))
    context = Context()
    result = run_create(tmp_path, SERVER, devices, context)
    python = venv_python(env_dir(tmp_path))
    assert result == {"created": True, "cancelled": False, "torch_index": "cu126"}
    assert make.calls == [(SERVER, env_dir(tmp_path))]
    assert devices.used == [python] and devices.refreshed == 1
    assert read_state(env_dir(tmp_path)) == EnvState((), "cu126")
    assert context.steps[-1] == (2, 2, "steps")


def test_a_probe_that_failed_chooses_the_cpu(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv())
    monkeypatch.setattr(envs.platform, "system", lambda: "Linux")
    result = run_create(tmp_path, SERVER, Devices(found=(GPU, CPU), ok=False), Context())
    assert result["torch_index"] == "cpu"


def test_an_existing_environment_is_kept(tmp_path, monkeypatch):
    make = MakeVenv()
    monkeypatch.setattr(envs, "make_venv", make)
    fake_venv(env_dir(tmp_path))
    write_state(env_dir(tmp_path), EnvState(("sam",), "pypi"))
    devices = Devices()
    result = run_create(tmp_path, SERVER, devices, Context())
    assert result == {"created": False, "cancelled": False, "torch_index": "pypi"}
    assert make.calls == [] and read_state(env_dir(tmp_path)).extras == ("sam",)
    assert devices.used == [venv_python(env_dir(tmp_path))]


def test_an_environment_that_lost_its_pip_is_made_again(tmp_path, monkeypatch):
    make = MakeVenv()
    monkeypatch.setattr(envs, "make_venv", make)
    monkeypatch.setattr(envs.platform, "system", lambda: "Linux")
    fake_venv(env_dir(tmp_path), with_pip=False)
    result = run_create(tmp_path, SERVER, Devices(), Context())
    assert result == {"created": True, "cancelled": False, "torch_index": "cpu"}
    assert make.calls == [(SERVER, env_dir(tmp_path))]


def test_a_venv_without_pip_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv(with_pip=False))
    devices = Devices()
    with pytest.raises(MlEnvCreateFailed):
        run_create(tmp_path, SERVER, devices, Context())
    assert devices.used == []


def test_a_cancel_leaves_the_ml_python_as_it_was(tmp_path, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv())
    devices = Devices()
    result = run_create(tmp_path, SERVER, devices, Context(cancel=True))
    assert result["cancelled"] is True and devices.used == []


def test_the_create_needs_consent_and_no_external_setting(queue):
    with pytest.raises(MlEnvConsentRequired) as refused:
        submit_create(queue, Devices(), None, False)
    assert refused.value.code == "ml_env_create_consent_required"
    with pytest.raises(MlEnvExternal):
        submit_create(queue, Devices(), Path("other"), True)
    assert queue.list() == []


def test_the_create_job_runs_on_the_cpu_lane(queue, monkeypatch):
    monkeypatch.setattr(envs, "make_venv", MakeVenv())
    devices = Devices()
    job = submit_create(queue, devices, None, True)
    assert (job.kind, job.lane, job.params) == (CREATE, "cpu", {})
    done = queue.wait(job.id, WAIT)
    assert done.state == "done", (done.error_code, done.error_params)
    assert devices.used == [venv_python(env_dir(queue.workspace.root))]


def test_the_create_is_refused_while_an_ml_job_runs(queue, monkeypatch):
    make = MakeVenv()
    monkeypatch.setattr(envs, "make_venv", make)
    release = threading.Event()
    busy = queue.submit("ml_train", lambda context: release.wait(WAIT) and {}, None, {}, lane="cuda:0")
    try:
        with pytest.raises(MlEnvBusy):
            submit_create(queue, Devices(), None, True)
        assert make.calls == []
    finally:
        release.set()
    queue.wait(busy.id, WAIT)


@pytest.mark.integration
def test_a_real_empty_venv_is_found_as_a_venv(tmp_path):
    folder = tmp_path / "venv"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(folder)], check=True, timeout=120)
    python = venv_python(folder)
    assert python.is_file() and venv_root(python) == folder
    assert not has_pip(folder) and not can_receive_packages(python)


def test_without_nvidia_smi_there_is_no_gpu(monkeypatch):
    monkeypatch.setattr(envs.shutil, "which", lambda name: None)
    assert nvidia_gpu() is False


@pytest.mark.parametrize(
    ("smi", "found"),
    [
        (Smi(), True),
        (Smi(code=9), False),
        (Smi(out=b"No devices were found\n"), False),
        (Smi(error=subprocess.TimeoutExpired("nvidia-smi", 1)), False),
        (Smi(error=OSError("x")), False),
    ],
)
def test_nvidia_smi_finds_a_gpu_only_when_it_answers_with_one(monkeypatch, smi, found):
    monkeypatch.setattr(envs.shutil, "which", lambda name: "nvidia-smi")
    monkeypatch.setattr(envs.subprocess, "run", smi)
    assert nvidia_gpu() is found
    assert smi.commands == [["nvidia-smi", "-L"]]


def test_a_gpu_without_torch_chooses_the_cuda_index(monkeypatch):
    monkeypatch.setattr(envs, "nvidia_gpu", lambda: True)
    without_torch = Probe(python="p", ok=True, devices=(CPU,))
    assert choose_index(without_torch, "Windows") == "cu126"
    assert choose_index(without_torch, "Linux") == "cu126"


def test_torch_that_sees_no_gpu_and_a_failed_probe_keep_the_cpu_choice(monkeypatch):
    monkeypatch.setattr(envs, "nvidia_gpu", lambda: True)
    with_torch = Probe(python="p", ok=True, torch="2.5", devices=(CPU,))
    failed = Probe(python="p", ok=False, devices=(CPU,))
    assert choose_index(with_torch, "Linux") == "cpu"
    assert choose_index(failed, "Linux") == "cpu"
    assert choose_index(failed, "Windows") == "pypi"


def test_no_gpu_anywhere_keeps_the_cpu_choice():
    assert choose_index(Probe(python="p", ok=True, devices=(CPU,)), "Linux") == "cpu"


def test_an_extra_is_forgotten_and_the_index_kept(tmp_path):
    write_state(tmp_path, EnvState(("ml", "sam"), "cu126"))
    forget_extra(tmp_path, "ml")
    assert read_state(tmp_path) == EnvState(("sam",), "cu126")


def test_only_the_managed_environment_has_removable_extras(tmp_path):
    python = fake_venv(env_dir(tmp_path))
    write_state(env_dir(tmp_path), EnvState(("sam",), "cpu"))
    assert removable_extras(None, tmp_path, python) == {"sam"}
    assert removable_extras(Path("elsewhere"), tmp_path, python) == frozenset()
    assert removable_extras(None, tmp_path, SERVER) == frozenset()


def test_an_extra_whose_packages_all_serve_another_recorded_one_is_not_removable(tmp_path):
    python = fake_venv(env_dir(tmp_path))
    write_state(env_dir(tmp_path), EnvState(("ml", "mobilesam"), "cpu"))
    assert removable_extras(None, tmp_path, python) == {"mobilesam"}
