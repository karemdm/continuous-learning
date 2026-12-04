import subprocess
from pathlib import Path

import pytest

from continuous_learning.core.errors import (
    ExtraInstallFailed,
    ExtraInstallUnavailable,
    InstallConsentRequired,
    MlPythonUnavailable,
    message,
    private_keys,
)
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.ml import install
from continuous_learning.ml.devices import Device, Probe
from continuous_learning.ml.families import Families, availability
from continuous_learning.ml.install import (
    INSTALL,
    can_install,
    extra_requirements,
    install_command,
    run_install,
    submit_install,
)

WAIT = 30
CPU = Device("cpu", "cpu", "x86", None, 8)
BASE = {"torch": "2.5", "timm": "1.0", "sam2": None}
DONE = {"torch": "2.5", "timm": "1.0", "sam2": "1.0"}
LINES = [
    'torch>=2.5.1; extra == "sam"',
    'hydra-core>=1.3.2; extra == "sam"',
    'SAM-2 @ git+https://example.invalid/sam2@abc; extra == "sam"',
    'old-thing>=1; python_version < "3.12" and extra == "sam"',
    'onnx>=1.16; extra == "onnx"',
    "numpy>=1.26",
]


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
        self.cancel_after = cancel_after

    def progress(self, done, total, unit="items"):
        self.steps.append((done, total, unit))

    def cancelled(self):
        return self.cancel_after is not None and len(self.steps) > self.cancel_after


class Pip:
    """A stand-in for ``subprocess.Popen`` that prints the given lines and exits with ``code``."""

    def __init__(self, lines, code=0):
        self.lines = lines
        self.code = code
        self.terminated = False
        self.commands = []

    def __call__(self, command, **options):
        self.commands.append((command, options))
        self.stdout = iter(self.lines)
        return self

    def terminate(self):
        self.terminated = True

    def wait(self):
        return self.code


@pytest.fixture
def pip(monkeypatch):
    fake = Pip(["Collecting torch\n", "Collecting hydra-core\n", "Successfully installed torch\n"])
    monkeypatch.setattr(install.subprocess, "Popen", fake)
    monkeypatch.setattr(install.metadata, "requires", lambda name: LINES)
    return fake


@pytest.fixture
def matching():
    return Families().get("det-matching-ntt")


def test_the_command_to_install_an_extra_by_hand():
    assert install_command("sam") == 'python -m pip install ".[sam]"'


def test_the_requirements_of_an_extra_come_from_the_metadata(monkeypatch):
    monkeypatch.setattr(install.metadata, "requires", lambda name: LINES)
    assert extra_requirements("sam") == [
        "torch>=2.5.1",
        "hydra-core>=1.3.2",
        "SAM-2 @ git+https://example.invalid/sam2@abc",
        'old-thing>=1 ; python_version < "3.12"',
    ]
    assert extra_requirements("onnx") == ["onnx>=1.16"]
    assert extra_requirements("none") == []


def test_an_application_without_metadata_lists_no_requirements(monkeypatch):
    def missing(name):
        raise install.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(install.metadata, "requires", missing)
    assert extra_requirements("sam") == []
    monkeypatch.setattr(install.metadata, "requires", lambda name: None)
    assert extra_requirements("sam") == []


def test_the_real_family_that_needs_the_sam_extra_is_found_and_installable(matching, monkeypatch):
    found = availability(matching, Probes().get())
    assert (found.status, found.missing, matching.extra) == ("needs_extra", ("sam2",), "sam")
    monkeypatch.setattr(install.metadata, "requires", lambda name: LINES)
    assert can_install(matching) is True
    monkeypatch.setattr(install.metadata, "requires", lambda name: [])
    assert can_install(matching) is False


def test_the_install_runs_pip_with_the_ml_python_and_asks_the_probe_again(pip, matching):
    devices, context = Probes(), Context()
    result = run_install(Path("ml-python"), devices, matching, ["torch>=2.5.1", "x"], context)
    assert result == {"extra": "sam", "cancelled": False, "installed": True}
    ((command, options),) = pip.commands
    assert command[:4] == ["ml-python", "-m", "pip", "install"] and command[-2:] == ["torch>=2.5.1", "x"]
    assert options["stderr"] == subprocess.STDOUT
    assert devices.refreshed == 1
    assert context.steps[0] == (0, 3, "steps") and context.steps[-1][0] == context.steps[-1][1]
    assert all(unit == "steps" for _, _, unit in context.steps)
    assert availability(matching, devices.get()).status == "installed"


def test_a_failed_pip_is_an_error_without_its_text(pip, matching):
    pip.code = 1
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), Probes(), matching, ["x"], Context())
    error = caught.value
    assert error.code == "extra_install_failed" and error.public_params == {"extra": "sam"}
    assert private_keys(error.code, error.params) == ["reason"]
    assert "pip exited" not in message(error.code, error.public_params, "en")


def test_an_install_that_leaves_modules_missing_fails(pip, matching):
    with pytest.raises(ExtraInstallFailed) as caught:
        run_install(Path("ml-python"), Probes(after=BASE), matching, ["x"], Context())
    assert caught.value.params["reason"] == "still missing sam2"


def test_a_python_that_cannot_start_is_an_error(monkeypatch, matching):
    def refuse(command, **options):
        raise OSError("no such file")

    monkeypatch.setattr(install.subprocess, "Popen", refuse)
    with pytest.raises(ExtraInstallFailed):
        run_install(Path("ml-python"), Probes(), matching, ["x"], Context())


def test_a_cancel_stops_pip_and_does_not_probe(pip, matching):
    devices = Probes()
    result = run_install(Path("ml-python"), devices, matching, ["x"], Context(cancel_after=1))
    assert result["cancelled"] is True and result["installed"] is False
    assert pip.terminated is True and devices.refreshed == 0


def test_the_texts_tell_how_to_install_in_both_languages():
    for lang, word in (("pt", "na pasta da aplicação"), ("en", "in the folder of the application")):
        for code, params in (
            ("family_not_installed", {"family": "det", "extra": "sam", "missing": "sam2"}),
            ("component_not_installed", {"component": "sam21", "extra": "sam", "missing": "sam2"}),
            ("extra_install_unavailable", {"extra": "sam"}),
            ("extra_install_failed", {"extra": "sam"}),
        ):
            text = message(code, params, lang)
            assert 'python -m pip install ".[sam]"' in text and word in text.lower()


def test_the_consent_text_names_the_extra_and_the_licence():
    text = message("install_consent_required", {"extra": "sam", "licence": "Apache-2.0"}, "en")
    assert "sam" in text and "Apache-2.0" in text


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
        {"extra": "sam"},
    )


def test_the_same_extra_is_not_queued_twice(queue, pip, matching):
    devices = Probes()
    first = queue.submit("filler", lambda context: {}, None, {}, lane="cpu")
    one = submit_install(queue, devices, matching, True)
    two = submit_install(queue, devices, matching, True)
    assert one.id == two.id
    queue.wait(first.id, WAIT)
    assert queue.wait(one.id, WAIT).state == "done"


def test_the_install_is_refused_without_consent(queue, pip, matching):
    with pytest.raises(InstallConsentRequired) as caught:
        submit_install(queue, Probes(), matching, False)
    assert caught.value.params == {"extra": "sam", "licence": "Apache-2.0"}
    assert pip.commands == []


def test_the_install_is_refused_when_the_ml_python_does_not_answer(queue, pip, matching):
    with pytest.raises(MlPythonUnavailable):
        submit_install(queue, Probes(ok=False), matching, True)


def test_the_install_is_refused_when_the_app_does_not_know_the_extra(queue, pip, matching, monkeypatch):
    monkeypatch.setattr(install.metadata, "requires", lambda name: [])
    with pytest.raises(ExtraInstallUnavailable):
        submit_install(queue, Probes(), matching, True)
    assert pip.commands == []
