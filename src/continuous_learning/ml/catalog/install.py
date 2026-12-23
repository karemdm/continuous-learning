"""Install the packages of an extra (``sam``, ``ml``...) in the ML Python, as a job (``ml_install_extra``).

A family whose modules the ML Python lacks is ``needs_extra`` (``ml/catalog/families.py``). The person can
install the extra from the Models screen, after agreeing to what is installed: the job runs ``pip install``
with the requirements the table of ``ml/catalog/extras.py`` lists for that extra (the same as
``pyproject.toml``) with the ML Python, then asks the device probe again so the family can be chosen without
restarting the application. It never reads or writes anything of the workspace except the pip cache of the
application and, when the ML Python is the environment the application manages (``ml/envs/envs.py``), its
``state.json``.

In the managed environment torch and torchvision come from the torch index chosen for the device when it was
made (``--index-url``, in a command before the rest, so PyPI cannot win with a CPU build), and the extra is
recorded in its state once installed. Any other ML Python must be a venv with pip; otherwise the request is
refused with ``ml_env_external`` and nothing runs.

Pip runs with its own cache folder (under the home of the application), without the ``PIP_*`` variables of the
person's environment and without asking anything. A cancel stops pip and every process it started (a ``git``
clone, a build), even when pip prints nothing. The probe runs again after a cancel or a failure too, since
packages may have changed. The job is refused (``ml_env_busy``) while any machine-learning job is waiting or
running in any lane: a training could be using the torch that pip replaces.

When the ML Python does not answer the request is refused with ``ml_python_unavailable``. A failed
installation is ``extra_install_failed``, or ``extra_install_offline``, ``extra_install_git_missing``,
``extra_install_disk_full`` or ``extra_install_timeout`` when the kind of failure is known; what pip printed
goes to the log only.
"""

import logging
import os
import re
import subprocess
import threading
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Protocol

from continuous_learning.core.errors_install import (
    ExtraInstallFailed,
    ExtraInstallUnavailable,
    InstallConsentRequired,
)
from continuous_learning.core.errors_ml import MlPythonUnavailable
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.extras import extra_requirements
from continuous_learning.ml.catalog.families import Family
from continuous_learning.ml.catalog.pip_orphans import marker_path, track, untrack
from continuous_learning.ml.core.runner import CREATION_FLAGS, kill_tree, mask_secrets
from continuous_learning.ml.envs.devices import CPU, DeviceProbe
from continuous_learning.ml.envs.envs import env_dir, install_target, record_extra

LOGGER = logging.getLogger(__name__)

INSTALL = "ml_install_extra"
TAIL_LINES = 40  # the last lines pip printed, kept for the log
COLLECTING = "Collecting "
INSTALLING = "Installing collected packages"
DOWNLOAD_PHASE = "pip_download"  # pip collects and downloads: how long it takes is not known ahead
INSTALL_PHASE = "pip_install"  # pip writes the packages it collected
CACHE_FOLDER = ("cache", "pip")  # under the home of the application
POLL_SECONDS = 0.25  # how often the job looks at the cancel and at pip
INSTALL_TIMEOUT = 3600.0  # seconds pip may run before the job gives up
OFFLINE_SIGNS = (
    "failed to establish a new connection",
    "connection aborted",
    "connection reset",
    "temporary failure in name resolution",
    "name or service not known",
    "getaddrinfo failed",
    "could not resolve host",
    "could not fetch url",
    "read timed out",
    "connecttimeout",
    "readtimeouterror",
)
DISK_FULL_SIGNS = (
    "no space left on device",
    "not enough space on the disk",
    "errno 28",
    "winerror 112",
)
KILL_WAIT = 5.0  # seconds to wait for the processes to disappear after the kill
PIP_ARGS: tuple[str, ...] = (
    "-m",
    "pip",
    "install",
    "--disable-pip-version-check",
    "--no-input",
    "--progress-bar",
    "off",
)


class NeedsExtra(Protocol):
    """What an installation needs to know about what it makes usable: a family, or a standalone extra."""

    @property
    def extra(self) -> str:
        """The pip extra to install."""

    @property
    def requires(self) -> Sequence[str]:
        """The import names that must be found in the ML Python afterwards."""

    @property
    def licence(self) -> Mapping[str, Any]:
        """The licence block (``code``) the consent names."""


def can_install(family: Family) -> bool:
    """Tell whether the application can install the extra of a family itself.

    Args:
        family: the family.

    Returns:
        True when the family names an extra the table of ``ml/catalog/extras.py`` lists.
    """
    return bool(family.extra) and bool(extra_requirements(family.extra))


def pip_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Give the environment for pip: the given one without the ``PIP_*`` variables.

    Args:
        environ: the environment of the server.

    Returns:
        A copy without any variable that starts with ``PIP_`` (any case), so a global index, proxy or cache
        setting of the person does not change what is installed.
    """
    return {name: value for name, value in environ.items() if not name.upper().startswith("PIP_")}


def read_output(
    process: "subprocess.Popen[str]", tail: deque[str], collected: list[int], installing: list[int]
) -> None:
    """Read what pip prints, in its own thread, so a silent pip never blocks the job.

    Args:
        process: pip.
        tail: receives the last lines.
        collected: receives one item per ``Collecting`` line.
        installing: receives one item once pip starts writing what it collected.
    """
    for line in process.stdout or ():
        tail.append(line.rstrip())
        if line.startswith(COLLECTING):
            collected.append(1)
        elif line.startswith(INSTALLING):
            installing.append(1)


def failure_cause(tail: Sequence[str]) -> str:
    """Tell the general kind of a pip failure from the last lines it printed.

    Args:
        tail: the last lines pip printed.

    Returns:
        ``git_missing`` when pip could not run git, ``disk_full`` when the disk had no space left,
        ``offline`` when a download could not connect, else empty (the generic failure).
    """
    text = "\n".join(tail).lower()
    if "cannot find command 'git'" in text or "git: command not found" in text:
        return "git_missing"
    if any(sign in text for sign in DISK_FULL_SIGNS):
        return "disk_full"
    if any(sign in text for sign in OFFLINE_SIGNS):
        return "offline"
    return ""


@dataclass(frozen=True)
class PipRun:
    """How a pip command ended.

    Attributes:
        code: its exit code (None when it was killed before it ended).
        cancelled: the job was cancelled and pip stopped with every process it started.
        timed_out: pip ran longer than the limit and was stopped.
        tail: the last lines it printed, for the log only.
        total: the steps the progress counted at the end.
    """

    code: int | None
    cancelled: bool
    timed_out: bool
    tail: str
    total: int


def follow_pip(
    command: Sequence[str],
    context: JobContext,
    steps: int,
    timeout: float | None = None,
    phase: str | None = DOWNLOAD_PHASE,
    marker: Path | None = None,
) -> PipRun:
    """Run a pip command, report its step and stop it on a cancel or after ``timeout``.

    The progress names the step (downloading, then installing) without a share done: the ``Collecting``
    lines say how many packages pip found so far, not how much of the work is left, so a percent would read
    as almost finished while the largest download is still ahead.

    Args:
        command: the command (the Python, ``-m pip`` and its arguments).
        context: the job context (progress and cancel).
        steps: the steps counted first; each ``Collecting`` line adds one.
        timeout: the seconds pip may run; None gives ``INSTALL_TIMEOUT``.
        phase: the step reported while pip collects; None for a pip command that installs nothing (a removal).
        marker: where the running pip is recorded (``pip_orphans``), so a later start can stop it if the
            server is killed hard; None records nothing.

    Returns:
        How it ended.

    Raises:
        OSError: if pip does not start.
    """
    limit = INSTALL_TIMEOUT if timeout is None else timeout
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    collected: list[int] = []
    installing: list[int] = []
    total = steps
    context.progress(0, 0, "steps", phase)
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        stdin=subprocess.DEVNULL,
        text=True,
        bufsize=1,
        env=pip_environment(os.environ),
        creationflags=CREATION_FLAGS,
    )
    if marker is not None:
        track(marker, process.pid)
    reader = threading.Thread(target=read_output, args=(process, tail, collected, installing), daemon=True)
    reader.start()
    cancelled = timed_out = False
    waited = 0.0
    reported = phase
    while not (cancelled or timed_out):
        try:
            process.wait(POLL_SECONDS)
            break
        except subprocess.TimeoutExpired:
            waited += POLL_SECONDS
        total = max(total, len(collected) + 1)
        step = INSTALL_PHASE if installing else phase
        if step != reported:
            reported = step
            context.progress(0, 0, "steps", step)
        cancelled = context.cancelled()
        timed_out = waited >= limit
        if cancelled or timed_out:
            kill_tree(process.pid, KILL_WAIT)
            process.wait()
    reader.join(KILL_WAIT)
    if marker is not None:
        untrack(marker)
    return PipRun(process.returncode, cancelled, timed_out, "\n".join(tail), total)


TORCH_PINS = {"torch": "torch>=2.8,<2.16", "torchvision": "torchvision>=0.23,<0.30"}  # built together


def requirement_name(line: str) -> str:
    """Give the package name of a requirement.

    Args:
        line: a requirement (``torch>=2.8``).

    Returns:
        The name in lower case with ``-`` (``torch``), or an empty text when there is none.
    """
    found = re.match(r"[A-Za-z0-9][A-Za-z0-9._-]*", line)
    return found.group(0).lower().replace("_", "-") if found else ""


def pip_commands(
    python: Path, cache: Sequence[str], index_url: str | None, requirements: Sequence[str]
) -> list[list[str]]:
    """Build the pip commands that install ``requirements`` with the torch index of the environment.

    Pip takes the highest version any index offers, so with the torch index as an extra index the PyPI
    build of torch (CPU only on Windows, and newer than the CUDA index) wins. With a torch index, torch and
    torchvision are therefore installed first from that index alone (``--index-url``, which also serves
    their dependencies), and the rest from the default index: pip then finds both satisfied and never
    replaces them (``timm`` and the like ask for an unpinned ``torchvision``).

    Args:
        python: the Python that runs pip.
        cache: the ``--cache-dir`` arguments, or none.
        index_url: the torch index, or None for the default index only (one command).
        requirements: what to install.

    Returns:
        The commands to run in order.
    """
    base = [str(python), *PIP_ARGS, *cache]
    names = {requirement_name(line) for line in requirements}
    if not index_url or "torch" not in names:
        return [[*base, *requirements]]
    pins = [line for line in requirements if requirement_name(line) in TORCH_PINS]
    if "torchvision" not in names:
        pins.append(TORCH_PINS["torchvision"])
    rest = [line for line in requirements if requirement_name(line) not in TORCH_PINS]
    commands = [[*base, "--index-url", index_url, *pins]]
    if rest:
        commands.append([*base, *rest])
    return commands


def run_pip_commands(
    commands: Sequence[Sequence[str]], context: JobContext, steps: int, run: Callable[..., PipRun]
) -> PipRun:
    """Run the commands in order and stop at the first that is cancelled, times out or fails.

    Args:
        commands: what ``pip_commands`` gives.
        context: the job context.
        steps: the steps the progress counts first.
        run: ``follow_pip`` (given by the caller so its tests can stand in for it).

    Returns:
        How the last command that ran ended.

    Raises:
        OSError: if pip does not start.
    """
    ran: PipRun | None = None
    for command in commands:
        ran = run(command, context, steps)
        if ran.cancelled or ran.timed_out or ran.code != 0:
            break
        steps = ran.total
    if ran is None:
        raise ValueError("no pip command")
    return ran


def run_install(
    python: Path,
    devices: DeviceProbe,
    family: NeedsExtra,
    requirements: Sequence[str],
    context: JobContext,
    cache_dir: Path | None = None,
    index_url: str | None = None,
    state_dir: Path | None = None,
) -> JsonObject:
    """Run the job: ``pip install`` in the ML Python, then the probe again.

    Args:
        python: the ML Python.
        devices: the device probe (asked again at the end, also after a cancel or a failure).
        family: what the extra is for: a family, or a standalone extra (``extras.STANDALONE_EXTRAS``).
        requirements: what to install.
        context: the job context (progress and cancel).
        cache_dir: the pip cache folder of the application; None leaves pip its default.
        index_url: the torch index (``pip_commands``); None reads the default index only.
        state_dir: the folder of the managed environment, whose state records the extra once installed; None
            for any other ML Python.

    Returns:
        ``{extra, cancelled, installed}``; ``installed`` is true when the probe finds every module of the
        family.

    Raises:
        ExtraInstallFailed: if pip does not start, fails or runs too long, or the modules are still missing
            afterwards. The reason is fixed text; the detail goes to the log.
    """
    cache = ["--cache-dir", str(cache_dir)] if cache_dir is not None else []
    commands = pip_commands(python, cache, index_url, requirements)
    run_pip = partial(follow_pip, marker=marker_path(cache_dir.parent.parent) if cache_dir else None)
    try:
        ran = run_pip_commands(commands, context, len(requirements) + 1, run_pip)
    except OSError as error:
        LOGGER.error("could not start pip for the extra %s: %s", family.extra, error)
        raise ExtraInstallFailed(family.extra, "pip did not start") from error
    cancelled, timed_out, code, total = ran.cancelled, ran.timed_out, ran.code, ran.total
    if cancelled:
        devices.get(refresh=True)
        return {"extra": family.extra, "cancelled": True, "installed": False}
    if timed_out or code != 0:
        LOGGER.error("installing the extra %s failed (%s): %s", family.extra, code, mask_secrets(ran.tail))
        devices.get(refresh=True)
        cause = "timeout" if timed_out else failure_cause(ran.tail.splitlines())
        raise ExtraInstallFailed(
            family.extra, "pip timed out" if timed_out else f"pip exited with {code}", cause
        )
    if state_dir is not None:
        record_extra(state_dir, family.extra)
    probe = devices.get(refresh=True)
    still = probe.missing(family.requires)
    if still:
        raise ExtraInstallFailed(family.extra, "still missing " + ", ".join(still))
    context.progress(total, total, "steps")
    return {"extra": family.extra, "cancelled": False, "installed": True}


def submit_install(scheduler: Scheduler, devices: DeviceProbe, family: NeedsExtra, consent: bool) -> Job:
    """Queue the installation of the extra of a family on the ``cpu`` lane.

    Args:
        scheduler: the job queue.
        devices: the device probe of the ML Python.
        family: the family to make usable, or a standalone extra no family names (the map layout).
        consent: whether the person agreed to what is installed.

    Returns:
        The queued job, or the one already waiting or running for the same extra.

    Raises:
        InstallConsentRequired: if ``consent`` is false.
        MlPythonUnavailable: if the ML Python does not answer.
        ExtraInstallUnavailable: if the application does not list requirements for the extra.
        MlEnvDamaged: if the ML Python is the managed environment and it lost its pip.
        MlEnvExternal: if the ML Python is not the managed environment nor a venv with pip.
    """
    if not consent:
        raise InstallConsentRequired(family.extra, str(family.licence.get("code", "")))
    probe = devices.get()
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    requirements = extra_requirements(family.extra) if family.extra else []
    if not requirements:
        raise ExtraInstallUnavailable(family.extra)
    root = scheduler.workspace.root
    target = install_target(devices.python, root)
    run = partial(
        run_install,
        target.python,
        devices,
        family,
        requirements,
        cache_dir=root.joinpath(*CACHE_FOLDER),
        index_url=target.index_url,
        state_dir=env_dir(root) if target.managed else None,
    )
    return scheduler.submit_exclusive(INSTALL, run, {"extra": family.extra}, lane=CPU)
