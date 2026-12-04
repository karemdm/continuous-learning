"""Install the packages of an extra (``sam``, ``ml``...) in the ML Python, as a job (``ml_install_extra``).

A family whose modules the ML Python lacks is ``needs_extra`` (``ml/families.py``). The person can install the
extra from the Models screen, after agreeing to what is installed: the job runs ``pip install`` with the
requirements the application declares for that extra (read from its own metadata, so what is installed is
exactly what the extra lists) with the ML Python, then asks the device probe again so the family can be chosen
without restarting the application. The job runs on the ``cpu`` lane (one heavy job at a time). It never reads
or writes anything of the workspace.

When the application cannot do it (its metadata does not list the extra, as in a source tree that was not
installed) the request is refused with ``extra_install_unavailable`` and the interface shows the command to
run by hand, ``python -m pip install ".[<extra>]"`` in the folder of the application, with the Python of the
ML environment. A failed installation is ``extra_install_failed`` without the text pip printed (it can hold
paths); that text goes to the log.
"""

import logging
import re
import subprocess
from collections import deque
from collections.abc import Sequence
from functools import partial
from importlib import metadata
from pathlib import Path

from continuous_learning.core.errors import (
    ExtraInstallFailed,
    ExtraInstallUnavailable,
    InstallConsentRequired,
    MlPythonUnavailable,
)
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.devices import CPU, DeviceProbe
from continuous_learning.ml.families import Family

LOGGER = logging.getLogger(__name__)

INSTALL = "ml_install_extra"
DISTRIBUTION = "continuous-learning"
TAIL_LINES = 40  # the last lines pip printed, kept for the log
COLLECTING = "Collecting "
PIP_ARGS: tuple[str, ...] = ("-m", "pip", "install", "--disable-pip-version-check", "--progress-bar", "off")
_EXTRA_CLAUSE = re.compile(r"""extra\s*==\s*['"]([^'"]+)['"]""")


def install_command(extra: str) -> str:
    """Give the command that installs an extra by hand.

    Args:
        extra: the extra (``sam``).

    Returns:
        The command to run in the folder of the application with the Python of the ML environment.
    """
    return f'python -m pip install ".[{extra}]"'


def extra_requirements(extra: str, distribution: str = DISTRIBUTION) -> list[str]:
    """Read the requirements an extra lists in the metadata of the installed application.

    Args:
        extra: the extra.
        distribution: the name of the installed distribution.

    Returns:
        The requirement lines for pip, without the ``extra == ...`` condition (another condition, such as a
        Python version, stays); empty when the application is not installed or the extra lists nothing.
    """
    try:
        lines = metadata.requires(distribution) or []
    except metadata.PackageNotFoundError:
        return []
    found: list[str] = []
    for line in lines:
        requirement, _, marker = line.partition(";")
        if extra not in _EXTRA_CLAUSE.findall(marker):
            continue
        rest = _EXTRA_CLAUSE.sub("", marker)
        rest = re.sub(r"^[\s()]*(and\s+)?|(\s+and)?[\s()]*$", "", rest).strip()
        found.append(f"{requirement.strip()} ; {rest}" if rest else requirement.strip())
    return found


def can_install(family: Family) -> bool:
    """Tell whether the application can install the extra of a family itself.

    Args:
        family: the family.

    Returns:
        True when the family names an extra and the application knows its requirements.
    """
    return bool(family.extra) and bool(extra_requirements(family.extra))


def run_install(
    python: Path,
    devices: DeviceProbe,
    family: Family,
    requirements: Sequence[str],
    context: JobContext,
) -> JsonObject:
    """Run the job: ``pip install`` in the ML Python, then the probe again.

    Args:
        python: the ML Python.
        devices: the device probe (asked again at the end).
        family: the family the extra is for.
        requirements: what to install.
        context: the job context (progress and cancel).

    Returns:
        ``{extra, cancelled, installed}``; ``installed`` is true when the probe finds every module of the
        family.

    Raises:
        ExtraInstallFailed: if pip fails or the modules are still missing afterwards.
    """
    command = [str(python), *PIP_ARGS, *requirements]
    tail: deque[str] = deque(maxlen=TAIL_LINES)
    total = len(requirements) + 1
    done = 0
    context.progress(0, total, "steps")
    try:
        process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
        )
    except OSError as error:
        raise ExtraInstallFailed(family.extra, str(error)) from error
    cancelled = False
    for line in process.stdout or ():
        tail.append(line.rstrip())
        if line.startswith(COLLECTING):
            done += 1
            total = max(total, done + 1)
            context.progress(done, total, "steps")
        if context.cancelled():
            cancelled = True
            process.terminate()
            break
    code = process.wait()
    if cancelled:
        return {"extra": family.extra, "cancelled": True, "installed": False}
    if code != 0:
        LOGGER.error("installing the extra %s failed (%s): %s", family.extra, code, "\n".join(tail))
        raise ExtraInstallFailed(family.extra, f"pip exited with {code}")
    probe = devices.get(refresh=True)
    still = probe.missing(family.requires)
    if still:
        raise ExtraInstallFailed(family.extra, "still missing " + ", ".join(still))
    context.progress(total, total, "steps")
    return {"extra": family.extra, "cancelled": False, "installed": True}


def submit_install(scheduler: Scheduler, devices: DeviceProbe, family: Family, consent: bool) -> Job:
    """Queue the installation of the extra of a family on the ``cpu`` lane.

    Args:
        scheduler: the job queue.
        devices: the device probe of the ML Python.
        family: the family to make usable.
        consent: whether the person agreed to what is installed.

    Returns:
        The queued job, or the one already waiting or running for the same extra.

    Raises:
        InstallConsentRequired: if ``consent`` is false.
        MlPythonUnavailable: if the ML Python does not answer.
        ExtraInstallUnavailable: if the application cannot install the extra itself.
    """
    if not consent:
        raise InstallConsentRequired(family.extra, str(family.licence.get("code", "")))
    probe = devices.get()
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    requirements = extra_requirements(family.extra) if family.extra else []
    if not requirements:
        raise ExtraInstallUnavailable(family.extra)
    params = {"extra": family.extra}
    active = scheduler.find_active(INSTALL, None, params)
    if active is not None:
        return active
    run = partial(run_install, devices.python, devices, family, requirements)
    return scheduler.submit(INSTALL, run, None, params, lane=CPU)
