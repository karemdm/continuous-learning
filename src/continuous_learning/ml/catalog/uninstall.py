"""Remove an extra from the managed ML environment, as a job (``ml_uninstall_extra``).

Only the managed environment (``ml/envs/envs.py``) loses packages: an external environment or the Python of
the server is refused with ``ml_env_external`` and nothing runs. The extra must be one the environment
recorded in its ``state.json`` and must have a package of its own: one whose packages all serve other recorded
extras would remove nothing, so it is refused too. Its **exclusive** packages are removed
(``removable_packages`` of ``ml/catalog/extras.py``): never torch while another extra still needs it, never a
core package nor the application itself. So are the dependencies those packages brought and that no package
staying needs (``ml/envs/orphans.py`` reads them in the environment), so the space comes back.

Nothing of the projects is touched: labels, images and trained versions stay. A version whose family needs
the removed extra shows "needs reinstall" and cannot suggest (``family_not_installed``) until the extra is
installed again. Before queuing, the request without ``consent`` is refused with
``uninstall_consent_required`` and says how many versions use a family of the extra and in which projects;
when the current version of a type is one of them the request also needs ``force`` (``extra_in_use``), the
reinforced consent.

The job stops the idle processes of the environment first (a loaded ``.pyd`` cannot be deleted on Windows),
runs ``pip uninstall`` and tries again once the processes are stopped when pip fails. It is refused
(``ml_env_busy``) while any machine-learning job is waiting or running, and asks the device probe again at the
end, after a cancel or a failure too.
"""

import json
import logging
import subprocess
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_install import (
    ExtraInUse,
    ExtraUninstallFailed,
    MlEnvExternal,
    UninstallConsentRequired,
)
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.extras import EXTRA_REQUIREMENTS, kept_packages, removable_packages
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.install import follow_pip
from continuous_learning.ml.core.runner import CREATION_FLAGS, mask_secrets
from continuous_learning.ml.envs.devices import CPU, DeviceProbe
from continuous_learning.ml.envs.envs import env_dir, forget_extra, managed_python, read_state, same_python
from continuous_learning.ml.envs.files import safe_env_dir, stop_env_processes
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.ml.versions.versions import read_current
from continuous_learning.projects.projects import Projects

LOGGER = logging.getLogger(__name__)

UNINSTALL = "ml_uninstall_extra"
ATTEMPTS = 2  # pip runs again once the processes of the environment are stopped
RETRY_WAIT = 1.0  # seconds between two tries
UNINSTALL_TIMEOUT = 900.0  # seconds pip may run
ORPHANS_SCRIPT = Path(__file__).resolve().parent.parent / "envs" / "orphans.py"
ORPHANS_TIMEOUT = 120.0  # seconds the search for the dependencies may take
PIP_UNINSTALL: tuple[str, ...] = (
    "-m",
    "pip",
    "uninstall",
    "--yes",
    "--disable-pip-version-check",
    "--no-input",
)


@dataclass(frozen=True)
class ExtraImpact:
    """What stops working when an extra is removed.

    Attributes:
        versions: how many versions use a family of the extra.
        current: how many of them are the current version of their type.
        projects: the names of the projects of those versions, sorted.
    """

    versions: int = 0
    current: int = 0
    projects: tuple[str, ...] = ()


def extra_impact(projects: Projects, families: Families, extra: str) -> ExtraImpact:
    """Count the versions of every project whose family needs an extra.

    Args:
        projects: the projects of the workspace.
        families: the family catalogue.
        extra: the extra (``sam``).

    Returns:
        The versions, the current ones among them and the projects they belong to; a damaged project or file
        is left out.
    """
    users = {family.id for family in families.select() if family.extra == extra}
    versions = current = 0
    names: set[str] = set()
    for project in projects.list_projects():
        folder = projects.path_of(project.id)
        for annotation_type in project.types:
            cards = [card for card in list_cards(folder, annotation_type) if card.get("family") in users]
            if not cards:
                continue
            try:
                chosen = read_current(folder, annotation_type)
            except DamagedFile:
                chosen = None
            versions += len(cards)
            current += sum(1 for card in cards if card.get("number") == chosen)
            names.add(project.name)
    return ExtraImpact(versions, current, tuple(sorted(names, key=str.casefold)))


def with_dependencies(python: Path, names: Sequence[str], keep: Iterable[str]) -> list[str]:
    """Add the dependencies only the packages needed, so removing an extra frees what it brought.

    Args:
        python: the Python of the environment (it reads the metadata of what is installed).
        names: the packages of the extra.
        keep: the packages that stay (core, the application, the other extras).

    Returns:
        The packages to remove; just ``names`` when the search does not answer, so a failure never blocks
        the removal.
    """
    command = [str(python), "-I", str(ORPHANS_SCRIPT), ",".join(sorted(keep)), *names]
    try:
        done = subprocess.run(
            command, capture_output=True, timeout=ORPHANS_TIMEOUT, check=False, creationflags=CREATION_FLAGS
        )
        found = json.loads(done.stdout.decode("utf-8", errors="replace"))
        if done.returncode == 0 and isinstance(found, list) and all(isinstance(item, str) for item in found):
            return list(found)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        LOGGER.warning("could not look for the dependencies of the extra: %s", error)
    return list(names)


def uninstall_packages(python: Path, folder: Path, names: Sequence[str], context: JobContext) -> bool:
    """Run ``pip uninstall`` in the environment, stopping its processes first and trying again once.

    Args:
        python: the Python of the environment.
        folder: the resolved folder of the environment.
        names: the packages to remove.
        context: the job context (progress and cancel).

    Returns:
        True when the job was cancelled.

    Raises:
        OSError: if pip does not start.
        ExtraUninstallFailed: if pip still fails after the last try; what it printed goes to the log.
    """
    command = [str(python), *PIP_UNINSTALL, *names]
    for attempt in range(1, ATTEMPTS + 1):
        stop_env_processes(folder)
        ran = follow_pip(command, context, 1, UNINSTALL_TIMEOUT, phase=None)
        if ran.cancelled:
            return True
        if ran.code == 0 and not ran.timed_out:
            return False
        tail = mask_secrets(ran.tail)
        LOGGER.warning("removing packages, try %d, failed (%s): %s", attempt, ran.code, tail)
        if attempt < ATTEMPTS:
            time.sleep(RETRY_WAIT)
    raise ExtraUninstallFailed("")


def run_uninstall(root: Path, devices: DeviceProbe, extra: str, context: JobContext) -> JsonObject:
    """Run the job: remove the packages of the extra and the dependencies only they needed, then forget it.

    Args:
        root: the home of the application.
        devices: the device probe (asked again at the end, also after a cancel or a failure).
        extra: the extra to remove.
        context: the job context (progress and cancel).

    Returns:
        ``{extra, cancelled, removed}``; ``removed`` counts the packages pip was asked to remove: those of
        the extra and the dependencies only they needed.

    Raises:
        ExtraUninstallFailed: if pip does not start or still fails; the detail goes to the log.
        MlEnvExternal: if the environment is no longer the managed one, or its folder is not safe.
    """
    python = managed_python(root)
    if python is None:
        raise MlEnvExternal
    folder = safe_env_dir(root)
    recorded = read_state(folder).extras
    names = removable_packages(extra, recorded)
    if names:
        names = with_dependencies(python, names, kept_packages(extra, recorded))
    try:
        cancelled = uninstall_packages(python, folder, names, context) if names else False
    except OSError as error:
        LOGGER.error("could not start pip to remove the extra %s: %s", extra, error)
        devices.get(refresh=True)
        raise ExtraUninstallFailed(extra) from error
    except ExtraUninstallFailed as error:
        devices.get(refresh=True)
        raise ExtraUninstallFailed(extra) from error
    if cancelled:
        devices.get(refresh=True)
        return {"extra": extra, "cancelled": True, "removed": 0}
    forget_extra(folder, extra)
    devices.get(refresh=True)
    context.progress(1, 1, "steps")
    return {"extra": extra, "cancelled": False, "removed": len(names)}


def check_uninstall(root: Path, setting: Path | None, python: Path, extra: str) -> None:
    """Refuse an extra the application cannot remove.

    Args:
        root: the home of the application.
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        python: the ML Python in use.
        extra: the extra asked for.

    Raises:
        InvalidRequest: if the application does not know the extra, the managed environment did not record
            it, or every package of it serves another recorded extra (its removal would remove nothing).
        MlEnvExternal: if the ML Python is not the managed environment.
    """
    if extra not in EXTRA_REQUIREMENTS:
        raise InvalidRequest("extra")
    managed = managed_python(root)
    if setting is not None or managed is None or not same_python(managed, python):
        raise MlEnvExternal
    recorded = read_state(env_dir(root)).extras
    if extra not in recorded or not removable_packages(extra, recorded):
        raise InvalidRequest("extra")


def submit_uninstall(
    scheduler: Scheduler,
    devices: DeviceProbe,
    impact: ExtraImpact,
    setting: Path | None,
    extra: str,
    consent: bool,
    force: bool,
) -> Job:
    """Queue the removal of an extra on the ``cpu`` lane.

    Args:
        scheduler: the job queue.
        devices: the device probe of the ML Python.
        impact: what stops working (``extra_impact``).
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        extra: the extra, an id of the table of ``ml/catalog/extras.py``.
        consent: whether the person agreed to the removal.
        force: whether the person also agreed while a current version uses the extra.

    Returns:
        The queued job, or the one already waiting or running for the same extra.

    Raises:
        InvalidRequest: if the extra is unknown or not recorded in the managed environment.
        MlEnvExternal: if the ML Python is not the managed environment.
        UninstallConsentRequired: if ``consent`` is false (with what stops working).
        ExtraInUse: if a current version uses the extra and ``force`` is false.
        MlEnvBusy: if any machine-learning job is waiting or running.
    """
    root = scheduler.workspace.root
    check_uninstall(root, setting, devices.python, extra)
    if not consent:
        raise UninstallConsentRequired(extra, impact.versions, impact.current, impact.projects)
    if impact.current and not force:
        raise ExtraInUse(extra, impact.versions, impact.current, impact.projects)
    run = partial(run_uninstall, root, devices, extra)
    return scheduler.submit_exclusive(UNINSTALL, run, {"extra": extra}, lane=CPU)
