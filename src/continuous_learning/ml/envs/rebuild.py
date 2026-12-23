"""Rebuild or delete the managed ML environment, as jobs (``ml_env_rebuild`` and ``ml_env_delete``).

**Rebuild** deletes ``<home>/envs/ml``, makes the venv again from the Python of the server, chooses the
torch index for the device again and installs in one ``pip install`` the extras its ``state.json`` recorded. A
cancel or a failure leaves the new venv with the extras recorded only once they are installed.

**Delete** removes ``<home>/envs/ml`` and the ML Python is the Python of the server again; trained versions,
labels and images are never touched. Both delete only that folder (``ml/envs/files.py``: resolved inside
the home, never a symbolic link or a junction), stop its idle processes first and are refused when
``CONTINUOUS_LEARNING_ML_PYTHON`` names another environment (``ml_env_external``), without consent
(``ml_env_rebuild_consent_required``, ``ml_env_delete_consent_required``) and while any machine-learning
job is waiting or running (``ml_env_busy``).
The device probe runs again at the end.
"""

import logging
import platform
import sys
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_install import (
    ExtraInstallFailed,
    MlEnvConsentRequired,
    MlEnvCreateFailed,
    MlEnvExternal,
)
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.extras import extra_requirements
from continuous_learning.ml.catalog.install import (
    CACHE_FOLDER,
    failure_cause,
    follow_pip,
    pip_commands,
    run_pip_commands,
)
from continuous_learning.ml.catalog.pip_orphans import marker_path
from continuous_learning.ml.core.runner import mask_secrets
from continuous_learning.ml.envs.devices import CPU, DeviceProbe
from continuous_learning.ml.envs.envs import (
    EnvState,
    can_receive_packages,
    choose_index,
    index_url,
    make_venv,
    read_state,
    venv_python,
    write_state,
)
from continuous_learning.ml.envs.files import remove_env_dir, safe_env_dir

LOGGER = logging.getLogger(__name__)

REBUILD = "ml_env_rebuild"
DELETE = "ml_env_delete"


def reinstall(python: Path, root: Path, state: EnvState, context: JobContext) -> bool:
    """Install again, in one pip command, the extras a state records.

    Args:
        python: the Python of the new environment.
        root: the home of the application (its pip cache).
        state: the extras and the torch index.
        context: the job context (progress and cancel).

    Returns:
        True when the job was cancelled.

    Raises:
        ExtraInstallFailed: if pip does not start, fails or runs too long, with the general cause when it is
            known (no connection, no git, no disk space, too long); the detail goes to the log.
    """
    requirements = list(dict.fromkeys(line for extra in state.extras for line in extra_requirements(extra)))
    if not requirements:
        return False
    url = index_url(state.torch_index)
    cache = ["--cache-dir", str(root.joinpath(*CACHE_FOLDER))]
    commands = pip_commands(python, cache, url, requirements)
    extras = ", ".join(state.extras)
    try:
        ran = run_pip_commands(
            commands, context, len(requirements) + 1, partial(follow_pip, marker=marker_path(root))
        )
    except OSError as error:
        LOGGER.error("could not start pip to install the extras again: %s", error)
        raise ExtraInstallFailed(extras, "pip did not start") from error
    if ran.cancelled:
        return True
    if ran.timed_out or ran.code != 0:
        LOGGER.error("installing the extras again failed (%s): %s", ran.code, mask_secrets(ran.tail))
        cause = "timeout" if ran.timed_out else failure_cause(ran.tail.splitlines())
        reason = "pip timed out" if ran.timed_out else f"pip exited with {ran.code}"
        raise ExtraInstallFailed(extras, reason, cause)
    return False


def run_rebuild(root: Path, server: Path, devices: DeviceProbe, context: JobContext) -> JsonObject:
    """Run the job: delete the environment, make it again and install its extras again.

    Args:
        root: the home of the application.
        server: the Python of the server (the venv is made from it).
        devices: the device probe; it chooses the torch index, then runs in the new Python.
        context: the job context (progress and cancel).

    Returns:
        ``{cancelled, extras, torch_index}``.

    Raises:
        MlEnvExternal: if the folder is not safe to delete.
        MlEnvCreateFailed: if the folder could not be deleted or the venv could not be made.
        ExtraInstallFailed: if the extras could not be installed again.
    """
    folder = safe_env_dir(root)
    old = read_state(folder)
    wanted = tuple(sorted({*old.extras, *old.pending}))
    state = EnvState(wanted, choose_index(devices.get(), platform.system()))
    python = venv_python(folder)
    try:
        remove_env_dir(folder)
    except OSError as error:
        LOGGER.error("could not delete the ML environment: %s", error)
        devices.get(refresh=True)
        raise MlEnvCreateFailed from error
    try:
        folder.parent.mkdir(parents=True, exist_ok=True)
        make_venv(server, folder)
        if not can_receive_packages(python):
            LOGGER.error("the rebuilt ML environment has no Python or no pip")
            raise MlEnvCreateFailed
    except MlEnvCreateFailed:
        devices.use(server)
        devices.get(refresh=True)
        raise
    write_state(folder, EnvState((), state.torch_index, wanted))  # a failure keeps them for the next rebuild
    devices.use(python)
    try:
        cancelled = reinstall(python, root, state, context)
    finally:
        devices.get(refresh=True)
    if not cancelled:
        write_state(folder, state)
    extras = [] if cancelled else list(state.extras)
    return {"cancelled": cancelled, "extras": extras, "torch_index": state.torch_index}


def run_delete(root: Path, server: Path, devices: DeviceProbe, context: JobContext) -> JsonObject:
    """Run the job: delete the environment and use the Python of the server again.

    Args:
        root: the home of the application.
        server: the Python of the server.
        devices: the device probe (it runs again in the Python of the server).
        context: the job context (progress).

    Returns:
        ``{deleted}``; false when there was no environment.

    Raises:
        MlEnvExternal: if the folder is not safe to delete.
        MlEnvCreateFailed: if a file could not be deleted; the detail goes to the log.
    """
    context.progress(0, 1, "steps")
    folder = safe_env_dir(root)
    existed = folder.exists()
    devices.use(server)
    try:
        remove_env_dir(folder)
    except OSError as error:
        LOGGER.error("could not delete the ML environment: %s", error)
        raise MlEnvCreateFailed from error
    finally:
        devices.get(refresh=True)
    context.progress(1, 1, "steps")
    return {"deleted": existed}


def submit_change(
    scheduler: Scheduler, devices: DeviceProbe, setting: Path | None, consent: bool, kind: str
) -> Job:
    """Queue the rebuild or the deletion of the managed environment on the ``cpu`` lane.

    Args:
        scheduler: the job queue.
        devices: the device probe.
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        consent: whether the person agreed.
        kind: ``ml_env_rebuild`` or ``ml_env_delete``.

    Returns:
        The queued job, or the one of the same kind already waiting or running.

    Raises:
        MlEnvConsentRequired: if ``consent`` is false.
        MlEnvExternal: if the setting names another ML Python, or the folder is not safe to delete.
        MlEnvBusy: if any machine-learning job is waiting or running.
    """
    if setting is not None:
        raise MlEnvExternal
    if not consent:
        raise MlEnvConsentRequired("rebuild" if kind == REBUILD else "delete")
    root = scheduler.workspace.root
    safe_env_dir(root)
    action = run_rebuild if kind == REBUILD else run_delete
    run = partial(action, root, Path(sys.executable), devices)
    return scheduler.submit_exclusive(kind, run, {}, lane=CPU)
