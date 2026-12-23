"""The ML environment the application manages: a venv under its home that receives the extras.

The **managed environment** is ``<home>/envs/ml/``, a venv the job ``ml_env_create`` makes with
``python -m venv`` from the Python of the server. Its ``state.json`` records the extras the application
installed in it and the torch index chosen for the device when it was made (``cpu``, ``cu126`` or ``pypi``).

The ML Python is, in this order: the setting ``CONTINUOUS_LEARNING_ML_PYTHON`` (an **external** environment),
else the managed environment when it exists, else the Python of the server. The application installs extras
only in a venv that has pip; an external environment that is not one is refused with ``ml_env_external`` and
the interface shows the command to run by hand. Nothing here ever uninstalls from an external environment.

A managed environment that lost its pip (files deleted under it) is **damaged**: an installation is refused
with ``ml_env_damaged``, whose text points to Rebuild, and making the environment makes it again.

The torch index comes from the device probe of the Python in use when the environment is made: a CUDA device
gives the CUDA index of PyTorch, Linux without a GPU the CPU index, and Windows without a GPU and macOS the
default index (PyPI). A Python without torch cannot see a GPU, so then the NVIDIA driver is asked
(``nvidia-smi -L`` answering with a GPU) and a GPU found there chooses the CUDA index too. When the probe did
not answer, or nothing found a GPU, the CPU choice is taken.

Workers get ``TORCH_HOME``, ``HF_HOME`` and ``HF_HUB_CACHE`` under ``<home>/cache/`` (``ml/core/runner.py``),
so a library that downloads on its own never writes to the person's global caches.
"""

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from continuous_learning.core.errors_install import (
    InstallConsentRequired,
    MlEnvCreateFailed,
    MlEnvDamaged,
    MlEnvExternal,
)
from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import FORMAT_VERSION, JsonObject, read_json, read_text, write_json
from continuous_learning.ml.catalog.extras import removable_packages
from continuous_learning.ml.core.runner import CREATION_FLAGS
from continuous_learning.ml.envs.devices import CPU, CUDA, DeviceProbe, Probe

LOGGER = logging.getLogger(__name__)

CREATE = "ml_env_create"
ENV_FOLDER = ("envs", "ml")  # under the home of the application
STATE_FILE = "state.json"
STATE_VERSION = 1
VENV_MARKER = "pyvenv.cfg"
CREATE_TIMEOUT = 600.0  # seconds ``python -m venv`` may take (it runs ensurepip)
MANAGED = "managed"
EXTERNAL = "external"
SERVER = "server"
PYPI = "pypi"
CPU_INDEX = "cpu"
CUDA_INDEX = "cu126"
NVIDIA_SMI = "nvidia-smi"
NVIDIA_TIMEOUT = 15.0  # seconds ``nvidia-smi -L`` may take
TORCH_INDEXES: dict[str, str] = {
    CPU_INDEX: "https://download.pytorch.org/whl/cpu",
    CUDA_INDEX: "https://download.pytorch.org/whl/cu126",
}


@dataclass(frozen=True)
class EnvState:
    """What ``state.json`` of the managed environment records.

    Attributes:
        extras: the extras the application installed, sorted.
        torch_index: the torch index chosen when it was made (``cpu``, ``cu126`` or ``pypi``).
        pending: the extras a rebuild has not installed again yet (it failed or was cancelled); the next
            rebuild installs them, and installing one of them by itself takes it off the list.
    """

    extras: tuple[str, ...] = ()
    torch_index: str = CPU_INDEX
    pending: tuple[str, ...] = ()


@dataclass(frozen=True)
class InstallTarget:
    """Where an extra is installed.

    Attributes:
        python: the Python that runs pip.
        managed: whether it is the managed environment (its state then records the extra).
        index_url: the extra index for torch, or None for the default index.
        extras: the extras the application already installed there (managed only).
    """

    python: Path
    managed: bool
    index_url: str | None = None
    extras: tuple[str, ...] = ()


def env_dir(root: Path) -> Path:
    """Give the folder of the managed environment.

    Args:
        root: the home of the application (the workspace).

    Returns:
        ``<home>/envs/ml``.
    """
    return root.joinpath(*ENV_FOLDER)


def venv_python(folder: Path, system: str | None = None) -> Path:
    """Give the Python of a venv.

    Args:
        folder: the folder of the venv.
        system: the system name (``Windows``, ``Linux``, ``Darwin``); None reads the current one.

    Returns:
        ``Scripts/python.exe`` on Windows, ``bin/python`` elsewhere.
    """
    if (system or platform.system()) == "Windows":
        return folder / "Scripts" / "python.exe"
    return folder / "bin" / "python"


def managed_python(root: Path) -> Path | None:
    """Give the Python of the managed environment when it exists.

    Args:
        root: the home of the application.

    Returns:
        Its path, or None when the environment was not made.
    """
    python = venv_python(env_dir(root))
    return python if python.is_file() else None


def resolve_ml_python(setting: Path | None, root: Path, server: Path) -> Path:
    """Choose the ML Python.

    Args:
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        root: the home of the application.
        server: the Python of the server.

    Returns:
        The setting, else the managed environment when it exists, else the Python of the server.
    """
    if setting is not None:
        return setting
    return managed_python(root) or server


def same_python(first: Path, second: Path) -> bool:
    """Tell whether two paths name the same interpreter, whatever their spelling.

    Args:
        first: a path (it may be relative, a Windows short name or go through a link).
        second: another path.

    Returns:
        True when both name the same file on disk; when one of them cannot be read, whether their resolved
        forms are equal.
    """
    try:
        return os.path.samefile(first, second)
    except OSError:
        return first.resolve() == second.resolve()


def env_kind(python: Path, setting: Path | None, root: Path) -> str:
    """Tell which kind of environment the ML Python is.

    Args:
        python: the ML Python in use.
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        root: the home of the application.

    Returns:
        ``external`` when the setting names it, ``managed`` for the environment of the application, else
        ``server``.
    """
    if setting is not None:
        return EXTERNAL
    managed = managed_python(root)
    return MANAGED if managed is not None and same_python(managed, python) else SERVER


def venv_root(python: Path) -> Path | None:
    """Find the venv a Python belongs to.

    Args:
        python: the interpreter (``<venv>/Scripts/python.exe`` or ``<venv>/bin/python``).

    Returns:
        The folder that holds ``pyvenv.cfg``, or None when the Python is not in a venv.
    """
    folder = python.parent.parent
    return folder if (folder / VENV_MARKER).is_file() else None


def has_pip(folder: Path) -> bool:
    """Tell whether a venv has pip, without running it.

    Args:
        folder: the folder of the venv.

    Returns:
        True when ``site-packages/pip`` is there (``Lib`` on Windows, ``lib/pythonX.Y`` elsewhere).
    """
    candidates = [folder / "Lib" / "site-packages", *(folder / "lib").glob("python*/site-packages")]
    return any((place / "pip" / "__init__.py").is_file() for place in candidates)


def can_receive_packages(python: Path) -> bool:
    """Tell whether the application may install packages with a Python.

    Args:
        python: the interpreter.

    Returns:
        True when it belongs to a venv that has pip; a system Python never receives packages.
    """
    folder = venv_root(python)
    return folder is not None and has_pip(folder)


def torch_index(system: str, kinds: Collection[str]) -> str:
    """Choose the torch index for the devices the probe found.

    Args:
        system: the system name (``Windows``, ``Linux``, ``Darwin``).
        kinds: the device kinds found (``cuda``, ``mps``, ``cpu``).

    Returns:
        ``cu126`` with a CUDA device, ``pypi`` on Windows and macOS without one, else ``cpu``.
    """
    if CUDA in kinds:
        return CUDA_INDEX
    if system in ("Windows", "Darwin"):
        return PYPI
    return CPU_INDEX


def nvidia_gpu() -> bool:
    """Ask the NVIDIA driver whether the machine has a GPU, without torch.

    Returns:
        True when ``nvidia-smi -L`` is found, answers in time and lists a GPU; False on any doubt.
    """
    command = shutil.which(NVIDIA_SMI)
    if command is None:
        return False
    try:
        completed = subprocess.run(
            [command, "-L"],
            capture_output=True,
            timeout=NVIDIA_TIMEOUT,
            check=False,
            stdin=subprocess.DEVNULL,
            creationflags=CREATION_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        LOGGER.info("the NVIDIA driver did not answer: %s", error)
        return False
    lines = completed.stdout.decode("utf-8", errors="replace").splitlines()
    return completed.returncode == 0 and any(line.startswith("GPU ") for line in lines)


def choose_index(probe: Probe, system: str) -> str:
    """Choose the torch index for a new environment.

    Args:
        probe: the answer of the ML Python in use.
        system: the system name (``Windows``, ``Linux``, ``Darwin``).

    Returns:
        The index ``torch_index`` gives for the devices found; a Python that answered without torch also
        counts a GPU the NVIDIA driver lists. A probe that failed counts the CPU only.
    """
    if not probe.ok:
        return torch_index(system, {CPU})
    kinds = {device.kind for device in probe.devices}
    if CUDA not in kinds and probe.torch is None and nvidia_gpu():
        kinds.add(CUDA)
    return torch_index(system, kinds)


def index_url(index: str) -> str | None:
    """Give the address of a torch index.

    Args:
        index: ``cpu``, ``cu126`` or ``pypi``.

    Returns:
        The extra index pip gets, or None for the default index (``pypi`` or an unknown value).
    """
    return TORCH_INDEXES.get(index)


def read_state(folder: Path) -> EnvState:
    """Read ``state.json`` of the managed environment.

    A file written before it carried a ``format_version`` is read without a warning and rewritten once in
    the current format.

    Args:
        folder: the folder of the environment.

    Returns:
        The state; an empty one when the file is missing or damaged.
    """
    path = folder / STATE_FILE
    data = legacy_state(path)
    legacy = FORMAT_VERSION not in data and ("extras" in data or "torch_index" in data)
    if not legacy:
        try:
            data = read_json(path, STATE_VERSION)
        except (DamagedFile, UnsupportedFormatVersion):
            return EnvState()
    try:
        extras = tuple(sorted({str(item) for item in data.get("extras", [])}))
        pending = tuple(sorted({str(item) for item in data.get("pending", [])}))
        state = EnvState(extras=extras, torch_index=str(data.get("torch_index", CPU_INDEX)), pending=pending)
    except (AttributeError, TypeError):
        return EnvState()
    if legacy:
        try:
            write_state(folder, state)
        except OSError:
            LOGGER.debug("state.json could not be rewritten: %s", path)
    return state


def legacy_state(path: Path) -> JsonObject:
    """Read a ``state.json`` written before it carried a ``format_version``.

    Args:
        path: the file.

    Returns:
        Its content; empty when the file is missing, damaged or not an object.
    """
    try:
        data = json.loads(read_text(path))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def write_state(folder: Path, state: EnvState) -> None:
    """Write ``state.json`` of the managed environment (atomically).

    Args:
        folder: the folder of the environment.
        state: what to record.
    """
    data: JsonObject = {
        FORMAT_VERSION: STATE_VERSION,
        "extras": sorted(state.extras),
        "torch_index": state.torch_index,
    }
    if state.pending:
        data["pending"] = sorted(state.pending)
    write_json(folder / STATE_FILE, data)


def record_extra(folder: Path, extra: str) -> None:
    """Add an extra to the state of the managed environment.

    Args:
        folder: the folder of the environment.
        extra: the extra just installed.
    """
    state = read_state(folder)
    pending = tuple(item for item in state.pending if item != extra)
    write_state(folder, EnvState(tuple(sorted({*state.extras, extra})), state.torch_index, pending))


def forget_extra(folder: Path, extra: str) -> None:
    """Remove an extra from the state of the managed environment.

    Args:
        folder: the folder of the environment.
        extra: the extra just removed.
    """
    state = read_state(folder)
    extras = tuple(item for item in state.extras if item != extra)
    write_state(folder, EnvState(extras, state.torch_index, state.pending))


def removable_extras(setting: Path | None, root: Path, python: Path) -> frozenset[str]:
    """Tell which extras the interface may remove.

    Args:
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        root: the home of the application.
        python: the ML Python in use.

    Returns:
        The extras the managed environment recorded when it is the ML Python and whose removal uninstalls a
        package (one whose packages all serve other recorded extras would remove nothing); none for any other
        environment.
    """
    if env_kind(python, setting, root) != MANAGED:
        return frozenset()
    recorded = read_state(env_dir(root)).extras
    return frozenset(extra for extra in recorded if removable_packages(extra, recorded))


def install_target(python: Path, root: Path) -> InstallTarget:
    """Tell where an extra is installed and with which torch index.

    Args:
        python: the ML Python in use.
        root: the home of the application.

    Returns:
        The managed environment with its index and extras when it is the ML Python, else the ML Python itself.

    Raises:
        MlEnvDamaged: if the ML Python is the managed environment and it lost its pip.
        MlEnvExternal: if the ML Python is not a venv with pip.
    """
    managed = managed_python(root)
    if managed is not None and same_python(managed, python):
        if not can_receive_packages(python):
            raise MlEnvDamaged
        state = read_state(env_dir(root))
        return InstallTarget(python, True, index_url(state.torch_index), state.extras)
    if not can_receive_packages(python):
        raise MlEnvExternal
    return InstallTarget(python, False)


def clean_environment(environ: Mapping[str, str]) -> dict[str, str]:
    """Give the environment for ``python -m venv``: the given one without ``PIP_*`` and ``PYTHON*`` variables.

    Args:
        environ: the environment of the server.

    Returns:
        A copy without the variables that change where pip or Python look for packages.
    """
    return {
        name: value
        for name, value in environ.items()
        if not name.upper().startswith(("PIP_", "PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"))
    }


def make_venv(server: Path, folder: Path) -> None:
    """Run ``python -m venv`` with the Python of the server.

    Args:
        server: the Python of the server.
        folder: the folder of the environment; a folder left without a Python is cleared first.

    Raises:
        MlEnvCreateFailed: if the command does not start, fails or runs too long; the detail goes to the log.
    """
    clear = ["--clear"] if folder.exists() else []
    command: Sequence[str] = [str(server), "-m", "venv", *clear, str(folder)]
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            timeout=CREATE_TIMEOUT,
            check=False,
            stdin=subprocess.DEVNULL,
            env=clean_environment(os.environ),
            creationflags=CREATION_FLAGS,
        )
    except (OSError, subprocess.SubprocessError) as error:
        LOGGER.error("could not make the ML environment: %s", error)
        raise MlEnvCreateFailed from error
    if completed.returncode != 0:
        tail = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()[-5:]
        LOGGER.error("making the ML environment failed (%s): %s", completed.returncode, "\n".join(tail))
        raise MlEnvCreateFailed


def run_create(root: Path, server: Path, devices: DeviceProbe, context: JobContext) -> JsonObject:
    """Run the job: make the venv, record its state and make it the ML Python.

    Args:
        root: the home of the application.
        server: the Python of the server (the venv is made from it).
        devices: the device probe; it chooses the torch index, then asks the new Python.
        context: the job context (progress and cancel).

    Returns:
        ``{created, cancelled, torch_index}``; ``created`` is false when the environment already existed whole
        (one without its Python or its pip is made again).

    Raises:
        MlEnvCreateFailed: if the venv could not be made or has no pip.
    """
    folder = env_dir(root)
    python = venv_python(folder)
    context.progress(0, 2, "steps")
    created = not can_receive_packages(python)
    if created:
        folder.parent.mkdir(parents=True, exist_ok=True)
        make_venv(server, folder)
    if context.cancelled():
        return {"created": created, "cancelled": True, "torch_index": ""}
    if not can_receive_packages(python):
        LOGGER.error("the ML environment has no Python or no pip")
        raise MlEnvCreateFailed
    context.progress(1, 2, "steps")
    state = read_state(folder)
    if created or not (folder / STATE_FILE).is_file():
        state = EnvState(state.extras, choose_index(devices.get(), platform.system()))
        write_state(folder, state)
    devices.use(python)
    devices.get(refresh=True)
    context.progress(2, 2, "steps")
    return {"created": created, "cancelled": False, "torch_index": state.torch_index}


def submit_create(scheduler: Scheduler, devices: DeviceProbe, setting: Path | None, consent: bool) -> Job:
    """Queue the making of the managed environment on the ``cpu`` lane.

    Args:
        scheduler: the job queue.
        devices: the device probe.
        setting: the value of ``CONTINUOUS_LEARNING_ML_PYTHON``, or None.
        consent: whether the person agreed to the environment being made.

    Returns:
        The queued job, or the one already waiting or running.

    Raises:
        InstallConsentRequired: if ``consent`` is false.
        MlEnvExternal: if the setting names another ML Python (the managed one would not be used).
        MlEnvBusy: if any machine-learning job is waiting or running.
    """
    if not consent:
        raise InstallConsentRequired("", "")
    if setting is not None:
        raise MlEnvExternal
    run = partial(run_create, scheduler.workspace.root, Path(sys.executable), devices)
    return scheduler.submit_exclusive(CREATE, run, {}, lane=CPU)
