"""Which devices the workers can use, asked of the ML Python by a probe; the server never imports torch.

The **ML Python** is the interpreter that runs the workers: the setting ``CONTINUOUS_LEARNING_ML_PYTHON``,
else the environment the application manages (``ml/envs/envs.py``) when it was made, else the Python that
runs the server. The probe (``ml/workers/probe.py``) runs once in that Python and its answer is cached until
a refresh; a failed answer is only kept for a short while, then the probe is asked again.

Device ids are ``cpu``, ``mps`` and ``cuda:N``; each is also the name of its queue lane. ``auto`` resolves to
the best detected device, **cuda > mps > cpu**, when a job is queued; the choice is recorded in the job, never
in the project configuration. Without a GPU, or when the probe fails, the CPU is always there.
"""

import json
import os
import platform
import re
import subprocess
import sys
import threading
import time
from collections.abc import Collection, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import DeviceUnavailable, MlPythonUnavailable
from continuous_learning.core.storage import write_bytes
from continuous_learning.ml.core.bench_defaults import DEFAULT_DEVICE
from continuous_learning.ml.core.runner import CREATION_FLAGS, mask_secrets
from continuous_learning.paths import WORKERS_DIR

PROBE_SCRIPT = WORKERS_DIR / "probe.py"
PROBE_TIMEOUT = 180.0  # seconds; the first import of torch on a cold disk is slow
PROBE_RETRY = 30.0  # seconds before a failed probe is asked again (a busy machine can time it out)
QUICK = "--quick"  # the probe does not import torch
CPU_BUILD = "+cpu"  # the local version of a torch built without CUDA (the managed environment on a CPU)
AUTO = DEFAULT_DEVICE
CPU = "cpu"
MPS = "mps"
CUDA = "cuda"
DEVICE_KINDS: tuple[str, ...] = (CUDA, MPS, CPU)  # also the order of preference
DEVICE_ID = re.compile(r"^(cpu|mps|cuda:\d+)$")
# the readable part of a processor name: "core i7", "core ultra 7", "xeon w", "ryzen 7", "apple m2 pro"
INTEL_LINE = re.compile(r"\b(?:core|xeon|celeron|pentium|atom)\b(?:\s+(?:ultra\s+\d|i\d|[a-z]\b))?")
AMD_LINE = re.compile(r"\b(ryzen\s+threadripper(?:\s+pro)?|ryzen|threadripper|epyc|athlon)\b(?:\s+(\d)\b)?")
INTEL_N_LINE = re.compile(r"\b(n\d{2,3})\b")
SNAPDRAGON = re.compile(r"\bsnapdragon\b(?:\s+(x|\d\w*)\b)?")
APPLE_CHIP = re.compile(r"\bapple\s+(m\d+(?:\s+(?:pro|max|ultra))?)")
VENDORS = (
    ("genuineintel", "Intel"),
    ("intel", "Intel"),
    ("authenticamd", "AMD"),
    ("amd", "AMD"),
    ("qualcomm", "Qualcomm"),
    ("arm", "ARM"),
)


@dataclass(frozen=True)
class Device:
    """One device the workers can use.

    Attributes:
        id: ``cpu``, ``mps`` or ``cuda:N``; also the name of its queue lane.
        kind: ``cpu``, ``mps`` or ``cuda``.
        name: what the system calls it (GPU model, processor).
        memory_mb: total memory of a GPU, or None.
        threads: logical threads of the CPU, or None.
    """

    id: str
    kind: str
    name: str
    memory_mb: int | None = None
    threads: int | None = None


@dataclass(frozen=True)
class Probe:
    """What the ML Python answered.

    Attributes:
        python: the path of the ML Python.
        ok: the probe ran and answered.
        python_version: its version (``3.12.4``), or empty when the probe failed.
        torch: the torch version, or None when torch is not installed.
        torch_error: why torch failed to load, when it is installed but broken.
        devices: the devices, best first; always ends with the CPU.
        modules: version of each module asked for, or None when missing.
        error_code: the error code when the probe failed (``ml_python_unavailable``), else None.
        error_params: the values of its text.
    """

    python: str
    ok: bool
    python_version: str = ""
    torch: str | None = None
    torch_error: str = ""
    devices: tuple[Device, ...] = ()
    modules: dict[str, str | None] = field(default_factory=dict)
    error_code: str | None = None
    error_params: dict[str, Any] = field(default_factory=dict)

    def device_ids(self) -> list[str]:
        """List the ids of the devices.

        Returns:
            The ids, best first.
        """
        return [device.id for device in self.devices]

    def missing(self, modules: Sequence[str]) -> list[str]:
        """Tell which modules the ML Python lacks.

        Args:
            modules: import names.

        Returns:
            Those not installed (all of them when the probe failed).
        """
        return [name for name in modules if not self.modules.get(name)]


def default_ml_python() -> Path:
    """Give the default ML Python: the interpreter of the server.

    Returns:
        ``sys.executable``.
    """
    return Path(sys.executable)


def core_cpu() -> Device:
    """Describe the CPU from the server itself (used when the probe cannot run).

    Returns:
        The CPU device.
    """
    return Device(CPU, CPU, platform.processor() or platform.machine() or "CPU", None, os.cpu_count())


def short_name(device: Device) -> str:
    """Give a short name a person recognises: the GPU model, or the processor without its raw codes.

    The CPU name a system gives can be a marketing name ("Intel(R) Core(TM) i7-1185G7 CPU @ 3.00GHz") or a
    family code ("Intel64 Family 6 Model 186 Stepping 3, GenuineIntel"); the codes are never shown.

    Args:
        device: the device.

    Returns:
        "Intel Core i7", "AMD Ryzen 7", "AMD EPYC", "Qualcomm Snapdragon X", "Apple M2", "Intel" (when only
        the vendor can be read), the GPU model without the vendor prefix and trademarks, or "" when nothing
        readable is left.
    """
    text = re.sub(r"\((?:R|TM|C)\)|®|™", "", device.name, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    if device.kind != CPU:
        return re.sub(r"^NVIDIA\s+", "", text)
    lowered = text.lower()
    found = INTEL_LINE.search(lowered)
    if "intel" in lowered and found:
        words = found.group(0).split()
        tier = " ".join(
            word if word[0] in "im" and word[1:].isdigit() else word.title() for word in words[1:]
        )
        return " ".join(["Intel", words[0].title(), tier]).strip()
    found = AMD_LINE.search(lowered)
    if "amd" in lowered and found:
        line = " ".join("EPYC" if word == "epyc" else word.title() for word in found.group(1).split())
        return " ".join(["AMD", line, found.group(2) or ""]).strip()
    found = INTEL_N_LINE.search(lowered)
    if "intel" in lowered and found:
        return "Intel " + found.group(1).upper()
    found = SNAPDRAGON.search(lowered)
    if found:
        return " ".join(["Qualcomm Snapdragon", (found.group(1) or "").upper()]).strip()
    found = APPLE_CHIP.search(lowered)
    if found:
        return "Apple " + " ".join(
            word.upper() if word[0] == "m" else word.title() for word in found.group(1).split()
        )
    for vendor, label in VENDORS:
        if vendor in lowered:
            return label
    return ""


def device_kind(device_id: str) -> str:
    """Give the kind of a device id.

    Args:
        device_id: ``cpu``, ``mps`` or ``cuda:N``.

    Returns:
        ``cpu``, ``mps`` or ``cuda``.

    Raises:
        DeviceUnavailable: if the id is not a device id.
    """
    if not DEVICE_ID.match(device_id):
        raise DeviceUnavailable(device_id)
    return device_id.split(":")[0]


def sort_devices(devices: Sequence[Device]) -> tuple[Device, ...]:
    """Order devices by preference: cuda (by index) > mps > cpu.

    Args:
        devices: the devices.

    Returns:
        The same devices, best first.
    """
    return tuple(sorted(devices, key=_preference))


def _preference(device: Device) -> tuple[int, int]:
    """Give the sort key of a device.

    Args:
        device: the device.

    Returns:
        (rank of its kind, CUDA index).
    """
    index = int(device.id.split(":")[1]) if device.kind == CUDA else 0
    return DEVICE_KINDS.index(device.kind), index


def best_device(probe: Probe) -> str:
    """Choose the device ``auto`` means.

    Args:
        probe: the probe answer.

    Returns:
        The id of the best device; ``cpu`` when nothing else was found.
    """
    return probe.devices[0].id if probe.devices else CPU


def resolve_device(requested: str, probe: Probe, kinds: Collection[str] | None = None) -> str:
    """Turn the device a job asks for into a real device id.

    Args:
        requested: ``auto`` or a device id.
        probe: the probe answer.
        kinds: the device kinds the family runs on; ``auto`` then picks the best detected device of
            those kinds (and never falls to a kind the family does not run on). ``None`` means any kind.

    Returns:
        The device id; it is also the lane of the job.

    Raises:
        DeviceUnavailable: if the device was not detected.
    """
    if requested == AUTO:
        fits = [device for device in probe.devices if kinds is None or device.kind in kinds]
        return fits[0].id if fits else best_device(probe)
    device_kind(requested)
    if requested not in probe.device_ids():
        raise DeviceUnavailable(requested)
    return requested


def parse_probe(python: Path, answer: dict[str, Any]) -> Probe:
    """Read the JSON the probe printed.

    Args:
        python: the ML Python.
        answer: the JSON object.

    Returns:
        The probe answer, devices sorted best first, the CPU always present.

    Raises:
        KeyError: if a field is missing.
        TypeError: if a field has the wrong type.
        DeviceUnavailable: if a device id is not valid.
    """
    devices = []
    for item in answer["devices"]:
        device = Device(
            id=str(item["id"]),
            kind=device_kind(str(item["id"])),
            name=str(item.get("name") or item["id"]),
            memory_mb=None if item.get("memory_mb") is None else int(item["memory_mb"]),
            threads=None if item.get("threads") is None else int(item["threads"]),
        )
        devices.append(device)
    if not any(device.kind == CPU for device in devices):
        devices.append(core_cpu())
    modules = {
        str(name): None if version is None else str(version) for name, version in answer["modules"].items()
    }
    return Probe(
        python=str(python),
        ok=True,
        python_version=str(answer.get("python", "")),
        torch=None if answer.get("torch") is None else str(answer["torch"]),
        torch_error=mask_secrets(str(answer.get("torch_error") or "")),
        devices=sort_devices(devices),
        modules=modules,
    )


def run_probe(
    python: Path, modules: Sequence[str] = (), timeout: float = PROBE_TIMEOUT, quick: bool = False
) -> Probe:
    """Run the probe script in the ML Python.

    Args:
        python: the ML Python.
        modules: import names to look for (the ``requires`` of the families).
        timeout: seconds to wait.
        quick: do not import torch (``--quick``): the CPU is the only device; see ``whole_without_torch``.

    Returns:
        The answer; when the probe cannot run or answers nonsense, ``ok`` is false, the error is
        ``ml_python_unavailable`` and the CPU seen by the server is the only device.
    """
    try:
        completed = subprocess.run(
            [str(python), str(PROBE_SCRIPT), *([QUICK] if quick else []), *modules],
            capture_output=True,
            timeout=timeout,
            check=False,
            creationflags=CREATION_FLAGS,
        )
        lines = completed.stdout.decode("utf-8", errors="replace").strip().splitlines()
        if completed.returncode != 0 or not lines:
            tail = completed.stderr.decode("utf-8", errors="replace").strip().splitlines()[-3:]
            raise ValueError(" ".join(tail) or f"exit code {completed.returncode}")
        return parse_probe(python, json.loads(lines[-1]))
    except (
        OSError,
        subprocess.SubprocessError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        AppError,
    ) as error:
        failure = MlPythonUnavailable(str(python), mask_secrets(str(error)) or type(error).__name__)
        return Probe(
            python=str(python),
            ok=False,
            devices=(core_cpu(),),
            error_code=failure.code,
            error_params=failure.public_params,
        )


def whole_without_torch(probe: Probe) -> bool:
    """Tell whether a quick answer (torch not imported) says all the full probe would.

    Importing torch only adds the accelerators: there are none to find when torch is missing or is a CPU
    build. A torch that is installed but broken is then only seen by the full probe.

    Args:
        probe: the quick answer.

    Returns:
        True when the probe answered and torch is missing or its version ends with ``+cpu``.
    """
    return probe.ok and (probe.torch is None or probe.torch.endswith(CPU_BUILD))


class DeviceProbe:
    """The cached probe of the ML Python. Thread-safe.

    The last answer is kept in a file, so a server that starts again answers at once with it while ``warm``
    asks the ML Python again in the background (importing torch takes seconds). A failed answer is given for
    ``PROBE_RETRY`` seconds, then the next ``get`` asks again: a probe that timed out on a busy machine does
    not leave the workers unavailable until a refresh.

    Args:
        python: the ML Python.
        modules: the import names to look for.
        timeout: seconds the probe may take.
        cache: the file that keeps the last answer, or None to keep none.
    """

    def __init__(
        self,
        python: Path,
        modules: Sequence[str] = (),
        timeout: float = PROBE_TIMEOUT,
        cache: Path | None = None,
    ) -> None:
        self.python = python
        self.modules = tuple(sorted(set(modules)))
        self._timeout = timeout
        self._cache = cache
        self._lock = threading.Lock()
        self._cached: Probe | None = self._remembered()
        self._failed_at = 0.0  # when the cached answer failed (``time.monotonic``)

    def _remembered(self) -> Probe | None:
        """Read the answer kept in the file, when it is of this ML Python and these modules.

        Returns:
            The answer, or None when there is no file, it is damaged or it was made for something else.
        """
        try:
            if self._cache is None:
                return None
            kept = json.loads(self._cache.read_text(encoding="utf-8"))
            if kept["python"] != str(self.python) or kept["modules"] != list(self.modules):
                return None
            probe = kept["probe"]
            return Probe(**{**probe, "devices": tuple(Device(**device) for device in probe["devices"])})
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _run(self) -> Probe:
        """Run the probe and keep a good answer in the file.

        Returns:
            The answer.
        """
        probe = run_probe(self.python, self.modules, self._timeout)
        if not probe.ok:
            self._failed_at = time.monotonic()
        elif self._cache is not None:
            kept = {"python": str(self.python), "modules": list(self.modules), "probe": asdict(probe)}
            try:
                write_bytes(self._cache, json.dumps(kept).encode("utf-8"))
            except (OSError, AppError):
                pass  # the file only saves a wait: a disk that refuses it costs nothing else
        return probe

    def get(self, refresh: bool = False) -> Probe:
        """Give the probe answer, running the probe the first time, when asked or when it failed a while ago.

        Args:
            refresh: run the probe again (after installing packages or a driver).

        Returns:
            The answer.
        """
        with self._lock:
            failed = self._cached is not None and not self._cached.ok
            retry = failed and time.monotonic() - self._failed_at >= PROBE_RETRY
            if self._cached is None or refresh or retry:
                self._cached = self._run()
            return self._cached

    def use(self, python: Path) -> None:
        """Make another Python the ML Python (the managed environment once it is made).

        The next ``get`` runs the probe in it; jobs queued afterwards start their workers with it.

        Args:
            python: the new ML Python.
        """
        with self._lock:
            self.python = python
            self._cached = None

    def _renew(self) -> None:
        """Ask the ML Python again while ``get`` keeps giving the answer kept, then give the new one.

        A new answer that failed does not replace a good one: a probe that timed out on a busy machine says
        nothing about the packages.
        """
        python = self.python
        fresh = self._run()
        with self._lock:
            if self.python == python and (fresh.ok or self._cached is None or not self._cached.ok):
                self._cached = fresh

    def _first(self) -> None:
        """Answer without importing torch when that says it all, then confirm with the full probe.

        Requests wait for the quick probe alone (the lock) when it is whole (``whole_without_torch``): the
        full one then runs as a renewal. Otherwise they wait for the full probe, as ``get`` runs it.
        """
        with self._lock:
            if self._cached is not None:
                return  # a request ran the full probe first
            quick = run_probe(self.python, self.modules, self._timeout, quick=True)
            if not whole_without_torch(quick):
                self._cached = self._run()
                return
            self._cached = quick
        self._renew()

    def warm(self) -> threading.Thread:
        """Run the probe in a background thread so the first request does not wait for it.

        Importing torch in the ML Python takes 10 to 20 seconds on a cold disk. With an answer kept from the
        last run, requests use it meanwhile; without one, a request that comes while the probe still runs
        waits for the same run (the lock), which skips torch when that says it all (``_first``).

        Returns:
            The daemon thread, already started.
        """
        target = self._first if self._cached is None else self._renew
        thread = threading.Thread(target=target, name="device-probe", daemon=True)
        thread.start()
        return thread
