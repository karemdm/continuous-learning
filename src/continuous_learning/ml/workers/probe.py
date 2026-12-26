"""The device probe: ``<ml_python> probe.py [--quick] [module ...]`` prints one JSON object and exits.

It runs in the ML Python, never in the server, so the server learns about GPUs without importing torch. It
reports the Python, the torch version, the devices (every CUDA device with its name and memory, MPS on Apple
silicon, and the CPU with its logical threads) and, for each module named on the command line (the
``requires`` of the families), its installed version or null. A torch that fails to load (a broken CUDA
install) is reported in ``torch_error`` and the probe still answers with the CPU.

With ``--quick`` torch is not imported (that takes seconds): its version comes from its metadata and the CPU
is the only device, so the answer is whole only when torch is missing or is a CPU build.
"""

import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from typing import Any

PROBE_VERSION = 1
MIB = 1024 * 1024

QUICK = "--quick"


def load_torch() -> tuple[Any, str]:
    """Import torch.

    Returns:
        The module (typed loosely so the checks read the same with or without torch), or None, and why it
        failed to load when it is installed but broken (empty otherwise).
    """
    try:
        return importlib.import_module("torch"), ""
    except Exception as error:  # not installed, or a DLL that does not load: the CPU still works
        return None, "" if isinstance(error, ModuleNotFoundError) else f"{type(error).__name__}: {error}"


def module_version(name: str) -> str | None:
    """Tell whether a module can be imported here, without importing it.

    Args:
        name: the import name (``torch``, ``timm``...).

    Returns:
        Its distribution version (``"installed"`` when it has no metadata), or None when it is missing.
    """
    try:
        if importlib.util.find_spec(name) is None:
            return None
    except (ImportError, ValueError):
        return None
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "installed"


def cpu_device() -> dict[str, Any]:
    """Describe the CPU.

    Returns:
        The device entry of the CPU.
    """
    return {
        "id": "cpu",
        "kind": "cpu",
        "name": platform.processor() or platform.machine() or "CPU",
        "memory_mb": None,
        "threads": os.cpu_count(),
    }


def gpu_devices(torch: Any) -> list[dict[str, Any]]:
    """Ask torch which accelerators it can use.

    Args:
        torch: the torch module, or None.

    Returns:
        One entry per CUDA device (``cuda:N``) and one for MPS when available; empty without torch.
    """
    if torch is None:
        return []
    found: list[dict[str, Any]] = []
    if torch.cuda.is_available():
        for index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(index)
            found.append(
                {
                    "id": f"cuda:{index}",
                    "kind": "cuda",
                    "name": str(properties.name),
                    "memory_mb": int(properties.total_memory) // MIB,
                    "threads": None,
                }
            )
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        found.append({"id": "mps", "kind": "mps", "name": "Apple MPS", "memory_mb": None, "threads": None})
    return found


def probe(modules: list[str], quick: bool = False) -> dict[str, Any]:
    """Collect what the server needs to know about this Python.

    Args:
        modules: import names to look for.
        quick: do not import torch: its version comes from its metadata and the CPU is the only device.

    Returns:
        The report.
    """
    if quick:
        version, torch, torch_error = module_version("torch"), None, ""
    else:
        torch, torch_error = load_torch()
        version = None if torch is None else str(torch.__version__)
    return {
        "probe": PROBE_VERSION,
        "python": platform.python_version(),
        "executable": sys.executable,
        "torch": version,
        "torch_error": torch_error,
        "devices": [*gpu_devices(torch), cpu_device()],
        "modules": {name: module_version(name) for name in modules},
    }


if __name__ == "__main__":
    names = sys.argv[1:]
    sys.stdout.write(json.dumps(probe([name for name in names if name != QUICK], QUICK in names)) + "\n")
