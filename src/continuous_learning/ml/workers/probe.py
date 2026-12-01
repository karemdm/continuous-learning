"""The device probe: ``<ml_python> probe.py [module ...]`` prints one JSON object and exits.

It runs in the ML Python, never in the server, so the server learns about GPUs without importing torch. It
reports the Python, the torch version, the devices (every CUDA device with its name and memory, MPS on Apple
silicon, and the CPU with its logical threads) and, for each module named on the command line (the
``requires`` of the families), its installed version or null. A torch that fails to load (a broken CUDA
install) is reported in ``torch_error`` and the probe still answers with the CPU.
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

TORCH_ERROR = ""
torch: Any  # the module, or None: typed loosely so the check reads the same with or without torch installed
try:
    torch = importlib.import_module("torch")
except Exception as error:  # not installed, or a DLL that does not load: the CPU still works
    torch = None
    TORCH_ERROR = "" if isinstance(error, ModuleNotFoundError) else f"{type(error).__name__}: {error}"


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


def gpu_devices() -> list[dict[str, Any]]:
    """Ask torch which accelerators it can use.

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


def probe(modules: list[str]) -> dict[str, Any]:
    """Collect what the server needs to know about this Python.

    Args:
        modules: import names to look for.

    Returns:
        The report.
    """
    return {
        "probe": PROBE_VERSION,
        "python": platform.python_version(),
        "executable": sys.executable,
        "torch": None if torch is None else str(torch.__version__),
        "torch_error": TORCH_ERROR,
        "devices": [*gpu_devices(), cpu_device()],
        "modules": {name: module_version(name) for name in modules},
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(probe(sys.argv[1:])) + "\n")
