"""How many threads a worker on the processor uses: all but one by default, so the app stays responsive.

The learning pace is a setting of the application (``core/app_settings.py``): ``balanced`` leaves one thread
for the server and the interface, ``fastest`` gives the worker every thread. A worker on another device
gets 0 (it does not set a number). The pace is kept for the whole process and changed with the setting.
"""

import os
import threading

BALANCED = "balanced"
FASTEST = "fastest"
PACES = (BALANCED, FASTEST)

_state = {"pace": BALANCED}
_guard = threading.Lock()


def set_pace(pace: str) -> None:
    """Change the learning pace of the process.

    Args:
        pace: ``balanced`` or ``fastest``; any other value is ``balanced``.
    """
    with _guard:
        _state["pace"] = pace if pace in PACES else BALANCED


def pace() -> str:
    """Give the learning pace of the process.

    Returns:
        ``balanced`` or ``fastest``.
    """
    with _guard:
        return _state["pace"]


def cpu_threads(cores: int | None = None) -> int:
    """Give the threads of a worker on the processor.

    Args:
        cores: the threads of the machine; None asks the system.

    Returns:
        Every thread at the ``fastest`` pace, else every thread but one (at least 1).
    """
    total = max(1, cores if cores is not None else os.cpu_count() or 1)
    return total if pace() == FASTEST else max(1, total - 1)
