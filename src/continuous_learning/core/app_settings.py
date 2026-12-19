"""Settings of the application that live in the workspace (``<workspace>/settings.json``), off by default.

``clear_weights_after_learning`` clears the downloaded weights no version needs after each learning
(see ``ml/core/auto_clear.py``); ``learning_pace`` says how much of the processor a worker takes
(``core/threads.py``, ``balanced`` by default); ``job_max_minutes`` stops a worker that runs longer
(``ml/core/runner.py``, 0 for no limit, the default). A missing or unreadable file means the defaults. Opening
the settings applies the pace to the process.
"""

import threading
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.core.threads import BALANCED, PACES, set_pace

SETTINGS_FILE = "settings.json"
FORMAT_VERSION = 1
CLEAR_WEIGHTS = "clear_weights_after_learning"
LEARNING_PACE = "learning_pace"
JOB_MAX_MINUTES = "job_max_minutes"
MAX_JOB_MINUTES = 7 * 24 * 60  # a week: the longest limit a person can set


def read_settings(path: Path) -> JsonObject:
    """Read the settings file, with the defaults for what it does not say.

    Args:
        path: ``<workspace>/settings.json``.

    Returns:
        ``{"clear_weights_after_learning": bool, "learning_pace": str, "job_max_minutes": int}``; the defaults
        when the file is missing or damaged.
    """
    stored: JsonObject = {}
    if path.is_file():
        try:
            stored = read_json(path, FORMAT_VERSION)
        except AppError:
            stored = {}
    stored_pace = stored.get(LEARNING_PACE)
    minutes = stored.get(JOB_MAX_MINUTES)
    valid = isinstance(minutes, int) and not isinstance(minutes, bool) and 0 <= minutes <= MAX_JOB_MINUTES
    return {
        CLEAR_WEIGHTS: stored.get(CLEAR_WEIGHTS) is True,
        LEARNING_PACE: stored_pace if stored_pace in PACES else BALANCED,
        JOB_MAX_MINUTES: minutes if valid else 0,
    }


def job_max_seconds(root: Path) -> float:
    """Give the longest time a worker of the workspace may run.

    Args:
        root: the workspace.

    Returns:
        The seconds, 0 for no limit.
    """
    return float(read_settings(root / SETTINGS_FILE)[JOB_MAX_MINUTES] * 60)


class AppSettings:
    """The settings of an open workspace; thread-safe, written on each change."""

    def __init__(self, root: Path) -> None:
        self._path = root / SETTINGS_FILE
        self._guard = threading.Lock()
        set_pace(self.read()[LEARNING_PACE])

    def read(self) -> JsonObject:
        """Read every setting.

        Returns:
            ``{"clear_weights_after_learning": bool, "learning_pace": str, "job_max_minutes": int}``; the
            defaults when the file is missing or damaged.
        """
        with self._guard:
            return read_settings(self._path)

    def clear_weights_after_learning(self) -> bool:
        """Tell whether the weights no version needs are cleared after each learning.

        Returns:
            True when the setting is on.
        """
        return self.read()[CLEAR_WEIGHTS] is True

    def update(
        self,
        clear_weights_after_learning: bool | None = None,
        learning_pace: str | None = None,
        job_max_minutes: int | None = None,
    ) -> JsonObject:
        """Change the settings given, write them and apply the pace.

        Args:
            clear_weights_after_learning: the new value, or None to keep it.
            learning_pace: ``balanced`` or ``fastest``, or None to keep it.
            job_max_minutes: the longest a worker may run, 0 for no limit (from 0 to ``MAX_JOB_MINUTES``), or
                None to keep it.

        Returns:
            The settings after the change.

        Raises:
            ValueError: if ``learning_pace`` is not a pace or ``job_max_minutes`` is out of range; nothing is
                written then.
        """
        if learning_pace is not None and learning_pace not in PACES:
            raise ValueError(f"learning_pace: {learning_pace}")
        if job_max_minutes is not None and not 0 <= job_max_minutes <= MAX_JOB_MINUTES:
            raise ValueError(f"job_max_minutes: {job_max_minutes}")
        with self._guard:
            data = read_settings(self._path)
            if job_max_minutes is not None:
                data[JOB_MAX_MINUTES] = job_max_minutes
            if clear_weights_after_learning is not None:
                data[CLEAR_WEIGHTS] = clear_weights_after_learning
            if learning_pace is not None:
                data[LEARNING_PACE] = learning_pace
            write_json(self._path, {"format_version": FORMAT_VERSION, **data})
        set_pace(data[LEARNING_PACE])
        return data
