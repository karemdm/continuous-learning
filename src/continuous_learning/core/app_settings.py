"""Settings of the application that live in the workspace (``<workspace>/settings.json``), off by default.

``clear_weights_after_learning`` clears the downloaded weights no version needs after each learning
(see ``ml/core/auto_clear.py``); ``learning_pace`` says how much of the processor a worker takes
(``core/threads.py``, ``balanced`` by default). A missing or unreadable file means the defaults. Opening the
settings applies the pace to the process.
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


class AppSettings:
    """The settings of an open workspace; thread-safe, written on each change."""

    def __init__(self, root: Path) -> None:
        self._path = root / SETTINGS_FILE
        self._guard = threading.Lock()
        set_pace(self.read()[LEARNING_PACE])

    def read(self) -> JsonObject:
        """Read every setting.

        Returns:
            ``{"clear_weights_after_learning": bool, "learning_pace": str}``; the defaults when the file is
            missing or damaged.
        """
        with self._guard:
            return self._read()

    def clear_weights_after_learning(self) -> bool:
        """Tell whether the weights no version needs are cleared after each learning.

        Returns:
            True when the setting is on.
        """
        return self.read()[CLEAR_WEIGHTS] is True

    def update(
        self, clear_weights_after_learning: bool | None = None, learning_pace: str | None = None
    ) -> JsonObject:
        """Change the settings given, write them and apply the pace.

        Args:
            clear_weights_after_learning: the new value, or None to keep it.
            learning_pace: ``balanced`` or ``fastest``, or None to keep it.

        Returns:
            The settings after the change.
        """
        with self._guard:
            data = self._read()
            if clear_weights_after_learning is not None:
                data[CLEAR_WEIGHTS] = clear_weights_after_learning
            if learning_pace in PACES:
                data[LEARNING_PACE] = learning_pace
            write_json(self._path, {"format_version": FORMAT_VERSION, **data})
        set_pace(data[LEARNING_PACE])
        return data

    def _read(self) -> JsonObject:
        """Read the file without the lock.

        Returns:
            The settings, with the defaults for what the file does not say.
        """
        stored: JsonObject = {}
        if self._path.is_file():
            try:
                stored = read_json(self._path, FORMAT_VERSION)
            except AppError:
                stored = {}
        stored_pace = stored.get(LEARNING_PACE)
        return {
            CLEAR_WEIGHTS: stored.get(CLEAR_WEIGHTS) is True,
            LEARNING_PACE: stored_pace if stored_pace in PACES else BALANCED,
        }
