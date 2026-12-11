"""Settings of the application that live in the workspace (``<workspace>/settings.json``), off by default.

Today there is one: ``clear_weights_after_learning`` (clear the downloaded weights no version needs after
each learning, see ``ml/core/auto_clear.py``). A missing or unreadable file means every setting is off.
"""

import threading
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, write_json

SETTINGS_FILE = "settings.json"
FORMAT_VERSION = 1
CLEAR_WEIGHTS = "clear_weights_after_learning"


class AppSettings:
    """The settings of an open workspace; thread-safe, written on each change."""

    def __init__(self, root: Path) -> None:
        self._path = root / SETTINGS_FILE
        self._guard = threading.Lock()

    def read(self) -> JsonObject:
        """Read every setting.

        Returns:
            ``{"clear_weights_after_learning": bool}``; off when the file is missing or damaged.
        """
        with self._guard:
            return self._read()

    def clear_weights_after_learning(self) -> bool:
        """Tell whether the weights no version needs are cleared after each learning.

        Returns:
            True when the setting is on.
        """
        return self.read()[CLEAR_WEIGHTS] is True

    def update(self, clear_weights_after_learning: bool) -> JsonObject:
        """Change the settings and write them.

        Args:
            clear_weights_after_learning: the new value.

        Returns:
            The settings after the change.
        """
        with self._guard:
            data = {**self._read(), CLEAR_WEIGHTS: clear_weights_after_learning}
            write_json(self._path, {"format_version": FORMAT_VERSION, **data})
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
        return {CLEAR_WEIGHTS: stored.get(CLEAR_WEIGHTS) is True}
