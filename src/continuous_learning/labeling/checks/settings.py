"""The thresholds of the geometry checks a project keeps (Settings), with the named defaults as fallback.

A project that never changed them has no file and uses the defaults of ``issues.py``. The thresholds only say
what the checks show: they never change a label. They are stored in ``<project>/geometry_checks.json``::

    {"format_version": 1, "limits": {"min_area": 0.0005, "duplicate_iou": 0.9, "island_pixels": 16,
                                     "island_count": 5}}

The file is written atomically; going back to every default removes it.
"""

from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.labeling.checks.issues import Limits
from continuous_learning.projects.projects import Projects

SETTINGS_FILE = "geometry_checks.json"
FORMAT_VERSION = 1
# The range of each threshold, as Settings accepts it; a hand-edited value outside it reads as the default
RANGES: dict[str, tuple[float, float]] = {
    "min_area": (0.0, 1.0),
    "duplicate_iou": (0.0, 1.0),
    "island_pixels": (1, 100_000_000),
    "island_count": (1, 100_000),
}


def limits_of(data: object) -> Limits:
    """Read stored thresholds: the default for each one missing, of a wrong kind or out of range.

    Args:
        data: the ``limits`` object of the file.

    Returns:
        The thresholds.
    """
    if not isinstance(data, dict):
        return Limits()
    found: dict[str, Any] = {}
    for item in fields(Limits):
        value = data.get(item.name)
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        low, high = RANGES[item.name]
        if not low <= value <= high:
            continue
        found[item.name] = int(value) if item.type is int else float(value)
    return Limits(**found)


class CheckSettings:
    """The thresholds of the geometry checks of every project of a workspace; one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects

    def limits(self, project_id: str) -> Limits:
        """Give the thresholds of a project.

        Args:
            project_id: the project id.

        Returns:
            The thresholds saved in Settings, the defaults when none were saved or the file cannot be read.
        """
        path = self._path(project_id)
        if not path.is_file():
            return Limits()
        try:
            return limits_of(read_json(path, FORMAT_VERSION).get("limits"))
        except AppError:
            return Limits()

    def save(self, project_id: str, limits: Limits) -> Limits:
        """Keep the thresholds of a project; the defaults remove the file.

        Args:
            project_id: the project id (the caller checked it exists).
            limits: the thresholds, already in range.

        Returns:
            The thresholds kept.
        """
        with self.projects.lock(project_id):
            path = self._path(project_id)
            if limits == Limits():
                path.unlink(missing_ok=True)
                return limits
            data: JsonObject = {"format_version": FORMAT_VERSION, "limits": asdict(limits)}
            write_json(path, data)
            return limits

    def _path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/geometry_checks.json``.
        """
        return self.projects.path_of(project_id) / SETTINGS_FILE
