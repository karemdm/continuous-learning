"""The labeling goal of a project type: how many labeled images each class should have (#1327).

A choice of the person, kept per project and annotation type; one number for every class of the type. File,
inside the project folder::

    goal.json
        {"format_version": 1, "types": {"classification": {"per_class": 20}}}

A type that has no entry has ``DEFAULT_PER_CLASS``. The goal is a plan, never a rule: nothing waits for it.
"""

from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json

FORMAT_VERSION = 1
GOAL_FILE = "goal.json"
DEFAULT_PER_CLASS = 10
MIN_PER_CLASS = 1
MAX_PER_CLASS = 10000


def goal_path(project_dir: Path) -> Path:
    """Give the file of the goals.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/goal.json``.
    """
    return project_dir / GOAL_FILE


def _read_types(path: Path) -> JsonObject:
    """Read the ``types`` object of the file.

    Args:
        path: the file.

    Returns:
        The goals by type, empty when the file does not exist.

    Raises:
        DamagedFile: if the file cannot be read or ``types`` is not an object.
    """
    if not path.is_file():
        return {}
    types = read_json(path, FORMAT_VERSION).get("types", {})
    if not isinstance(types, dict):
        raise DamagedFile(path)
    return types


def read_goal(project_dir: Path, annotation_type: str) -> int:
    """Give the goal of an annotation type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The labeled images wanted per class, or ``DEFAULT_PER_CLASS`` when none was set.

    Raises:
        DamagedFile: if the file cannot be read or holds a value out of range.
    """
    path = goal_path(project_dir)
    value = _read_types(path).get(annotation_type)
    if value is None:
        return DEFAULT_PER_CLASS
    per_class = value.get("per_class") if isinstance(value, dict) else None
    if (
        not isinstance(per_class, int)
        or isinstance(per_class, bool)
        or not MIN_PER_CLASS <= per_class <= MAX_PER_CLASS
    ):
        raise DamagedFile(path)
    return per_class


def write_goal(project_dir: Path, annotation_type: str, per_class: int) -> None:
    """Save the goal of an annotation type (call it under the lock of the project).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        per_class: the labeled images wanted per class, from ``MIN_PER_CLASS`` to ``MAX_PER_CLASS``.

    Raises:
        ValueError: if ``per_class`` is out of range.
    """
    if not MIN_PER_CLASS <= per_class <= MAX_PER_CLASS:
        raise ValueError(f"per_class must be from {MIN_PER_CLASS} to {MAX_PER_CLASS}")
    path = goal_path(project_dir)
    types = dict(_read_types(path))
    types[annotation_type] = {"per_class": per_class}
    write_json(path, {"format_version": FORMAT_VERSION, "types": types})
