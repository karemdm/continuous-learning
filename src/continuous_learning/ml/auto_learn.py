"""Learn again on its own: the setting of a project type (#444).

An optional setting that makes a type learn again after every ``every`` new examples. It is a choice of the
person, kept per project and annotation type, and it is off by default. File, inside the project folder::

    models/auto_learn.json
        {"format_version": 1, "types": {"classification": {"enabled": true, "every": 20}}}

Only the setting lives here; it never touches a label, a version or a suggestion. A type that has no entry is
off and counts every ``DEFAULT_EVERY`` examples.
"""

from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.ml.models import models_dir

FORMAT_VERSION = 1
AUTO_FILE = "auto_learn.json"
DEFAULT_EVERY = 20  # new examples between two automatic learnings
MIN_EVERY = 5
MAX_EVERY = 1000


@dataclass(frozen=True)
class AutoLearnSetting:
    """The setting of one annotation type.

    Attributes:
        enabled: whether the type learns again on its own.
        every: the new examples that start a learning, from ``MIN_EVERY`` to ``MAX_EVERY``.
    """

    enabled: bool = False
    every: int = DEFAULT_EVERY


def auto_learn_path(project_dir: Path) -> Path:
    """Give the file of the settings.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/models/auto_learn.json``.
    """
    return models_dir(project_dir) / AUTO_FILE


def read_types(path: Path) -> JsonObject:
    """Read the settings of every type of a file.

    Args:
        path: the file.

    Returns:
        The ``types`` object, empty when the file does not exist.

    Raises:
        DamagedFile: if the file cannot be read or ``types`` is not an object.
    """
    if not path.is_file():
        return {}
    types = read_json(path, FORMAT_VERSION).get("types", {})
    if not isinstance(types, dict):
        raise DamagedFile(path)
    return types


def read_auto_learn(project_dir: Path, annotation_type: str) -> AutoLearnSetting:
    """Give the setting of an annotation type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The stored setting, or the default (off, every ``DEFAULT_EVERY``) when none was made.

    Raises:
        DamagedFile: if the file cannot be read or holds a value out of range.
    """
    path = auto_learn_path(project_dir)
    value = read_types(path).get(annotation_type)
    if value is None:
        return AutoLearnSetting()
    enabled = value.get("enabled") if isinstance(value, dict) else None
    every = value.get("every") if isinstance(value, dict) else None
    if (
        not isinstance(enabled, bool)
        or not isinstance(every, int)
        or isinstance(every, bool)
        or not MIN_EVERY <= every <= MAX_EVERY
    ):
        raise DamagedFile(path)
    return AutoLearnSetting(enabled, every)


def write_auto_learn(project_dir: Path, annotation_type: str, setting: AutoLearnSetting) -> None:
    """Save the setting of an annotation type (call it under the lock of the project).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        setting: the setting; its ``every`` must be from ``MIN_EVERY`` to ``MAX_EVERY``.

    Raises:
        ValueError: if ``every`` is out of range.
    """
    if not MIN_EVERY <= setting.every <= MAX_EVERY:
        raise ValueError(f"every must be from {MIN_EVERY} to {MAX_EVERY}")
    path = auto_learn_path(project_dir)
    types = dict(read_types(path))
    types[annotation_type] = {"enabled": setting.enabled, "every": setting.every}
    write_json(path, {"format_version": FORMAT_VERSION, "types": types})
