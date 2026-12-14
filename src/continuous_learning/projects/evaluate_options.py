"""The choices of the Evaluate screen, kept per project and annotation type (#1328).

A choice of the person; today one: **Leave out difficult objects**. File, inside the project folder::

    evaluate.json
        {"format_version": 1, "types": {"detection": {"leave_out_difficult": true}}}

A type that has no entry has every option off (``DEFAULT_LEAVE_OUT_DIFFICULT``).
"""

from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json

FORMAT_VERSION = 1
OPTIONS_FILE = "evaluate.json"
LEAVE_OUT_DIFFICULT = "leave_out_difficult"
DEFAULT_LEAVE_OUT_DIFFICULT = False


def options_path(project_dir: Path) -> Path:
    """Give the file of the options.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/evaluate.json``.
    """
    return project_dir / OPTIONS_FILE


def _read_types(path: Path) -> JsonObject:
    """Read the ``types`` object of the file.

    Args:
        path: the file.

    Returns:
        The options by type, empty when the file does not exist.

    Raises:
        DamagedFile: if the file cannot be read or ``types`` is not an object.
    """
    if not path.is_file():
        return {}
    types = read_json(path, FORMAT_VERSION).get("types", {})
    if not isinstance(types, dict):
        raise DamagedFile(path)
    return types


def read_leave_out_difficult(project_dir: Path, annotation_type: str) -> bool:
    """Tell whether Evaluate leaves the difficult reference objects out of the measure.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The choice, ``DEFAULT_LEAVE_OUT_DIFFICULT`` (off) when none was made.

    Raises:
        DamagedFile: if the file cannot be read or holds a value that is not true or false.
    """
    path = options_path(project_dir)
    value = _read_types(path).get(annotation_type)
    if value is None:
        return DEFAULT_LEAVE_OUT_DIFFICULT
    chosen = value.get(LEAVE_OUT_DIFFICULT, DEFAULT_LEAVE_OUT_DIFFICULT) if isinstance(value, dict) else None
    if not isinstance(chosen, bool):
        raise DamagedFile(path)
    return chosen


def write_leave_out_difficult(project_dir: Path, annotation_type: str, chosen: bool) -> None:
    """Save the choice of an annotation type (call it under the lock of the project).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        chosen: True to leave the difficult reference objects out of the measure.
    """
    path = options_path(project_dir)
    types = dict(_read_types(path))
    types[annotation_type] = {LEAVE_OUT_DIFFICULT: chosen}
    write_json(path, {"format_version": FORMAT_VERSION, "types": types})
