"""When the roles of the images last changed: the other half of the "measure not comparable" flag.

Teaching an image that was kept to measure, or keeping to measure one that taught, changes the set a
version was measured on. ``record_role_change`` writes the time to ``<project>/curation/roles.json``; a
version made or measured before that time is flagged (``ml/versions/models.py``:
``measure_not_comparable``), because its measure and the measure of a later version no longer grade the same
images. The flag is information, never a block: nothing here stops a comparison.
"""

from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import read_json, utc_now, write_json

FORMAT_VERSION = 1
ROLES_FILE = Path("curation") / "roles.json"


def record_role_change(project_dir: Path) -> str:
    """Remember that the roles of some images changed now.

    Args:
        project_dir: the project folder.

    Returns:
        The time written (ISO 8601 UTC).
    """
    changed = utc_now()
    write_json(project_dir / ROLES_FILE, {"format_version": FORMAT_VERSION, "changed": changed})
    return changed


def role_changed_at(project_dir: Path) -> str | None:
    """Read when the roles last changed.

    Args:
        project_dir: the project folder.

    Returns:
        The time (ISO 8601 UTC), or None when they never changed or the file cannot be read.
    """
    path = project_dir / ROLES_FILE
    if not path.is_file():
        return None
    try:
        return str(read_json(path, FORMAT_VERSION)["changed"])
    except (AppError, KeyError):
        return None
