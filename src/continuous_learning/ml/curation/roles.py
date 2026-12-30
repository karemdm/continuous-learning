"""When the roles of the images last changed, per annotation type: the other half of "measure not comparable".

Teaching an image that was kept to measure, or keeping to measure one that taught, changes the set a
version was measured on. ``record_role_change`` writes, for the annotation type that changed, the time and
the images kept to measure after the change to ``<project>/curation/roles.json``. A version of that type
measured before that time is flagged (``ml/versions/models.py``: ``measure_not_comparable``) only when the
images it was measured on differ from the ones kept now, so a change in another type, or one that was
undone, leaves it comparable. A version whose set is not known (made before its set was kept) falls back on
the time alone, and so does every type of a project whose file only has the project-wide time an older
version of the app wrote. The flag is information, never a block: nothing here stops a comparison.
"""

from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json

FORMAT_VERSION = 1
ROLES_FILE = Path("curation") / "roles.json"


@dataclass(frozen=True)
class RoleChange:
    """The last role change of an annotation type.

    Attributes:
        changed: when it happened (ISO 8601 UTC).
        measure: the images kept to measure right after it, or None when not known (the project-wide time).
    """

    changed: str
    measure: frozenset[str] | None = None


@dataclass(frozen=True)
class RoleChanges:
    """What ``roles.json`` holds: the last change of each annotation type and the older project-wide time.

    Attributes:
        types: annotation type to its last change.
        legacy: the project-wide time an older version wrote, or None.
    """

    types: Mapping[str, RoleChange] = field(default_factory=dict)
    legacy: str | None = None

    def of(self, annotation_type: str) -> RoleChange | None:
        """Give the last role change that concerns an annotation type.

        Args:
            annotation_type: the annotation type.

        Returns:
            Its own change, else the project-wide time (with no set), else None when its roles never changed.
        """
        if annotation_type in self.types:
            return self.types[annotation_type]
        return None if self.legacy is None else RoleChange(self.legacy)


def _read(project_dir: Path) -> JsonObject:
    """Read ``roles.json`` as stored.

    Args:
        project_dir: the project folder.

    Returns:
        Its content; empty when there is none or it cannot be read.
    """
    path = project_dir / ROLES_FILE
    if not path.is_file():
        return {}
    try:
        found = read_json(path, FORMAT_VERSION)
    except AppError:
        return {}
    return found if isinstance(found, dict) else {}


def record_role_change(project_dir: Path, annotation_type: str, measure: Collection[str]) -> str:
    """Remember that the roles of some images of an annotation type changed now, and what is kept to measure.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type whose images changed role.
        measure: the ids of the images kept to measure in that type after the change.

    Returns:
        The time written (ISO 8601 UTC).
    """
    changed = utc_now()
    stored = _read(project_dir)
    types = stored.get("types")
    kept: JsonObject = dict(types) if isinstance(types, dict) else {}
    kept[annotation_type] = {"changed": changed, "measure": sorted(measure)}
    legacy = {"changed": stored["changed"]} if isinstance(stored.get("changed"), str) else {}
    write_json(project_dir / ROLES_FILE, {"format_version": FORMAT_VERSION, **legacy, "types": kept})
    return changed


def role_changes(project_dir: Path) -> RoleChanges:
    """Read the last role change of every annotation type.

    Args:
        project_dir: the project folder.

    Returns:
        The changes; none when the roles never changed or the file cannot be read.
    """
    stored = _read(project_dir)
    types: dict[str, RoleChange] = {}
    found = stored.get("types")
    for name, item in (found if isinstance(found, dict) else {}).items():
        try:
            types[str(name)] = RoleChange(
                str(item["changed"]), frozenset(str(key) for key in item["measure"])
            )
        except (KeyError, TypeError):
            continue
    legacy = stored.get("changed")
    return RoleChanges(types, legacy if isinstance(legacy, str) else None)
