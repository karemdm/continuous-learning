"""What the "Export project" dialog shows before an export, and the name of the file it writes.

The dialog lists the weights of the versions with their licences, and the original videos with their size, so
the person knows what a check box adds before the archive is written; it sorts the files as the writer does
(``contents.plan_weights``, ``contents.plan_videos``), so what it shows is what the archive would carry.
The file is named after the project and never replaces another one: a free name is chosen in the folder
(``Flowers.zip``, then ``Flowers (2).zip``).
"""

import re
from pathlib import Path

from continuous_learning.archive.contents import plan_videos, plan_weights
from continuous_learning.archive.media import version_weights
from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.plan import safe_name
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.versions.models import MODELS_FOLDER

ARCHIVE_SUFFIX = ".zip"
DEFAULT_STEM = "project"
STEM_MAX = 80
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')


def weights_preview(project_dir: Path, families: Families | None = None) -> JsonObject:
    """List the weights an export would add, version by version, with their licences.

    Args:
        project_dir: the project folder.
        families: the catalogue, for a card without licences; the in-tree one when None.

    Returns:
        ``{"versions": [{"version", "family", "name", "files", "licences", "research_only"}]}``, oldest
        version first; ``name`` is the name of the family per language (empty for one the catalogue lacks).
    """
    files: dict[str, list[str]] = {}
    for planned in plan_weights(project_dir):
        version, inside = planned.relative.split("/", 2)[1:]
        files.setdefault(version, []).append(inside)
    catalogue = families or Families()
    versions = [
        version_weights(project_dir / MODELS_FOLDER / version, names, catalogue)
        for version, names in sorted(files.items(), key=lambda item: int(item[0][1:]))
    ]
    return {"versions": [{**entry, "name": family_name(entry["family"], catalogue)} for entry in versions]}


def videos_preview(project_dir: Path) -> JsonObject:
    """Count the original videos an export would add, and their size.

    Args:
        project_dir: the project folder.

    Returns:
        ``{"count", "bytes"}`` (a video removed meanwhile is not counted).
    """
    count = size = 0
    for planned in plan_videos(project_dir):
        try:
            size += planned.path.stat().st_size
        except FileNotFoundError:
            continue
        count += 1
    return {"count": count, "bytes": size}


def family_name(family_id: str, families: Families) -> dict[str, str]:
    """Give the name of a family per language.

    Args:
        family_id: the family of a version.
        families: the catalogue.

    Returns:
        ``{"pt", "en"}``, or empty for a family the catalogue lacks.
    """
    try:
        return dict(families.get(family_id).name)
    except AppError:
        return {}


def archive_stem(name: str) -> str:
    """Make a file name from the name of a project.

    Args:
        name: the name of the project.

    Returns:
        The name without the characters a file name cannot hold, at most 80 characters and never a name
        Windows reserves (``CON``, ``NUL``...); ``project`` when nothing is left.
    """
    stem = _UNSAFE.sub(" ", name).strip().strip(".").strip()
    return safe_name(stem, DEFAULT_STEM, STEM_MAX)


def free_target(folder: Path, name: str) -> Path:
    """Choose the file of a new archive in a folder, never one that exists.

    Args:
        folder: the folder chosen.
        name: the name of the project.

    Returns:
        ``<folder>/<name>.zip``, or ``<name> (2).zip`` and on when it is taken.
    """
    stem = archive_stem(name)
    target = folder / f"{stem}{ARCHIVE_SUFFIX}"
    number = 2
    while target.exists():
        target = folder / f"{stem} ({number}){ARCHIVE_SUFFIX}"
        number += 1
    return target
