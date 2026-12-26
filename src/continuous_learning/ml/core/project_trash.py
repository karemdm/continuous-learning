"""The trash of deleted projects: list it, put a project back, or delete a copy for good.

A delete moves ``projects/<id>`` to ``trash/<id>-<stamp>`` (``Projects.delete``); the folder name is the id of
the copy. Restoring moves the folder back under its own id. Deleting a copy for good (and emptying the whole
trash, the ``trash`` kind of ``caches.py``) then deletes the originals, masks and thumbnails no project lists
any more, with their embeddings (``purge.free_store``); both wait until no job is queued or running
(``CacheBusy``), since an import copies a file before its index lists it. Nothing here gives a size.
"""

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from continuous_learning.core.errors_projects import TrashCopyNotFound
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.core import caches, cleanup, purge
from continuous_learning.projects.project_models import PROJECT_FILE, TRASH_FOLDER

# ``<project id>-<UTC stamp with microseconds>``, as ``Projects.delete`` names the folder.
COPY_NAME = re.compile(r"^(?P<project>[A-Za-z0-9_.-]+)-(?P<stamp>\d{8}T\d{12})$")
STAMP_FORMAT = "%Y%m%dT%H%M%S%f"


@dataclass(frozen=True)
class TrashedProject:
    """A deleted project in the trash.

    Attributes:
        id: the folder name, which names the copy.
        project_id: the id the project had in the list.
        name: its name (the project id when its file cannot be read).
        deleted_at: when it was deleted, ISO 8601 in UTC.
    """

    id: str
    project_id: str
    name: str
    deleted_at: str

    def to_json(self) -> JsonObject:
        """Turn the copy into its API form.

        Returns:
            ``id``, ``project_id``, ``name`` and ``deleted_at``.
        """
        return {
            "id": self.id,
            "project_id": self.project_id,
            "name": self.name,
            "deleted_at": self.deleted_at,
        }


def project_name(folder: Path, fallback: str) -> str:
    """Read the name of a project in the trash without changing its file.

    Args:
        folder: the copy.
        fallback: the name to give when the file cannot be read.

    Returns:
        The name, or ``fallback``.
    """
    try:
        name = json.loads((folder / PROJECT_FILE).read_text(encoding="utf-8")).get("name")
    except (OSError, ValueError, AttributeError):
        return fallback
    return name if isinstance(name, str) and name.strip() else fallback


def read_copy(folder: Path) -> TrashedProject | None:
    """Describe one folder of the trash.

    Args:
        folder: a child of the trash folder.

    Returns:
        The copy, or None for anything a delete did not write (a file, a link, another name).
    """
    match = COPY_NAME.match(folder.name)
    if match is None or caches.is_link(folder) or not folder.is_dir():
        return None
    try:
        stamp = datetime.strptime(match["stamp"], STAMP_FORMAT).replace(tzinfo=UTC)
    except ValueError:
        return None
    project_id = match["project"]
    deleted_at = stamp.isoformat(timespec="seconds").replace("+00:00", "Z")
    return TrashedProject(folder.name, project_id, project_name(folder, project_id), deleted_at)


def list_trash(root: Path) -> list[TrashedProject]:
    """List the deleted projects, the last deleted first.

    Args:
        root: the workspace.

    Returns:
        The copies in the trash.
    """
    folder = root / TRASH_FOLDER
    if not folder.is_dir() or caches.is_link(folder):
        return []
    found = [read_copy(child) for child in folder.iterdir()]
    return sorted(
        (item for item in found if item is not None),
        key=lambda item: (item.deleted_at, item.id),
        reverse=True,
    )


def find_copy(root: Path, copy_id: str) -> TrashedProject:
    """Find one copy of the trash by its id, or by the id its project had when only one copy has it.

    Args:
        root: the workspace.
        copy_id: the folder name, or the project id.

    Returns:
        The copy.

    Raises:
        TrashCopyNotFound: if the trash holds no such copy, or the project id names several.
    """
    copies = list_trash(root)
    found = [item for item in copies if item.id == copy_id] or [
        item for item in copies if item.project_id == copy_id
    ]
    if len(found) != 1:
        raise TrashCopyNotFound(copy_id)
    return found[0]


def restore(root: Path, images: Images, copy_id: str, name: str | None = None) -> JsonObject:
    """Put a deleted project back in the list, under its own id.

    Args:
        root: the workspace.
        images: the image store.
        copy_id: the copy.
        name: the name to restore it under, or None for the name it had.

    Returns:
        ``{"id": project id, "name": name}``.

    Raises:
        TrashCopyNotFound: if the trash holds no such copy.
        ProjectInList: if a project with the id is in the list again.
        NameEmpty: if ``name`` is empty.
        NameTooLong: if ``name`` is too long.
        NameTaken: if another project has the name (its own, or ``name``).
    """
    item = find_copy(root, copy_id)
    kept = images.projects.restore(root / TRASH_FOLDER / item.id, item.project_id, name)
    return {"id": item.project_id, "name": kept}


def delete_copy(scheduler: Scheduler, root: Path, images: Images, copy_id: str) -> None:
    """Delete one copy for good, with the store files no project lists any more.

    Args:
        scheduler: the job queue.
        root: the workspace.
        images: the image store.
        copy_id: the copy.

    Raises:
        TrashCopyNotFound: if the trash holds no such copy.
        CacheBusy: if a job is queued or running (nothing is deleted then).
        WriteFailed: if another program keeps a file of the copy open (the copy stays in the trash).
    """
    item = find_copy(root, copy_id)
    with cleanup.idle(scheduler):
        purge.remove_for_good(root / TRASH_FOLDER / item.id)
        purge.free_store(root, images)
