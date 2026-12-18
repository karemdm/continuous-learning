"""The images a project moved to its trash: ``<project>/image_trash.json``, next to ``images.json``.

A trashed image is not listed by the project any more, but its record, its labels and its files are kept, so
it can be restored. The file has the shape of ``images.json`` with a ``deleted`` time on each entry::

    {"format_version": 1, "images": {"<id>": {"name": ..., "ext": ..., "deleted": "<iso>"}}}

The store counts these entries as images in use (a file a trash still holds is never freed by another
project), and an empty trash leaves no file.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.projects.image_records import FORMAT_VERSION, ImageRecord

TRASH_FILE = "image_trash.json"


@dataclass(frozen=True)
class Trashed:
    """An image in the trash of a project.

    Attributes:
        record: the image as the project listed it.
        deleted: when it was moved to the trash, ISO 8601 UTC.
        place: its task id and an image that stayed in its job (``Tasks.places``), or None when it was in
            no task.
    """

    record: ImageRecord
    deleted: str
    place: tuple[int, str] | None = None


def place_of(value: JsonObject) -> tuple[int, str] | None:
    """Read where a trashed image was.

    Args:
        value: its entry.

    Returns:
        Its task id and an image that stayed in its job, or None when the entry has none (it was in no
        task, or it was saved before the trash kept it).

    Raises:
        TypeError: if the place is not a list.
        ValueError: if it is not a task id and an image id.
    """
    place = value.get("place") or []
    if not isinstance(place, list):
        raise TypeError("place")
    if not place:
        return None
    task_id, anchor = place
    return int(task_id), str(anchor)


def read_trash(folder: Path) -> dict[str, Trashed]:
    """Read the trash of a project.

    Args:
        folder: the project folder.

    Returns:
        The entries by image id, oldest first; empty when the project has no trash file.

    Raises:
        DamagedFile: if the file cannot be read or has not the expected shape.
    """
    path = folder / TRASH_FILE
    if not path.is_file():
        return {}
    data = read_json(path, FORMAT_VERSION)
    try:
        return {
            key: Trashed(ImageRecord.from_json(key, value), str(value["deleted"]), place_of(value))
            for key, value in data["images"].items()
        }
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise DamagedFile(path) from error


def write_trash(folder: Path, entries: Mapping[str, Trashed]) -> None:
    """Write the trash of a project; an empty trash removes the file.

    Args:
        folder: the project folder.
        entries: the images in the trash.
    """
    path = folder / TRASH_FILE
    if not entries:
        path.unlink(missing_ok=True)
        return
    images: JsonObject = {
        key: {**item.record.to_json(), "deleted": item.deleted, "place": list(item.place or [])}
        for key, item in entries.items()
    }
    write_json(path, {"format_version": FORMAT_VERSION, "images": images})
