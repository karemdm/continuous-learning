"""Ignored geometry issues: "Ignore this" on an object, remembered until the person takes it back.

Ignoring is not a label: it never changes what a model learns or measures, and no reader that learns, measures
or counts reads it. It belongs to one object (its id in the label of an image, in one annotation type) and
hides every finding of the geometry checks (``labeling/checks``) about it. The ignores are stored in
``<project>/geometry_ignores.json``::

    {"format_version": 1,
     "ignored": {"<type>": {"<image id>": {"<object id>": {"at": "<time>"}}}}}

The file is written atomically; no ignores, no file. An ignore of an object that was deleted since stays
harmless (the object id is never used again in the label). Deleting an image for good removes its ignores
(``discard``, a removal listener); moving it to the trash keeps them.
"""

from collections.abc import Iterable

from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.side_files import SideFile, SideFormat
from continuous_learning.projects.projects import Projects

IGNORES_FILE = "geometry_ignores.json"
FORMAT_VERSION = 1

Ignored = dict[str, dict[str, dict[str, str]]]  # image id -> object id -> time


class GeometryIgnores:
    """The ignored geometry issues of every project of a workspace; one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._file = SideFile(projects, IGNORE_FORMAT)

    def ignored(self, project_id: str, annotation_type: str) -> dict[str, frozenset[str]]:
        """Give the ignored objects of an annotation type.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The ids of the ignored objects, by image id.
        """
        found = self._file.load(project_id).get(annotation_type, {})
        return {image: frozenset(objects) for image, objects in found.items() if objects}

    def ignore(self, project_id: str, annotation_type: str, image_id: str, object_id: str) -> bool:
        """Ignore the issues of an object (it keeps the time of the first ignore).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_id: the image id.
            object_id: the object id; the caller keeps to ids the label lists.

        Returns:
            True when the object was not ignored before.
        """
        with self.projects.lock(project_id):
            found = self._file.load(project_id)
            objects = found.setdefault(annotation_type, {}).setdefault(image_id, {})
            if object_id in objects:
                return False
            objects[object_id] = {"at": utc_now()}
            self._file.save(project_id, found)
            return True

    def unignore(self, project_id: str, annotation_type: str, image_id: str, object_id: str) -> bool:
        """Take the ignore off an object.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_id: the image id.
            object_id: the object id.

        Returns:
            True when the object was ignored.
        """
        with self.projects.lock(project_id):
            found = self._file.load(project_id)
            objects = found.get(annotation_type, {}).get(image_id, {})
            if object_id not in objects:
                return False
            del objects[object_id]
            self._file.save(project_id, found)
            return True

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget the ignores of images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without ignores are ignored.
        """
        self._file.discard(project_id, image_ids)


def _parse(data: JsonObject) -> dict[str, Ignored]:
    """Read the ignores from the content of the file.

    Args:
        data: the JSON object of the file.

    Returns:
        The ignores by annotation type.
    """
    return {
        str(kind): {
            str(image): {str(obj): {"at": str(item["at"])} for obj, item in objects.items()}
            for image, objects in images.items()
        }
        for kind, images in data["ignored"].items()
    }


def _dump(found: dict[str, Ignored]) -> JsonObject | None:
    """Give the content of the file, leaving out empty entries.

    Args:
        found: the ignores.

    Returns:
        ``ignored``; None when nothing is ignored (the file is removed).
    """
    pruned = {
        kind: {image: objects for image, objects in images.items() if objects}
        for kind, images in found.items()
    }
    pruned = {kind: images for kind, images in pruned.items() if images}
    return {"ignored": pruned} if pruned else None


def _copy(found: dict[str, Ignored]) -> dict[str, Ignored]:
    """Copy the ignores so the caller may change them.

    Args:
        found: the ignores.

    Returns:
        A copy.
    """
    return {
        kind: {image: {obj: dict(item) for obj, item in objects.items()} for image, objects in images.items()}
        for kind, images in found.items()
    }


def _forget(found: dict[str, Ignored], gone: set[str]) -> bool:
    """Drop the ignores of images deleted for good.

    Args:
        found: the ignores, changed in place.
        gone: the ids of the images.

    Returns:
        True when an image had ignores.
    """
    changed = False
    for images in found.values():
        for image in gone & images.keys():
            del images[image]
            changed = True
    return changed


IGNORE_FORMAT: SideFormat[dict[str, Ignored]] = SideFormat(
    IGNORES_FILE, FORMAT_VERSION, _parse, _dump, _copy, dict, _forget
)
