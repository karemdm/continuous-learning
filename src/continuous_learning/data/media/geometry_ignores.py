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
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.media.side_files import refuse_unreadable
from continuous_learning.projects.projects import Projects

IGNORES_FILE = "geometry_ignores.json"
FORMAT_VERSION = 1

Ignored = dict[str, dict[str, dict[str, str]]]  # image id -> object id -> time


class GeometryIgnores:
    """The ignored geometry issues of every project of a workspace; one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects

    def ignored(self, project_id: str, annotation_type: str) -> dict[str, frozenset[str]]:
        """Give the ignored objects of an annotation type.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The ids of the ignored objects, by image id.
        """
        found = self._load(project_id).get(annotation_type, {})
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
            found = self._load(project_id)
            objects = found.setdefault(annotation_type, {}).setdefault(image_id, {})
            if object_id in objects:
                return False
            objects[object_id] = {"at": utc_now()}
            self._write(project_id, found)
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
            found = self._load(project_id)
            objects = found.get(annotation_type, {}).get(image_id, {})
            if object_id not in objects:
                return False
            del objects[object_id]
            self._write(project_id, found)
            return True

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget the ignores of images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without ignores are ignored.
        """
        gone = set(image_ids)
        with self.projects.lock(project_id):
            found = self._load(project_id)
            kept = {
                kind: {image: objects for image, objects in images.items() if image not in gone}
                for kind, images in found.items()
            }
            if kept != found:
                self._write(project_id, kept)

    def _path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/geometry_ignores.json``.
        """
        return self.projects.path_of(project_id) / IGNORES_FILE

    def _load(self, project_id: str) -> dict[str, Ignored]:
        """Read the ignores of a project.

        Args:
            project_id: the project id.

        Returns:
            A copy the caller may change; empty when the project has no file or it cannot be read (an ignore
            never decides what a model learns, so nothing is lost).
        """
        path = self._path(project_id)
        if not path.is_file():
            return {}
        try:
            data = read_json(path, FORMAT_VERSION)
            return {
                str(kind): {
                    str(image): {str(obj): {"at": str(item["at"])} for obj, item in objects.items()}
                    for image, objects in images.items()
                }
                for kind, images in data["ignored"].items()
            }
        except (AppError, KeyError, TypeError, ValueError, AttributeError):
            return {}

    def _write(self, project_id: str, found: dict[str, Ignored]) -> None:
        """Write the file of a project, leaving out empty entries; no ignores, no file.

        Args:
            project_id: the project id.
            found: the ignores.

        Raises:
            DamagedFile: if the file on disk cannot be read (it is kept as it is).
            UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
        """
        path = self._path(project_id)
        refuse_unreadable(path, FORMAT_VERSION)
        pruned = {
            kind: {image: objects for image, objects in images.items() if objects}
            for kind, images in found.items()
        }
        pruned = {kind: images for kind, images in pruned.items() if images}
        if not pruned:
            path.unlink(missing_ok=True)
            return
        data: JsonObject = {"format_version": FORMAT_VERSION, "ignored": pruned}
        write_json(path, data)
