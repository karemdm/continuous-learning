"""Give the objects (boxes, polygons, masks) of one class another class, image by image.

Used to empty a class before deleting it in an annotation type of objects. Each image is its own write: the
objects of the class take the new class (an object a model suggested and a person accepted becomes
``corrected``, as when a person changes its class by hand), the new class is no longer marked absent on the
image, and the ``complete`` mark, the other objects, the suggestions and the reference stay as they are.
"""

from collections.abc import Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import FROM_MODEL
from continuous_learning.labeling.classes.constants import CORRECTED, HUMAN, OBJECT_TYPES
from continuous_learning.labeling.classes.records import LabelRecord, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import BulkReport
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import Project, require_type


def moved_object(item: JsonObject, to_id: str, stamp: str) -> JsonObject:
    """Give an object its new class with the provenance of an edit.

    Args:
        item: the object as stored.
        to_id: the new class.
        stamp: the time of the change.

    Returns:
        A copy with the new class, ``corrected`` when a model gave it, and the new time.
    """
    source = str(item.get("source"))
    return {**item, "class": to_id, "source": CORRECTED if source in FROM_MODEL else source, "at": stamp}


def with_class_moved(current: LabelRecord, from_id: str, to_id: str, stamp: str) -> tuple[LabelRecord, int]:
    """Move the objects of one class of a label to another class.

    Args:
        current: the label of the image in the annotation type.
        from_id: the class to empty.
        to_id: the class to give.
        stamp: the time of the change.

    Returns:
        The new label (the same one when no object had the class) and the number of objects moved.
    """
    moved = sum(1 for item in current.objects if item.get("class") == from_id)
    if moved == 0:
        return current, 0
    objects = tuple(
        moved_object(item, to_id, stamp) if item.get("class") == from_id else item for item in current.objects
    )
    changed = replace(
        current,
        rev=current.rev + 1,
        objects=objects,
        absent=tuple(class_id for class_id in current.absent if class_id != to_id),
        updated=stamp_of(HUMAN, stamp, None),
    )
    return changed, moved


class ObjectMoves(LabelStore):
    """Move the objects of one class to another class over a selection of images."""

    def move_objects(
        self,
        project_id: str,
        image_ids: Sequence[str],
        from_id: str,
        to_id: str,
        *,
        annotation_type: str,
    ) -> BulkReport:
        """Give the objects of one class another class on a selection of images, as a person.

        Args:
            project_id: the project id.
            image_ids: the images; repeated ids count once, and an image without an object of the class is
                left as it is.
            from_id: the class to empty.
            to_id: the class to give; it must differ from ``from_id``.
            annotation_type: the annotation type; its label must be a set of objects.

        Returns:
            The ids that changed, the ones that failed with the reason, and in ``boxes`` the number of
            objects moved.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of objects.
            ClassNotFound: if either class is not a class of the annotation type.
            InvalidRequest: if both classes are the same.
        """
        if from_id == to_id:
            raise InvalidRequest("class_id")
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        if annotation_type not in OBJECT_TYPES:
            raise TypeNotAvailable(annotation_type, ", ".join(sorted(OBJECT_TYPES)))
        find(project, from_id, annotation_type)
        find(project, to_id, annotation_type)
        change = partial(self._moved, annotation_type=annotation_type, from_id=from_id, to_id=to_id)
        return self._bulk(project_id, annotation_type, image_ids, change, unchanged_updated=False)

    @staticmethod
    def _moved(
        project: Project,
        _record: ImageRecord,
        current: LabelRecord,
        *,
        annotation_type: str,
        from_id: str,
        to_id: str,
    ) -> tuple[LabelRecord | None, int]:
        """Move the objects of one class of one image (a ``BulkChange`` of ``move_objects``).

        Args:
            project: the project.
            _record: the image (not needed).
            current: its label in the annotation type.
            annotation_type: the annotation type.
            from_id: the class to empty.
            to_id: the class to give.

        Returns:
            The new label (None when no object has the class) and the number of objects moved.

        Raises:
            ClassNotFound: if a class was deleted meanwhile.
        """
        find(project, from_id, annotation_type)
        find(project, to_id, annotation_type)
        changed, moved = with_class_moved(current, from_id, to_id, utc_now())
        return (changed if moved > 0 else None), moved
