"""The polygons and masks that came with an imported dataset."""

from collections.abc import Sequence
from dataclasses import replace

from continuous_learning.core.errors import (
    ImageNotFound,
)
from continuous_learning.core.workspace import now_iso
from continuous_learning.labeling.classes.constants import HUMAN, IMPORT, KEPT, LABELED, REPLACED, SAME, SET
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.classes.records import ReferenceLabel, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import ImportedBoxes
from continuous_learning.labeling.shapes.mask_files import write_mask
from continuous_learning.labeling.shapes.shapes import (
    SHAPE_KINDS,
    ShapeInput,
    as_reference,
    merge_shapes,
    shape_signature,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.projects import (
    require_type,
)


class ShapeImports(LabelStore):
    """The polygons and masks that came with an imported dataset."""

    def import_shapes(
        self,
        project_id: str,
        image_id: str,
        shapes: Sequence[ShapeInput],
        complete: bool,
        replace_existing: bool,
        *,
        annotation_type: str,
    ) -> ImportedBoxes:
        """Set the polygons and masks that came with an imported dataset: ``human``, ``via: import``.

        Works as ``import_boxes``: an image that already has a different label keeps it unless
        ``replace_existing`` is True, nothing is written when the image already has these objects, objects of
        another kind are kept and a reference of the image moves into the label.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: the polygons and masks (new objects: no id), in display order.
            complete: True when the dataset says every object of the image is drawn (``complete``).
            replace_existing: True to replace a different label, False to keep it.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            What was done, how many objects the image had and how many came.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if an object is not of a class of the annotation type.
            ShapeInvalid: if an object is not a good polygon or mask.
            ShapeDegenerate: if an object has no area.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            width, height = self._shape_image(project_id, image_id, shapes, annotation_type)
            stored, current = self._checked(project_id, image_id, annotation_type, None)
            stamp = now_iso()
            others = tuple(item for item in current.objects if item.get("kind") not in SHAPE_KINDS)
            incoming = [replace(item, shape_id=None, source=HUMAN, via=IMPORT) for item in shapes]
            merged = merge_shapes(others, incoming, image_id, width, height, stamp)
            before = shape_signature(current.objects)
            now = shape_signature(merged.objects)
            if before == now and current.complete == complete:
                return ImportedBoxes(SAME, len(before), len(now))
            if current.state == LABELED and not replace_existing:
                return ImportedBoxes(KEPT, len(before), len(now))
            folder = self.projects.path_of(project_id)
            for name, data in merged.files.items():
                write_mask(folder, image_id, name, data)
            drawn = {str(item["class"]) for item in merged.objects if item.get("kind") in SHAPE_KINDS}
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=merged.objects,
                complete=complete,
                absent=tuple(item for item in current.absent if item not in drawn),
                updated=stamp_of(HUMAN, stamp, IMPORT),
                reference=self._after_label(current.reference, IMPORT, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return ImportedBoxes(SET if current.state != LABELED else REPLACED, len(before), len(now))

    def import_shape_reference(
        self,
        project_id: str,
        image_id: str,
        shapes: Sequence[ShapeInput],
        complete: bool,
        via: str,
        *,
        annotation_type: str,
    ) -> ImportedBoxes:
        """Keep the polygons and masks that came with an imported dataset to measure, not to teach.

        Works as ``import_box_reference``: the label of the image and its revision are not touched, the
        reference is never shown in Label nor taught, an image that already holds the same objects from an
        earlier import as examples gets no reference, and an image a person already labelled counts as seen
        from the start.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: the polygons and masks (new objects: no id).
            complete: True when the dataset says every object of the image is drawn.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            ``set``, ``replaced`` or ``same``, with the number of objects the reference held before and now.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if an object is not of a class of the annotation type.
            ShapeInvalid: if an object is not a good polygon or mask.
            ShapeDegenerate: if an object has no area.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            width, height = self._shape_image(project_id, image_id, shapes, annotation_type)
            stored = self._read(project_id, image_id)
            current = stored.record(annotation_type)
            incoming = [replace(item, shape_id=None) for item in shapes]
            merged = merge_shapes(current.objects, incoming, image_id, width, height, now_iso())
            fresh = {str(item["id"]) for item in merged.objects} - {
                str(item["id"]) for item in current.objects
            }
            objects = as_reference([item for item in merged.objects if str(item["id"]) in fresh])
            wanted = shape_signature(objects)
            before = current.reference
            old = 0 if before is None else len(before.objects)
            taught = tuple(item for item in current.objects if item.get("via") == IMPORT)
            if taught and shape_signature(taught) == wanted and current.complete == complete:
                return ImportedBoxes(SAME, old, len(wanted))
            if (
                before is not None
                and shape_signature(before.objects) == wanted
                and before.complete == complete
            ):
                return ImportedBoxes(SAME, old, len(wanted))
            seen = None if before is None else before.seen_at
            if before is None and (current.objects or current.complete or current.absent):
                seen = now_iso()  # a person labelled it already: the pair counts from the start
            folder = self.projects.path_of(project_id)
            for name, data in merged.files.items():
                write_mask(folder, image_id, name, data)
            reference = ReferenceLabel("", now_iso(), via, seen, objects=objects, complete=complete)
            self._store(
                project_id, stored.with_record(replace(current, reference=reference)), annotation_type
            )
            return ImportedBoxes(SET if before is None else REPLACED, old, len(wanted))

    def _shape_image(
        self, project_id: str, image_id: str, shapes: Sequence[ShapeInput], annotation_type: str
    ) -> tuple[int, int]:
        """Check an import of polygons and masks (the caller holds the lock) and give the size of the image.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: the polygons and masks.
            annotation_type: the annotation type.

        Returns:
            The width and height of the image in pixels.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if an object is not of a class of the annotation type.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        ensure_shape_type(annotation_type)
        for class_id in dict.fromkeys(item.class_id for item in shapes):
            find(project, class_id, annotation_type)
        record = self.images.load(project_id).get(image_id)
        if record is None:
            raise ImageNotFound(image_id)
        return record.width, record.height
