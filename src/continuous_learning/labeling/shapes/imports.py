"""The polygons and masks that came with an imported dataset."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import utc_now
from continuous_learning.labeling.classes.constants import HUMAN, IMPORT, KEPT, LABELED, REPLACED, SAME, SET
from continuous_learning.labeling.classes.filters import ensure_shape_type
from continuous_learning.labeling.classes.records import LabelRecord, ReferenceLabel, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import ImportedBoxes, ObjectImport, answer_of
from continuous_learning.labeling.shapes.mask_files import write_mask
from continuous_learning.labeling.shapes.shapes import (
    SHAPE_KINDS,
    ShapeInput,
    as_reference,
    merge_shapes,
    shape_signature,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import Project, require_type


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
        """Set the polygons and masks that came with an imported dataset (one image).

        As ``import_shape_batch`` for one image.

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
            AppError: the error ``import_shape_batch`` gives the image.
        """
        wanted = [ObjectImport(image_id, tuple(shapes), complete)]
        return answer_of(
            self.import_shape_batch(project_id, wanted, replace_existing, annotation_type=annotation_type)
        )

    def import_shape_batch(
        self,
        project_id: str,
        wanted: Sequence[ObjectImport[ShapeInput]],
        replace_existing: bool,
        *,
        annotation_type: str,
    ) -> dict[str, ImportedBoxes | AppError]:
        """Set the polygons and masks that came with an imported dataset: ``human``, ``via: import``.

        Works as ``import_box_batch``: an image that already has a different label keeps it unless
        ``replace_existing`` is True, nothing is written when the image already has these objects, objects of
        another kind are kept and a reference of the image moves into the label. The images are written side
        by side under the lock of the project (``_bulk_failures``): pass a batch of ``BULK_CHUNK`` or so.

        Args:
            project_id: the project id.
            wanted: the polygons and masks of each image, each image once.
            replace_existing: True to replace a different label, False to keep it.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            By image id, what was done (how many objects the image had and how many came) or why the image
            failed: ``TypeNotFound``, ``TypeNotAvailable``, ``ImageNotFound``, ``ClassNotFound``,
            ``ShapeInvalid``, ``ShapeDegenerate``, ``DamagedFile``, ``WriteFailed`` or ``DiskFull``.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        answers: dict[str, ImportedBoxes | AppError] = {}
        by_image = {item.image_id: item for item in wanted}
        change = partial(self._imported_shapes, annotation_type, replace_existing, by_image, answers)
        answers.update(self._bulk_failures(project_id, annotation_type, list(by_image), change))
        return answers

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
        """Keep the polygons and masks that came with an imported dataset to measure (one image).

        As ``import_shape_reference_batch`` for one image.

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
            AppError: the error ``import_shape_reference_batch`` gives the image.
        """
        wanted = [ObjectImport(image_id, tuple(shapes), complete)]
        return answer_of(
            self.import_shape_reference_batch(project_id, wanted, via, annotation_type=annotation_type)
        )

    def import_shape_reference_batch(
        self,
        project_id: str,
        wanted: Sequence[ObjectImport[ShapeInput]],
        via: str,
        *,
        annotation_type: str,
    ) -> dict[str, ImportedBoxes | AppError]:
        """Keep the polygons and masks that came with an imported dataset to measure, not to teach.

        Works as ``import_box_reference_batch``: the label of the image and its revision are not touched, the
        reference is never shown in Label nor taught, an image that already holds the same objects from an
        earlier import as examples gets no reference, and an image a person already labelled counts as seen
        from the start. The images are written as in ``import_shape_batch``.

        Args:
            project_id: the project id.
            wanted: the polygons and masks of each image, each image once.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            By image id, ``set``, ``replaced`` or ``same``, with the number of objects the reference held
            before and now; or why the image failed, as in ``import_shape_batch``.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        answers: dict[str, ImportedBoxes | AppError] = {}
        by_image = {item.image_id: item for item in wanted}
        change = partial(self._imported_shape_reference, annotation_type, via, by_image, answers)
        answers.update(self._bulk_failures(project_id, annotation_type, list(by_image), change))
        return answers

    def _imported_shapes(
        self,
        annotation_type: str,
        replace_existing: bool,
        wanted: Mapping[str, ObjectImport[ShapeInput]],
        answers: dict[str, ImportedBoxes | AppError],
        project: Project,
        record: ImageRecord,
        current: LabelRecord,
    ) -> tuple[LabelRecord | None, int]:
        """Give the new label of an image of ``import_shape_batch`` (a ``BulkChange``) and its answer.

        The mask files of the new label are written here, before the label.

        Args:
            annotation_type: the annotation type.
            replace_existing: True to replace a different label, False to keep it.
            wanted: the polygons and masks of each image, by image id.
            answers: what was done, by image id; the answer of this image is added.
            project: the project.
            record: the image.
            current: its label in the annotation type.

        Returns:
            The new label (None to leave it) and 0.

        Raises:
            The errors of ``_check_shapes`` and of ``shapes.merge_shapes``.
        """
        item = wanted[current.image_id]
        _check_shapes(project, annotation_type, item.objects)
        stamp = utc_now()
        others = tuple(shape for shape in current.objects if shape.get("kind") not in SHAPE_KINDS)
        incoming = [replace(shape, shape_id=None, source=HUMAN, via=IMPORT) for shape in item.objects]
        merged = merge_shapes(others, incoming, record.id, record.width, record.height, stamp)
        before, now = shape_signature(current.objects), shape_signature(merged.objects)
        if before == now and current.complete == item.complete:
            answers[item.image_id] = ImportedBoxes(SAME, len(before), len(now))
            return None, 0
        if current.state == LABELED and not replace_existing:
            answers[item.image_id] = ImportedBoxes(KEPT, len(before), len(now))
            return None, 0
        folder = self.projects.path_of(project.id)
        for name, data in merged.files.items():
            write_mask(folder, record.id, name, data)
        drawn = {str(shape["class"]) for shape in merged.objects if shape.get("kind") in SHAPE_KINDS}
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=merged.objects,
            complete=item.complete,
            absent=tuple(name for name in current.absent if name not in drawn),
            updated=stamp_of(HUMAN, stamp, IMPORT),
            reference=self._after_label(current.reference, IMPORT, stamp),
        )
        outcome = SET if current.state != LABELED else REPLACED
        answers[item.image_id] = ImportedBoxes(outcome, len(before), len(now))
        return changed, 0

    def _imported_shape_reference(
        self,
        annotation_type: str,
        via: str,
        wanted: Mapping[str, ObjectImport[ShapeInput]],
        answers: dict[str, ImportedBoxes | AppError],
        project: Project,
        record: ImageRecord,
        current: LabelRecord,
    ) -> tuple[LabelRecord | None, int]:
        """Give the new reference of an image of ``import_shape_reference_batch`` (a ``BulkChange``).

        The mask files of the new reference are written here, before the label; its answer goes in
        ``answers``.

        Args:
            annotation_type: the annotation type.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            wanted: the polygons and masks of each image, by image id.
            answers: what was done, by image id; the answer of this image is added.
            project: the project.
            record: the image.
            current: its label in the annotation type.

        Returns:
            The new label (None to leave it) and 0.

        Raises:
            The errors of ``_check_shapes`` and of ``shapes.merge_shapes``.
        """
        item = wanted[current.image_id]
        _check_shapes(project, annotation_type, item.objects)
        incoming = [replace(shape, shape_id=None) for shape in item.objects]
        merged = merge_shapes(current.objects, incoming, record.id, record.width, record.height, utc_now())
        fresh = {str(shape["id"]) for shape in merged.objects} - {
            str(shape["id"]) for shape in current.objects
        }
        objects = as_reference([shape for shape in merged.objects if str(shape["id"]) in fresh])
        signature = shape_signature(objects)
        before = current.reference
        old = 0 if before is None else len(before.objects)
        taught = tuple(shape for shape in current.objects if shape.get("via") == IMPORT)
        if (taught and shape_signature(taught) == signature and current.complete == item.complete) or (
            before is not None
            and shape_signature(before.objects) == signature
            and before.complete == item.complete
        ):
            answers[item.image_id] = ImportedBoxes(SAME, old, len(signature))
            return None, 0
        seen = None if before is None else before.seen_at
        if before is None and (current.objects or current.complete or current.absent):
            seen = utc_now()  # a person labelled it already: the pair counts from the start
        folder = self.projects.path_of(project.id)
        for name, data in merged.files.items():
            write_mask(folder, record.id, name, data)
        reference = ReferenceLabel("", utc_now(), via, seen, objects=objects, complete=item.complete)
        answers[item.image_id] = ImportedBoxes(SET if before is None else REPLACED, old, len(signature))
        return replace(current, reference=reference), 0


def _check_shapes(project: Project, annotation_type: str, shapes: Sequence[ShapeInput]) -> None:
    """Check the annotation type and the classes of the polygons and masks an import gives an image.

    Args:
        project: the project.
        annotation_type: the annotation type.
        shapes: the polygons and masks.

    Raises:
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
        ClassNotFound: if an object is not of a class of the annotation type.
    """
    require_type(project, annotation_type)
    ensure_shape_type(annotation_type)
    for class_id in dict.fromkeys(item.class_id for item in shapes):
        find(project, class_id, annotation_type)
