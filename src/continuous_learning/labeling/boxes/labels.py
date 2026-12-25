"""The boxes of an image: setting them, the dataset view and the boxes that came with an import."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import AbsentHasBoxes, NoReference
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    BoxInput,
    dataset_item,
    flags_of,
    merge_boxes,
    object_signature,
    reference_objects,
    same_boxes,
)
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    HUMAN,
    IMPORT,
    KEPT,
    LABELED,
    REPLACED,
    REVIEWED_SOURCES,
    SAME,
    SET,
)
from continuous_learning.labeling.classes.filters import clean_source, ensure_box_type
from continuous_learning.labeling.classes.records import LabelRecord, ReferenceLabel, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import ImportedBoxes, ObjectImport, answer_of
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import DETECTION, Project, require_type


class BoxLabels(LabelStore):
    """The boxes of an image: setting them, the dataset view and the boxes that came with an import."""

    def set_boxes(
        self,
        project_id: str,
        image_id: str,
        boxes: Sequence[BoxInput],
        rev: int,
        *,
        complete: bool = False,
        absent: Sequence[str] = (),
        annotation_type: str = DETECTION,
    ) -> LabelRecord:
        """Save the boxes of an image with its ``complete`` mark and the classes marked absent.

        The request carries the whole state of the image after an edit (see ``boxes.merge_boxes`` for how
        each box keeps its provenance). The classes of the image, its suggestions and its reference are not
        touched.

        Args:
            project_id: the project id.
            image_id: the image id.
            boxes: every box of the image, in display order.
            rev: the revision of the label in the annotation type that the client saw (0 when it had none).
            complete: True when every object of every class is drawn.
            absent: class ids marked "not here"; none of them may have a box on the image.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            The label as written, with the next revision; when nothing changed it is returned as it is (no
            write, same revision).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if a box or an absent class is not a class of the annotation type.
            InvalidProvenance: if a new box has a provenance that cannot be a label.
            BoxInvalid: if a box is not four finite numbers or an id is used twice.
            BoxDegenerate: if a box has no area.
            BoxOutside: if a box lies outside the image.
            AbsentHasBoxes: if a class marked absent has a box on the image.
            LabelConflict: if ``rev`` is not the current revision; the error carries the current label.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            ensure_box_type(annotation_type)
            for item in boxes:
                find(project, item.class_id, annotation_type)
                clean_source(item.source)
            wanted_absent = tuple(dict.fromkeys(absent))
            for class_id in wanted_absent:
                find(project, class_id, annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = utc_now()
            objects = merge_boxes(current.objects, boxes, record.width, record.height, stamp)
            drawn = {str(item.get("class")) for item in objects if item.get("kind") == BOX}
            for class_id in wanted_absent:
                if class_id in drawn:
                    raise AbsentHasBoxes(class_id)
            if (objects, complete, wanted_absent) == (current.objects, current.complete, current.absent):
                return current  # nothing changed: no write
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=objects,
                complete=complete,
                absent=wanted_absent,
                updated=stamp_of(HUMAN, stamp, None),
                reference=self._after_label(current.reference, None, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def import_boxes(
        self,
        project_id: str,
        image_id: str,
        boxes: Sequence[BoxInput],
        complete: bool,
        replace_existing: bool,
        *,
        annotation_type: str = DETECTION,
    ) -> ImportedBoxes:
        """Set the boxes that came with an imported dataset: ``human``, ``via: import`` (one image).

        As ``import_box_batch`` for one image.

        Args:
            project_id: the project id.
            image_id: the image id.
            boxes: the boxes, ``bbox`` relative to the image (see ``boxes.clean_import``).
            complete: True when the dataset says every object of the image is drawn (``complete``).
            replace_existing: True to replace a different label, False to keep it.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            What was done, how many boxes the image had and how many came.

        Raises:
            ProjectNotFound: if there is no such project.
            AppError: the error ``import_box_batch`` gives the image.
        """
        wanted = [ObjectImport(image_id, tuple(boxes), complete)]
        return answer_of(
            self.import_box_batch(project_id, wanted, replace_existing, annotation_type=annotation_type)
        )

    def import_box_batch(
        self,
        project_id: str,
        wanted: Sequence[ObjectImport[BoxInput]],
        replace_existing: bool,
        *,
        annotation_type: str = DETECTION,
    ) -> dict[str, ImportedBoxes | AppError]:
        """Set the boxes that came with an imported dataset: ``human``, ``via: import``.

        An image that already has a label (boxes, ``complete`` or ``absent``) different from this one keeps
        it unless ``replace_existing`` is True; the answer says which of the two happened so the import report
        can list the conflicts. Nothing is written when the image already has these boxes, up to a pixel of
        rounding (``boxes.same_boxes``). Objects of another kind are kept; a class marked absent that now has
        a box is unmarked; a reference of the image moves into the label (it is dropped).

        The images are written side by side under the lock of the project (``_bulk_failures``): pass a batch
        of ``BULK_CHUNK`` or so.

        Args:
            project_id: the project id.
            wanted: the boxes of each image, each image once; ``bbox`` relative to the image, clamped here,
                and they must be good (see ``boxes.clean_import``).
            replace_existing: True to replace a different label, False to keep it.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            By image id, what was done (how many boxes the image had and how many came) or why the image
            failed: ``TypeNotFound``, ``TypeNotAvailable``, ``ImageNotFound``, ``ClassNotFound``,
            ``BoxInvalid``, ``BoxDegenerate``, ``BoxOutside``, ``DamagedFile``, ``WriteFailed`` or
            ``DiskFull``.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        answers: dict[str, ImportedBoxes | AppError] = {}
        by_image = {item.image_id: item for item in wanted}
        change = partial(self._imported_boxes, annotation_type, replace_existing, by_image, answers)
        answers.update(self._bulk_failures(project_id, annotation_type, list(by_image), change))
        return answers

    def import_box_reference(
        self,
        project_id: str,
        image_id: str,
        boxes: Sequence[BoxInput],
        complete: bool,
        via: str,
        *,
        annotation_type: str = DETECTION,
    ) -> ImportedBoxes:
        """Keep the boxes that came with an imported dataset to measure, not to teach (one image).

        As ``import_box_reference_batch`` for one image.

        Args:
            project_id: the project id.
            image_id: the image id.
            boxes: the boxes, ``bbox`` relative to the image (see ``boxes.clean_import``).
            complete: True when the dataset says every object of the image is drawn.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            ``set``, ``replaced`` or ``same``, with the number of boxes the reference held before and now.

        Raises:
            ProjectNotFound: if there is no such project.
            AppError: the error ``import_box_reference_batch`` gives the image.
        """
        wanted = [ObjectImport(image_id, tuple(boxes), complete)]
        return answer_of(
            self.import_box_reference_batch(project_id, wanted, via, annotation_type=annotation_type)
        )

    def import_box_reference_batch(
        self,
        project_id: str,
        wanted: Sequence[ObjectImport[BoxInput]],
        via: str,
        *,
        annotation_type: str = DETECTION,
    ) -> dict[str, ImportedBoxes | AppError]:
        """Keep the boxes that came with an imported dataset to measure, not to teach.

        The label of the image (its boxes, ``complete``, ``absent``) and its revision are not touched, and
        the reference is never shown in Label nor read by the dataset view of the boxes. An image that already
        holds the same boxes from an earlier import as examples gets no reference (it is not both). A
        reference with other boxes is replaced and its ``seen_at`` is kept; an image a person already labelled
        counts as seen from the start. The images are written as in ``import_box_batch``.

        Args:
            project_id: the project id.
            wanted: the boxes of each image, each image once (see ``boxes.clean_import``).
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            By image id, ``set`` (a reference was written), ``replaced`` (it replaced another one) or ``same``
            (nothing was written), with the number of boxes the reference held before and now; or why the
            image failed, as in ``import_box_batch``.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        answers: dict[str, ImportedBoxes | AppError] = {}
        by_image = {item.image_id: item for item in wanted}
        change = partial(self._imported_box_reference, annotation_type, via, by_image, answers)
        answers.update(self._bulk_failures(project_id, annotation_type, list(by_image), change))
        return answers

    def _imported_boxes(
        self,
        annotation_type: str,
        replace_existing: bool,
        wanted: Mapping[str, ObjectImport[BoxInput]],
        answers: dict[str, ImportedBoxes | AppError],
        project: Project,
        record: ImageRecord,
        current: LabelRecord,
    ) -> tuple[LabelRecord | None, int]:
        """Give the new label of an image of ``import_box_batch`` (a ``BulkChange``) and its answer.

        Args:
            annotation_type: the annotation type.
            replace_existing: True to replace a different label, False to keep it.
            wanted: the boxes of each image, by image id.
            answers: what was done, by image id; the answer of this image is added.
            project: the project.
            record: the image.
            current: its label in the annotation type.

        Returns:
            The new label (None to leave it) and 0.

        Raises:
            The errors of ``_check_boxes`` and of ``boxes.merge_boxes``.
        """
        item = wanted[current.image_id]
        _check_boxes(project, annotation_type, item.objects)
        stamp = utc_now()
        others = tuple(box for box in current.objects if box.get("kind") != BOX)
        incoming = [replace(box, box_id=None, source=HUMAN, via=IMPORT) for box in item.objects]
        objects = merge_boxes(others, incoming, record.width, record.height, stamp)
        before, now = len(object_signature(current.objects)), len(object_signature(objects))
        if (
            same_boxes(current.objects, objects, record.width, record.height)
            and current.complete == item.complete
        ):
            answers[item.image_id] = ImportedBoxes(SAME, before, now)
            return None, 0
        if current.state == LABELED and not replace_existing:
            answers[item.image_id] = ImportedBoxes(KEPT, before, now)
            return None, 0
        drawn = {str(box["class"]) for box in objects if box.get("kind") == BOX}
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=objects,
            complete=item.complete,
            absent=tuple(name for name in current.absent if name not in drawn),
            updated=stamp_of(HUMAN, stamp, IMPORT),
            reference=self._after_label(current.reference, IMPORT, stamp),
        )
        answers[item.image_id] = ImportedBoxes(SET if current.state != LABELED else REPLACED, before, now)
        return changed, 0

    def _imported_box_reference(
        self,
        annotation_type: str,
        via: str,
        wanted: Mapping[str, ObjectImport[BoxInput]],
        answers: dict[str, ImportedBoxes | AppError],
        project: Project,
        record: ImageRecord,
        current: LabelRecord,
    ) -> tuple[LabelRecord | None, int]:
        """Give the new reference of an image of ``import_box_reference_batch`` (a ``BulkChange``).

        Args:
            annotation_type: the annotation type.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            wanted: the boxes of each image, by image id.
            answers: what was done, by image id; the answer of this image is added.
            project: the project.
            record: the image.
            current: its label in the annotation type.

        Returns:
            The new label (None to leave it) and 0.

        Raises:
            The errors of ``_check_boxes`` and of ``boxes.reference_objects``.
        """
        item = wanted[current.image_id]
        _check_boxes(project, annotation_type, item.objects)
        objects = reference_objects(item.objects, record.width, record.height)
        signature = object_signature(objects)
        before = current.reference
        old = 0 if before is None else len(before.objects)
        same = ImportedBoxes(SAME, old, len(signature))
        taught = tuple(box for box in current.objects if box.get("via") == IMPORT)
        if taught and object_signature(taught) == signature and current.complete == item.complete:
            answers[item.image_id] = same
            return None, 0
        if (
            before is not None
            and object_signature(before.objects) == signature
            and before.complete == item.complete
        ):
            answers[item.image_id] = same
            return None, 0
        seen = None if before is None else before.seen_at
        if before is None and (current.objects or current.complete or current.absent):
            seen = utc_now()  # a person labelled it already: the pair counts from the start
        reference = ReferenceLabel("", utc_now(), via, seen, objects=objects, complete=item.complete)
        answers[item.image_id] = ImportedBoxes(SET if before is None else REPLACED, old, len(signature))
        return replace(current, reference=reference), 0

    def pending_box_suggestions(
        self, project_id: str, annotation_type: str, only: Sequence[str] | None = None
    ) -> list[tuple[str, tuple[JsonObject, ...]]]:
        """Read the suggested boxes of the images pending review (an image kept to measure is never in it).

        Args:
            project_id: the project id.
            annotation_type: the annotation type of boxes.
            only: when given, only these image ids (a task or a job); ids the project does not have are
                skipped.

        Returns:
            ``[(image_id, suggestions)]`` in import order, the suggestions of kind ``box`` in review order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
        """
        return self._pending_suggestions(project_id, annotation_type, only, frozenset({"box"}))

    def box_dataset(
        self, project_id: str, include_batch_accepted: bool = False, *, annotation_type: str = DETECTION
    ) -> list[JsonObject]:
        """Give the dataset view of an annotation type of boxes: what a family learns from (no paths yet).

        Each line is ``dataset_item`` of one image: its support boxes, ``complete`` and ``absent``. Only the
        images marked complete are read (the index tells which): Complete (every object is drawn) and No
        object (complete with no box). An In progress image (boxes or an absent mark, not complete) may miss
        objects, which would be taught as background, so it is left out, and so is an image with no label.
        Reference labels are never read.

        Args:
            project_id: the project id.
            include_batch_accepted: True when the project accepted bulk-accepted boxes as examples.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            One line per image, in import order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            DamagedFile: if ``images.json`` or a label file cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        allowed = REVIEWED_SOURCES | ({ACCEPTED_BATCH} if include_batch_accepted else frozenset())
        known = self.images.load(project_id)
        lines: list[JsonObject] = []
        for image_id, record in self.stamped_records(project_id, annotation_type, known):
            line = dataset_item(image_id, record.objects, record.complete, record.absent, allowed)
            if line is not None:
                lines.append(line)
        return lines

    @staticmethod
    def _promoted_boxes(record: ImageRecord, current: LabelRecord) -> LabelRecord:
        """Give the label of an image once its reference boxes move into it.

        Args:
            record: the image.
            current: the label of the annotation type (boxes).

        Returns:
            The new label, with the next revision.

        Raises:
            NoReference: if the image has no reference, or a person already labelled it.
        """
        reference = current.reference
        if reference is None or current.state == LABELED:
            raise NoReference(current.image_id)
        stamp = utc_now()
        incoming = [
            BoxInput(None, str(item["class"]), item["bbox"], HUMAN, IMPORT, flags_of(item))
            for item in reference.objects
            if item.get("kind") == BOX
        ]
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=merge_boxes((), incoming, record.width, record.height, stamp),
            complete=reference.complete,
            updated=stamp_of(HUMAN, stamp, IMPORT),
            reference=None,
        )
        return changed


def _check_boxes(project: Project, annotation_type: str, boxes: Sequence[BoxInput]) -> None:
    """Check the annotation type and the classes of the boxes an import gives an image.

    Args:
        project: the project.
        annotation_type: the annotation type.
        boxes: the boxes.

    Raises:
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        ClassNotFound: if a box is not of a class of the annotation type.
    """
    require_type(project, annotation_type)
    ensure_box_type(annotation_type)
    for class_id in dict.fromkeys(item.class_id for item in boxes):
        find(project, class_id, annotation_type)
