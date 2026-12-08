"""The boxes of an image: setting them, the dataset view and the boxes that came with an import."""

from collections import Counter
from collections.abc import Collection, Iterable, Sequence
from dataclasses import replace

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import AbsentHasBoxes, NoReference
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.workspace import now_iso
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    BoxInput,
    dataset_item,
    merge_boxes,
    object_signature,
    reference_objects,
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
from continuous_learning.labeling.classes.label_index import (
    BOX_REFERENCE,
    LabelEntry,
)
from continuous_learning.labeling.classes.records import LabelFile, LabelRecord, ReferenceLabel, stamp_of
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import ImportedBoxes
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import DETECTION, require_type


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
            stamp = now_iso()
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
                updated={"by": HUMAN, "at": stamp},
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
        """Set the boxes that came with an imported dataset: ``human``, ``via: import``.

        An image that already has a label (boxes, ``complete`` or ``absent``) different from this one keeps
        it unless ``replace_existing`` is True; the answer says which of the two happened so the import report
        can list the conflicts. Nothing is written when the image already has these boxes. Objects of another
        kind are kept; a class marked absent that now has a box is unmarked; a reference of the image moves
        into the label (it is dropped).

        Args:
            project_id: the project id.
            image_id: the image id.
            boxes: the boxes, ``bbox`` relative to the image; they are clamped here and must be good (see
                ``boxes.clean_import``).
            complete: True when the dataset says every object of the image is drawn (``complete``).
            replace_existing: True to replace a different label, False to keep it.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            What was done, how many boxes the image had and how many came.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if a box is not of a class of the annotation type.
            BoxInvalid: if a box is not four finite numbers.
            BoxDegenerate: if a box has no area.
            BoxOutside: if a box lies outside the image.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            ensure_box_type(annotation_type)
            for class_id in dict.fromkeys(item.class_id for item in boxes):
                find(project, class_id, annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, None)
            stamp = now_iso()
            others = tuple(item for item in current.objects if item.get("kind") != BOX)
            incoming = [replace(item, box_id=None, source=HUMAN, via=IMPORT) for item in boxes]
            objects = merge_boxes(others, incoming, record.width, record.height, stamp)
            before = object_signature(current.objects)
            now = object_signature(objects)
            if before == now and current.complete == complete:
                return ImportedBoxes(SAME, len(before), len(now))
            if current.state == LABELED and not replace_existing:
                return ImportedBoxes(KEPT, len(before), len(now))
            drawn = {str(item["class"]) for item in objects if item.get("kind") == BOX}
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=objects,
                complete=complete,
                absent=tuple(item for item in current.absent if item not in drawn),
                updated=stamp_of(HUMAN, stamp, IMPORT),
                reference=self._after_label(current.reference, IMPORT, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return ImportedBoxes(SET if current.state != LABELED else REPLACED, len(before), len(now))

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
        """Keep the boxes that came with an imported dataset to measure, not to teach.

        The label of the image (its boxes, ``complete``, ``absent``) and its revision are not touched, and
        the reference is never shown in Label nor read by the dataset view of the boxes. An image that already
        holds the same boxes from an earlier import as examples gets no reference (it is not both). A
        reference with other boxes is replaced and its ``seen_at`` is kept; an image a person already labelled
        counts as seen from the start.

        Args:
            project_id: the project id.
            image_id: the image id.
            boxes: the boxes, ``bbox`` relative to the image (see ``boxes.clean_import``).
            complete: True when the dataset says every object of the image is drawn.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            ``set`` (a reference was written), ``replaced`` (it replaced another one) or ``same`` (nothing was
            written), with the number of boxes the reference held before and now.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if a box is not of a class of the annotation type.
            BoxInvalid: if a box is not four finite numbers.
            BoxDegenerate: if a box has no area.
            BoxOutside: if a box lies outside the image.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            ensure_box_type(annotation_type)
            for class_id in dict.fromkeys(item.class_id for item in boxes):
                find(project, class_id, annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            stored = self._read(project_id, image_id)
            current = stored.record(annotation_type)
            objects = reference_objects(boxes, record.width, record.height)
            wanted = object_signature(objects)
            before = current.reference
            old = 0 if before is None else len(before.objects)
            taught = tuple(item for item in current.objects if item.get("via") == IMPORT)
            if taught and object_signature(taught) == wanted and current.complete == complete:
                return ImportedBoxes(SAME, old, len(wanted))
            if (
                before is not None
                and object_signature(before.objects) == wanted
                and before.complete == complete
            ):
                return ImportedBoxes(SAME, old, len(wanted))
            seen = None if before is None else before.seen_at
            if before is None and (current.objects or current.complete or current.absent):
                seen = now_iso()  # a person labelled it already: the pair counts from the start
            reference = ReferenceLabel("", now_iso(), via, seen, objects=objects, complete=complete)
            self._store(
                project_id, stored.with_record(replace(current, reference=reference)), annotation_type
            )
            return ImportedBoxes(SET if before is None else REPLACED, old, len(wanted))

    def _reference_box_images(
        self,
        project_id: str,
        annotation_type: str,
        entries: Collection[LabelEntry],
        class_ids: Iterable[str],
    ) -> dict[str, int]:
        """Count the images of the evaluation that keep a reference box of each class.

        Args:
            project_id: the project id.
            annotation_type: the annotation type of boxes.
            entries: the entries of the images of the project.
            class_ids: the class ids of the annotation type (each gets a count, 0 when none).

        Returns:
            Class id to the number of images in the evaluation with a reference box of that class; a label
            file that cannot be read is left out (the summary also reports it as damaged).
        """
        counts: Counter[str] = Counter()
        for entry in entries:
            if entry.reference != BOX_REFERENCE or not entry.in_evaluation:
                continue
            try:
                reference = self._read(project_id, entry.image_id).record(annotation_type).reference
            except AppError:
                continue
            if reference is not None:
                counts.update({str(item.get("class")) for item in reference.objects})
        return {class_id: counts.get(class_id, 0) for class_id in class_ids}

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
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            for image_id in known:
                entry = entries.get(image_id)
                if entry is None or not entry.complete:
                    continue
                record = self._read(project_id, image_id).record(annotation_type)
                line = dataset_item(image_id, record.objects, record.complete, record.absent, allowed)
                if line is not None:
                    lines.append(line)
        return lines

    def _promote_boxes(
        self, project_id: str, stored: LabelFile, current: LabelRecord, annotation_type: str
    ) -> LabelRecord:
        """Move the reference boxes of an image into its label (the caller holds the lock of the project).

        Args:
            project_id: the project id.
            stored: the label file of the image.
            current: the label of the annotation type.
            annotation_type: the annotation type (boxes).

        Returns:
            The label as written.

        Raises:
            NoReference: if the image has no reference, or a person already labelled it.
        """
        reference = current.reference
        if reference is None or current.state == LABELED:
            raise NoReference(stored.image_id)
        record = self.images.load(project_id)[stored.image_id]
        stamp = now_iso()
        incoming = [
            BoxInput(None, str(item["class"]), item["bbox"], HUMAN, IMPORT)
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
        self._store(project_id, stored.with_record(changed), annotation_type)
        return changed
