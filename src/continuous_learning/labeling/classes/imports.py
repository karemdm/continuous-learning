"""Classes and reference labels that came with an imported dataset."""

from collections.abc import Sequence
from dataclasses import replace

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_labels import InvalidRequest, NoReference
from continuous_learning.core.storage import utc_now
from continuous_learning.labeling.boxes.labels import BoxLabels
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    HUMAN,
    IMPORT,
    KEPT,
    OBJECT_TYPES,
    REPLACED,
    SAME,
    SET,
    SHAPE_TYPES,
)
from continuous_learning.labeling.classes.edits import ClassEdits
from continuous_learning.labeling.classes.filters import ensure_image_class_type
from continuous_learning.labeling.classes.records import ClassLabel, LabelRecord, ReferenceLabel, stamp_of
from continuous_learning.labeling.classes.summaries import BulkFailure, BulkReport, ImportedLabel
from continuous_learning.labeling.shapes.labels import ShapeLabels
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import CLASSIFICATION, require_type


class ClassImports(BoxLabels, ClassEdits, ShapeLabels):
    """Classes and reference labels that came with an imported dataset."""

    def import_class(
        self,
        project_id: str,
        image_id: str,
        class_id: str,
        replace_existing: bool,
        *,
        annotation_type: str = CLASSIFICATION,
        classes: Sequence[str] | None = None,
    ) -> ImportedLabel:
        """Set the class that came with an imported dataset: ``human``, ``via: import``.

        An image that already has a different class keeps it unless ``replace_existing`` is True; the answer
        says which of the two happened so the import report can list the conflicts. Nothing is written when
        the image already has the class. An image kept to measure with another class is a conflict too, and
        it is never moved into the examples: ``replace_existing`` changes only the class it is measured with.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must be a class of the annotation type.
            replace_existing: True to replace a different class, False to keep it.
            annotation_type: the annotation type; its label must be the class of the whole image.
            classes: in a project with several classes per image, every class of the image (empty for "none of
                these"; ``class_id`` is then not read), set as a whole (see ``_import_set``); None for one
                class.

        Returns:
            What was done and the class the image had before.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the annotation type has no such class.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if classes is not None:
            return self._import_set(project_id, image_id, classes, replace_existing)
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored = self._read(project_id, image_id)
            current = stored.record(annotation_type)
            before, kept = current.class_label, current.reference
            if before is None and kept is not None and kept.class_id != class_id:
                if not replace_existing:
                    return ImportedLabel(KEPT, kept.class_id)
                changed = replace(current, reference=replace(kept, class_id=class_id))
                self._store(project_id, stored.with_record(changed), annotation_type)
                return ImportedLabel(REPLACED, kept.class_id)
            if before is not None and before.class_id == class_id:
                return ImportedLabel(SAME, class_id)
            if before is not None and not replace_existing:
                return ImportedLabel(KEPT, before.class_id)
            self._set_class(project_id, annotation_type, image_id, class_id, None, HUMAN, IMPORT)
            return ImportedLabel(
                SET if before is None else REPLACED, None if before is None else before.class_id
            )

    def import_reference(
        self,
        project_id: str,
        image_id: str,
        class_id: str,
        via: str,
        *,
        annotation_type: str = CLASSIFICATION,
        classes: Sequence[str] | None = None,
    ) -> ImportedLabel:
        """Keep the class that came with an imported dataset to measure, not to teach.

        The label of the image (``image_classes``) and its revision are not touched. An image that already
        holds the same class from an earlier import as an example gets no reference (it is not both). A
        reference with another class is replaced by the new one and ``seen_at`` is kept.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must be a class of the annotation type.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be the class of the whole image.
            classes: in a project with several classes per image, every class of the image (empty for "none of
                these"; ``class_id`` is then not read); None for one class.

        Returns:
            ``set`` (a reference was written), ``replaced`` (it replaced another one, ``previous`` says which)
            or ``same`` (nothing was written).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the annotation type has no such class.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if classes is not None:
            return self._keep_set(project_id, image_id, classes, via)
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored = self._read(project_id, image_id)
            current = stored.record(annotation_type)
            taught = current.class_label
            if taught is not None and taught.via == IMPORT and taught.class_id == class_id:
                return ImportedLabel(SAME, class_id)
            before = current.reference
            if before is not None and before.class_id == class_id:
                return ImportedLabel(SAME, class_id)
            seen = None if before is None else before.seen_at
            if before is None and taught is not None:
                seen = utc_now()  # a person labelled it already: the pair counts from the start
            reference = ReferenceLabel(class_id, utc_now(), via, seen)
            changed = replace(current, reference=reference)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return ImportedLabel(
                SET if before is None else REPLACED, None if before is None else before.class_id
            )

    def _import_set(
        self, project_id: str, image_id: str, classes: Sequence[str], replace_existing: bool
    ) -> ImportedLabel:
        """Set every class that came with an imported dataset in a project with several classes per image.

        An image a person already labelled (or kept to measure) with another set keeps it unless
        ``replace_existing`` is True; the same set writes nothing. Each class is ``human`` with ``via:
        import``.

        Args:
            project_id: the project id.
            image_id: the image id.
            classes: the classes; empty for "none of these".
            replace_existing: True to replace another set, False to keep it.

        Returns:
            What was done and the first class the image had before (None when it had none).

        Raises:
            InvalidRequest: if the project has one class per image.
            ClassNotFound: if a class is not a class of the classification type.
            ImageNotFound: if the project does not list the image.
        """
        chosen = tuple(dict.fromkeys(classes))
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            if not project.multi_label:
                raise InvalidRequest("classes")
            for class_id in chosen:
                find(project, class_id, CLASSIFICATION)
            self._ensure_image(project_id, image_id)
            stored = self._read(project_id, image_id)
            current = stored.record(CLASSIFICATION)
            had = tuple(item.class_id for item in current.image_classes)
            labelled = bool(had) or current.complete
            first = had[0] if had else None
            if labelled and had == chosen and current.complete == (not chosen):
                return ImportedLabel(SAME, first)
            if labelled and not replace_existing:
                return ImportedLabel(KEPT, first)
            stamp = utc_now()
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=tuple(ClassLabel(class_id, HUMAN, stamp, IMPORT) for class_id in chosen),
                complete=not chosen,
                updated=stamp_of(HUMAN, stamp, IMPORT),
            )
            self._store(project_id, stored.with_record(changed), CLASSIFICATION)
            return ImportedLabel(REPLACED if labelled else SET, first)

    def _keep_set(self, project_id: str, image_id: str, classes: Sequence[str], via: str) -> ImportedLabel:
        """Keep every class that came with an imported dataset to measure, in a project with several classes.

        Args:
            project_id: the project id.
            image_id: the image id.
            classes: the classes; empty for "none of these".
            via: the choice of the import, ``measure_some`` or ``measure_all``.

        Returns:
            ``set``, ``replaced`` (another reference was there) or ``same`` (the same set: nothing written).

        Raises:
            InvalidRequest: if the project has one class per image.
            ClassNotFound: if a class is not a class of the classification type.
            ImageNotFound: if the project does not list the image.
        """
        chosen = tuple(dict.fromkeys(classes))
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            if not project.multi_label:
                raise InvalidRequest("classes")
            for class_id in chosen:
                find(project, class_id, CLASSIFICATION)
            self._ensure_image(project_id, image_id)
            stored = self._read(project_id, image_id)
            current = stored.record(CLASSIFICATION)
            before = current.reference
            if before is not None and before.image_classes == chosen:
                return ImportedLabel(SAME, chosen[0] if chosen else None)
            labelled = bool(current.image_classes) or current.complete
            seen = before.seen_at if before is not None else (utc_now() if labelled else None)
            reference = ReferenceLabel("", utc_now(), via, seen, image_classes=chosen)
            self._store(project_id, stored.with_record(replace(current, reference=reference)), CLASSIFICATION)
            previous = None if before is None else before.class_id
            return ImportedLabel(SET if before is None else REPLACED, previous)

    def promote_reference(
        self, project_id: str, image_ids: Sequence[str], *, annotation_type: str = CLASSIFICATION
    ) -> BulkReport:
        """Turn the reference labels of some images into examples (``human``, ``via: import``), by request.

        The reference moves into the label: the image is no longer part of the evaluation. For the class of
        the image that is its class (its classes, or "none of these", when it has several); for boxes they
        are the boxes (each ``human`` with ``via: import``) and the ``complete`` mark of the reference. An
        image without a reference, or that a person already labelled, is not changed. Each image is its own
        write.

        Args:
            project_id: the project id.
            image_ids: the images; repeated ids count once.
            annotation_type: the annotation type; its label must be the class of the whole image or boxes.

        Returns:
            The ids that were promoted, the ones that failed with the reason (``no_reference``) and the number
            of boxes that became examples.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
        """
        require_type(self.projects.get(project_id), annotation_type)
        if annotation_type not in OBJECT_TYPES:
            ensure_image_class_type(annotation_type)
        updated: list[str] = []
        failed: list[BulkFailure] = []
        boxes = 0
        for image_id in dict.fromkeys(image_ids):
            try:
                changed = self._promote(project_id, annotation_type, image_id)
            except AppError as error:
                failed.append(BulkFailure(image_id, error.code, error.public_params))
            else:
                updated.append(image_id)
                boxes += len(changed.objects)
        return BulkReport(tuple(updated), tuple(failed), boxes)

    def _promote(self, project_id: str, annotation_type: str, image_id: str) -> LabelRecord:
        """Move the reference of an image into its label under the lock of the project.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_id: the image id.

        Returns:
            The label as written.

        Raises:
            ImageNotFound: if the project does not list the image.
            NoReference: if the image has no reference, or a person already labelled it.
        """
        with self.projects.lock(project_id):
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, None)
            reference = current.reference
            if annotation_type in BOX_TYPES:
                return self._promote_boxes(project_id, stored, current, annotation_type)
            if annotation_type in SHAPE_TYPES:
                return self._promote_shapes(project_id, stored, current, annotation_type)
            if reference is None or current.class_label is not None or current.complete:
                raise NoReference(image_id)
            stamp = utc_now()
            chosen = reference.class_ids
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=tuple(ClassLabel(class_id, HUMAN, stamp, IMPORT) for class_id in chosen),
                complete=reference.image_classes is not None and not chosen,
                updated=stamp_of(HUMAN, stamp, IMPORT),
                reference=None,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed
