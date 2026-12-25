"""Classes and reference labels that came with an imported dataset."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial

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
from continuous_learning.labeling.classes.summaries import BulkReport, ClassImport, ImportedLabel
from continuous_learning.labeling.shapes.labels import ShapeLabels
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import CLASSIFICATION, Project, require_type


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
        """Set the class that came with an imported dataset: ``human``, ``via: import`` (one image).

        As ``import_classes`` for one image.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must be a class of the annotation type.
            replace_existing: True to replace a different class, False to keep it.
            annotation_type: the annotation type; its label must be the class of the whole image.
            classes: in a project with several classes per image, every class of the image (empty for "none of
                these"; ``class_id`` is then not read) in the classification type; None for one class.

        Returns:
            What was done and the class the image had before.

        Raises:
            The errors of ``import_classes``.
        """
        wanted = ClassImport(image_id, class_id, None if classes is None else tuple(classes))
        chosen = annotation_type if classes is None else CLASSIFICATION
        return self.import_classes(project_id, [wanted], replace_existing, annotation_type=chosen)[image_id]

    def import_classes(
        self,
        project_id: str,
        wanted: Sequence[ClassImport],
        replace_existing: bool,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> dict[str, ImportedLabel]:
        """Set the classes that came with an imported dataset: ``human``, ``via: import``.

        An image that already has a different class keeps it unless ``replace_existing`` is True; the answer
        says which of the two happened so the import report can list the conflicts. Nothing is written when
        the image already has the class. An image kept to measure with another class is a conflict too, and
        it is never moved into the examples: ``replace_existing`` changes only the class it is measured with.
        In a project with several classes per image an image given its classes (``ClassImport.classes``) gets
        them as a whole: an image a person already labelled (or kept to measure) with another set keeps it
        unless ``replace_existing`` is True, and the same set writes nothing.

        The images are written side by side under the lock of the project (``_bulk_or_raise``): pass a batch
        of ``BULK_CHUNK`` or so.

        Args:
            project_id: the project id.
            wanted: the class of each image, each image once.
            replace_existing: True to replace a different class, False to keep it.
            annotation_type: the annotation type; its label must be the class of the whole image.

        Returns:
            By image id, what was done and the class the image had before (the first one of a set; None when
            it had none).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            InvalidRequest: if a set of classes is given in a project with one class per image.
            ImageNotFound: if the project does not list an image.
            ClassNotFound: if the annotation type has no such class.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        answers: dict[str, ImportedLabel] = {}
        by_image = {item.image_id: item for item in wanted}
        change = partial(self._imported_class, annotation_type, replace_existing, by_image, answers)
        self._bulk_or_raise(project_id, annotation_type, list(by_image), change)
        return answers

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
        """Keep the class that came with an imported dataset to measure, not to teach (one image).

        As ``import_references`` for one image.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must be a class of the annotation type.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be the class of the whole image.
            classes: in a project with several classes per image, every class of the image (empty for "none of
                these"; ``class_id`` is then not read) in the classification type; None for one class.

        Returns:
            What was done and the class the reference had before.

        Raises:
            The errors of ``import_references``.
        """
        wanted = ClassImport(image_id, class_id, None if classes is None else tuple(classes))
        chosen = annotation_type if classes is None else CLASSIFICATION
        return self.import_references(project_id, [wanted], via, annotation_type=chosen)[image_id]

    def import_references(
        self,
        project_id: str,
        wanted: Sequence[ClassImport],
        via: str,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> dict[str, ImportedLabel]:
        """Keep the classes that came with an imported dataset to measure, not to teach.

        The label of the image (``image_classes``) and its revision are not touched. An image that already
        holds the same class from an earlier import as an example gets no reference (it is not both). A
        reference with another class (or set of classes) is replaced by the new one and ``seen_at`` is kept;
        an image a person already labelled counts as seen from the start. The images are written as in
        ``import_classes``.

        Args:
            project_id: the project id.
            wanted: the class of each image, each image once.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            annotation_type: the annotation type; its label must be the class of the whole image.

        Returns:
            By image id, ``set`` (a reference was written), ``replaced`` (it replaced another one,
            ``previous`` says which) or ``same`` (nothing was written).

        Raises:
            The errors of ``import_classes``.
        """
        answers: dict[str, ImportedLabel] = {}
        by_image = {item.image_id: item for item in wanted}
        change = partial(self._imported_reference, annotation_type, via, by_image, answers)
        self._bulk_or_raise(project_id, annotation_type, list(by_image), change)
        return answers

    def _imported_class(
        self,
        annotation_type: str,
        replace_existing: bool,
        wanted: Mapping[str, ClassImport],
        answers: dict[str, ImportedLabel],
        project: Project,
        _record: ImageRecord,
        current: LabelRecord,
    ) -> tuple[LabelRecord | None, int]:
        """Give the new label of an image of ``import_classes`` (a ``BulkChange``) and its answer.

        Args:
            annotation_type: the annotation type.
            replace_existing: True to replace a different class, False to keep it.
            wanted: the class of each image, by image id.
            answers: what was done, by image id; the answer of this image is added.
            project: the project.
            _record: the image (not needed).
            current: its label in the annotation type.

        Returns:
            The new label (None to leave it) and 0.

        Raises:
            The errors of ``_check_import``.
        """
        item = wanted[current.image_id]
        _check_import(project, annotation_type, item)
        if item.classes is None:
            changed, answers[item.image_id] = self._taught_class(
                project, annotation_type, current, item.class_id, replace_existing
            )
        else:
            changed, answers[item.image_id] = _taught_set(current, item.classes, replace_existing)
        return changed, 0

    def _taught_class(
        self,
        project: Project,
        annotation_type: str,
        current: LabelRecord,
        class_id: str,
        replace_existing: bool,
    ) -> tuple[LabelRecord | None, ImportedLabel]:
        """Decide the label of an image an import gives one class.

        Args:
            project: the project.
            annotation_type: the annotation type.
            current: the label of the image.
            class_id: the class.
            replace_existing: True to replace a different class, False to keep it.

        Returns:
            The new label (None to leave it) and what was done.
        """
        before, kept = current.class_label, current.reference
        if before is None and kept is not None and kept.class_id != class_id:
            if not replace_existing:
                return None, ImportedLabel(KEPT, kept.class_id)
            return replace(current, reference=replace(kept, class_id=class_id)), ImportedLabel(
                REPLACED, kept.class_id
            )
        if before is not None and before.class_id == class_id:
            return None, ImportedLabel(SAME, class_id)
        if before is not None and not replace_existing:
            return None, ImportedLabel(KEPT, before.class_id)
        changed = self._class_set(project, annotation_type, current, class_id, HUMAN, IMPORT, None)
        answer = ImportedLabel(SET, None) if before is None else ImportedLabel(REPLACED, before.class_id)
        return changed, answer

    def _imported_reference(
        self,
        annotation_type: str,
        via: str,
        wanted: Mapping[str, ClassImport],
        answers: dict[str, ImportedLabel],
        project: Project,
        _record: ImageRecord,
        current: LabelRecord,
    ) -> tuple[LabelRecord | None, int]:
        """Give the new reference of an image of ``import_references`` (a ``BulkChange``) and its answer.

        Args:
            annotation_type: the annotation type.
            via: the choice of the import, ``measure_some`` or ``measure_all``.
            wanted: the class of each image, by image id.
            answers: what was done, by image id; the answer of this image is added.
            project: the project.
            _record: the image (not needed).
            current: its label in the annotation type.

        Returns:
            The new label (None to leave it) and 0.

        Raises:
            The errors of ``_check_import``.
        """
        item = wanted[current.image_id]
        _check_import(project, annotation_type, item)
        if item.classes is None:
            changed, answers[item.image_id] = _kept_class(current, item.class_id, via)
        else:
            changed, answers[item.image_id] = _kept_set(current, item.classes, via)
        return changed, 0

    def promote_reference(
        self, project_id: str, image_ids: Sequence[str], *, annotation_type: str = CLASSIFICATION
    ) -> BulkReport:
        """Turn the reference labels of some images into examples (``human``, ``via: import``), by request.

        The reference moves into the label: the image is no longer part of the evaluation. For the class of
        the image that is its class (its classes, or "none of these", when it has several); for boxes they
        are the boxes (each ``human`` with ``via: import``) and the ``complete`` mark of the reference. An
        image without a reference, or that a person already labelled, is not changed.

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
        return self._bulk(project_id, annotation_type, image_ids, partial(self._promoted, annotation_type))

    def _promoted(
        self, annotation_type: str, _project: Project, record: ImageRecord, current: LabelRecord
    ) -> tuple[LabelRecord, int]:
        """Move the reference of an image into its label (a ``BulkChange`` of ``promote_reference``).

        Args:
            annotation_type: the annotation type.
            _project: the project (not needed).
            record: the image.
            current: its label in the annotation type.

        Returns:
            The new label and the number of objects it has.

        Raises:
            NoReference: if the image has no reference, or a person already labelled it.
        """
        reference = current.reference
        if annotation_type in BOX_TYPES:
            changed = self._promoted_boxes(record, current)
        elif annotation_type in SHAPE_TYPES:
            changed = self._promoted_shapes(current)
        elif reference is None or current.class_label is not None or current.complete:
            raise NoReference(current.image_id)
        else:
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
        return changed, len(changed.objects)


def _check_import(project: Project, annotation_type: str, item: ClassImport) -> None:
    """Check the class (or classes) an import gives an image.

    Args:
        project: the project.
        annotation_type: the annotation type.
        item: the image and its class.

    Raises:
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
        InvalidRequest: if a set of classes is given in a project with one class per image.
        ClassNotFound: if the annotation type has no such class.
    """
    if item.classes is None:
        find(project, item.class_id, annotation_type)
        ensure_image_class_type(annotation_type)
        return
    if not project.multi_label:
        raise InvalidRequest("classes")
    for class_id in item.classes:
        find(project, class_id, CLASSIFICATION)


def _taught_set(
    current: LabelRecord, classes: Sequence[str], replace_existing: bool
) -> tuple[LabelRecord | None, ImportedLabel]:
    """Decide the label of an image an import gives every class of (several classes per image).

    Args:
        current: the label of the image.
        classes: the classes; empty for "none of these".
        replace_existing: True to replace another set, False to keep it.

    Returns:
        The new label (None to leave it) and what was done, with the first class the image had before.
    """
    chosen = tuple(dict.fromkeys(classes))
    had = tuple(item.class_id for item in current.image_classes)
    labelled = bool(had) or current.complete
    first = had[0] if had else None
    if labelled and had == chosen and current.complete == (not chosen):
        return None, ImportedLabel(SAME, first)
    if labelled and not replace_existing:
        return None, ImportedLabel(KEPT, first)
    stamp = utc_now()
    changed = replace(
        current,
        rev=current.rev + 1,
        image_classes=tuple(ClassLabel(class_id, HUMAN, stamp, IMPORT) for class_id in chosen),
        complete=not chosen,
        updated=stamp_of(HUMAN, stamp, IMPORT),
    )
    return changed, ImportedLabel(REPLACED if labelled else SET, first)


def _kept_class(current: LabelRecord, class_id: str, via: str) -> tuple[LabelRecord | None, ImportedLabel]:
    """Decide the reference of an image an import keeps to measure with one class.

    Args:
        current: the label of the image.
        class_id: the class.
        via: the choice of the import, ``measure_some`` or ``measure_all``.

    Returns:
        The new label (None to leave it) and what was done.
    """
    taught = current.class_label
    if taught is not None and taught.via == IMPORT and taught.class_id == class_id:
        return None, ImportedLabel(SAME, class_id)
    before = current.reference
    if before is not None and before.class_id == class_id:
        return None, ImportedLabel(SAME, class_id)
    seen = None if before is None else before.seen_at
    if before is None and taught is not None:
        seen = utc_now()  # a person labelled it already: the pair counts from the start
    changed = replace(current, reference=ReferenceLabel(class_id, utc_now(), via, seen))
    return changed, ImportedLabel(
        SET if before is None else REPLACED, None if before is None else before.class_id
    )


def _kept_set(
    current: LabelRecord, classes: Sequence[str], via: str
) -> tuple[LabelRecord | None, ImportedLabel]:
    """Decide the reference of an image an import keeps to measure with every class (several per image).

    Args:
        current: the label of the image.
        classes: the classes; empty for "none of these".
        via: the choice of the import, ``measure_some`` or ``measure_all``.

    Returns:
        The new label (None to leave it) and what was done.
    """
    chosen = tuple(dict.fromkeys(classes))
    before = current.reference
    if before is not None and before.image_classes == chosen:
        return None, ImportedLabel(SAME, chosen[0] if chosen else None)
    labelled = bool(current.image_classes) or current.complete
    seen = before.seen_at if before is not None else (utc_now() if labelled else None)
    reference = ReferenceLabel("", utc_now(), via, seen, image_classes=chosen)
    previous = None if before is None else before.class_id
    return replace(current, reference=reference), ImportedLabel(SET if before is None else REPLACED, previous)
