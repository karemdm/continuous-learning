"""Setting, clearing and reserving the classes of images."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors_labels import LabelProtected, LastExample, NotMultiLabel, NotReservable
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    BoxInput,
    flags_of,
    is_example,
    is_interpolated,
    reference_objects,
    track_of,
)
from continuous_learning.labeling.classes.constants import (
    ACCEPTED_BATCH,
    BATCH,
    BOX_TYPES,
    CONFIRMED,
    CORRECTED,
    HUMAN,
    LABELED,
    MEASURE_HAND,
    OBJECT_TYPES,
    REVIEWED_SOURCES,
    SHAPE_TYPES,
)
from continuous_learning.labeling.classes.filters import (
    clean_source,
    ensure_image_class_type,
    examples,
    object_kinds,
    stratum,
    teaches,
    teaching_per_class,
)
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.records import (
    ClassLabel,
    LabelRecord,
    ReferenceLabel,
    given_of,
    stamp_of,
    with_history,
    with_removed,
)
from continuous_learning.labeling.classes.reserve import choose_reserved, default_seed
from continuous_learning.labeling.classes.review import DONT_KNOW
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.labeling.classes.summaries import BulkFailure, BulkReport
from continuous_learning.labeling.shapes.shapes import (
    SHAPE_KINDS,
    as_reference,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import CLASSIFICATION, Project, require_type


def person_given(current: LabelRecord) -> bool:
    """Tell whether every part of a label was given or reviewed by a person, so it can measure the models.

    A class or an object accepted in a batch (``accepted_batch``) is a model's own guess: kept to measure,
    it would grade the models on their answers. A box chosen as an example counts as a person's.

    Args:
        current: the label of an image.

    Returns:
        True when no class, box, polygon or mask of the label is a bulk-accepted guess.
    """
    if any(label.source not in REVIEWED_SOURCES for label in current.image_classes):
        return False
    for item in current.objects:
        kind = item.get("kind")
        if kind == BOX and not is_example(item):
            return False
        if kind in SHAPE_KINDS and (item.get("source") not in REVIEWED_SOURCES or is_interpolated(item)):
            return False
    return True


def holds_label(record: LabelRecord, kinds: frozenset[str]) -> bool:
    """Tell whether clearing would remove anything from a label.

    Args:
        record: the label of the image in the annotation type.
        kinds: the object kinds of the annotation type (empty for a class of the whole image).

    Returns:
        True when it has a class, an object of those kinds, ``complete`` (boxes, or "none of these" of an
        image with several classes) or (with kinds) ``absent``.
    """
    if record.image_classes or record.complete or any(item.get("kind") in kinds for item in record.objects):
        return True
    return bool(kinds) and bool(record.absent)


def with_class(current: LabelRecord, label: ClassLabel) -> tuple[ClassLabel, ...]:
    """Add a class to the classes of an image that can have several (a class it has takes its new provenance).

    Args:
        current: the label before the change.
        label: the class to add.

    Returns:
        The classes of the image with ``label`` in the place of the same class, or last.
    """
    if any(item.class_id == label.class_id for item in current.image_classes):
        return tuple(label if item.class_id == label.class_id else item for item in current.image_classes)
    return (*current.image_classes, label)


def answered_suggestion(current: LabelRecord, class_ids: Sequence[str]) -> tuple[str, JsonObject | None]:
    """Give the provenance of a set of classes a person chose for an image with several classes.

    A set chosen over a suggestion the person could see (the image has no label yet, and the suggestion is
    neither "Don't know" nor hidden for the measure) answers it: ``confirmed`` when it is the suggested set,
    ``corrected`` otherwise, with the suggestion as origin, as an answer through the review gives. "None of
    these" is the empty set: it confirms a suggested "none of these" and corrects a suggested set.

    Args:
        current: the label before the change.
        class_ids: the classes the person chose, each once (none for "none of these").

    Returns:
        ``(source, origin)``: ``(human, None)`` when the set answers no suggestion.
    """
    guess = current.suggestions[0] if current.suggestions else None
    unlabeled = not current.image_classes and not current.complete
    if not unlabeled or guess is None or current.reference_hidden():
        return HUMAN, None
    suggested = str(guess.get("class") or "")
    if guess.get("level") == DONT_KNOW or not suggested:
        return HUMAN, None
    origin: JsonObject = {
        "model": guess.get("model"),
        "run": guess.get("run"),
        "level": guess.get("level"),
        "class": suggested,
    }
    rows = guess.get("classes")  # the suggested set; empty for "none of these"
    offered = {suggested} if not isinstance(rows, list) else {str(item.get("class")) for item in rows}
    return (CONFIRMED if offered == set(class_ids) else CORRECTED), origin


def chosen_classes(current: LabelRecord, class_ids: Sequence[str], stamp: str) -> tuple[ClassLabel, ...]:
    """Give the classes of an image with several classes after a person chose the whole set.

    Args:
        current: the label before the change.
        class_ids: the classes the person chose, each once, in the order to keep.
        stamp: the time of the change.

    Returns:
        A class the image already had keeps its provenance; a new one is a person's (``human``), or the answer
        to the suggestion of an image with no label yet (see ``answered_suggestion``).
    """
    had = {item.class_id: item for item in current.image_classes}
    source, origin = answered_suggestion(current, class_ids)
    made = (ClassLabel(class_id, source, stamp, None, origin) for class_id in class_ids)
    return tuple(had.get(item.class_id) or item for item in made)


class ClassEdits(LabelStore):
    """Setting, clearing and reserving the classes of images."""

    def set_class(
        self,
        project_id: str,
        image_id: str,
        class_id: str,
        rev: int,
        source: str = HUMAN,
        *,
        annotation_type: str = CLASSIFICATION,
        how: str | None = None,
    ) -> LabelRecord:
        """Set the class of an image.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must be a class of the annotation type.
            rev: the revision of the label in the annotation type that the client saw (0 when it had none).
            source: the provenance; one of ``LABEL_SOURCES``. ``accepted_batch`` never replaces a label a
                person made or reviewed.
            annotation_type: the annotation type; its label must be the class of the whole image.
            how: how the person picked the class (``click`` or ``key``), kept in ``updated.via``; None when
                not known.

        Returns:
            The label as written, with the next revision; when the image already has this class from the same
            source it is returned as it is (no write, same revision).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the annotation type has no such class.
            InvalidProvenance: if ``source`` cannot be stored as a label.
            LabelConflict: if ``rev`` is not the current revision; the error carries the current label.
            LabelProtected: if ``accepted_batch`` would replace a reviewed label.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        return self._set_class(
            project_id, annotation_type, image_id, class_id, rev, clean_source(source), None, how
        )

    def set_classes(
        self,
        project_id: str,
        image_id: str,
        class_ids: Sequence[str],
        rev: int,
        *,
        annotation_type: str = CLASSIFICATION,
        how: str | None = None,
    ) -> LabelRecord:
        """Set every class of an image in a project with several classes per image.

        No class means "none of these": the image is labelled (``complete``) with none of the classes. A set
        chosen over the suggestion of an image with no label answers it (see ``answered_suggestion``); a
        "none of these" keeps that provenance in ``none_answer``.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_ids: the classes of the image; repeated ids count once.
            rev: the revision of the label that the client saw (0 when it had none).
            annotation_type: the annotation type; only the classification type has several classes.
            how: how the person picked them (``click`` or ``key``), kept in ``updated.via``.

        Returns:
            The label as written with the next revision, or as it is when nothing changed.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            NotMultiLabel: if the project takes one class per image.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if a class is not a class of the annotation type.
            LabelConflict: if ``rev`` is not the current revision; the error carries the current label.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        chosen = tuple(dict.fromkeys(class_ids))
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            if annotation_type != CLASSIFICATION or not project.multi_label:
                raise NotMultiLabel(project_id)
            for class_id in chosen:
                find(project, class_id, annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            before = tuple(item.class_id for item in current.image_classes)
            if before == chosen and current.complete == (not chosen):
                return current  # the same set: no change, no write
            stamp = utc_now()
            source, origin = answered_suggestion(current, chosen)
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=chosen_classes(current, chosen, stamp),
                complete=not chosen,
                none_answer=None if chosen or origin is None else {"source": source, "from": origin},
                updated=stamp_of(HUMAN, stamp, how),
                reference=self._after_label(current.reference, None, stamp),
                history=with_removed(current, chosen, HUMAN, how, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def clear(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        *,
        annotation_type: str = CLASSIFICATION,
        how: str | None = None,
    ) -> LabelRecord:
        """Remove the label of an image in an annotation type (the file, its revision and suggestions stay).

        The class of the image is removed; for an annotation type of boxes (or of polygons and masks), the
        boxes (the polygons and masks, whose files go), ``complete`` and ``absent`` too.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type.
            how: how the person cleared it (``click`` or ``key``), kept in ``updated.via``; None when not
                known.

        Returns:
            The label as written (``unlabeled``, next revision); an image without a label in the annotation
            type is returned as it is, with no write and the same revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ImageNotFound: if the project does not list the image.
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            kinds = object_kinds(annotation_type)
            if not stored.has(annotation_type) or not holds_label(current, kinds):
                return current
            stamp = utc_now()
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=(),
                objects=tuple(item for item in current.objects if item.get("kind") not in kinds),
                complete=False,
                absent=() if kinds else current.absent,
                updated=stamp_of(HUMAN, stamp, how),
                history=with_removed(current, (), HUMAN, how, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def bulk_set(
        self,
        project_id: str,
        image_ids: Sequence[str],
        class_id: str,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> BulkReport:
        """Label a selection as a person (``human``, ``via: batch``); each image is its own label file.

        A bulk write does not check revisions (the person chose the class for the whole selection and
        replaces whatever each image had). An image that cannot be written does not stop the others.

        Args:
            project_id: the project id.
            image_ids: the images; repeated ids count once.
            class_id: the class; it must be a class of the annotation type.
            annotation_type: the annotation type; its label must be the class of the whole image.

        Returns:
            The ids that were labelled and the ones that failed with the reason.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ClassNotFound: if the annotation type has no such class.
        """
        find(self.projects.get(project_id), class_id, annotation_type)
        ensure_image_class_type(annotation_type)
        change = partial(self._bulk_class, annotation_type=annotation_type, class_id=class_id)
        return self._bulk(project_id, annotation_type, image_ids, change)

    def reserve(
        self, project_id: str, image_ids: Sequence[str], *, annotation_type: str = CLASSIFICATION
    ) -> BulkReport:
        """Keep labelled images to measure the models: the label of each moves into its reference.

        The reverse of ``promote_reference``: the class (or the boxes and the ``complete`` mark) the person
        gave the image become its reference, the image stops teaching and the measure uses it. An image
        with no label, or that already has a reference, is not changed; nor is one whose keeping would leave a
        class with no image to teach (``last_example``, as the share keeps one example of each class).

        Args:
            project_id: the project id.
            image_ids: the images; repeated ids count once.
            annotation_type: the annotation type; its label must be the class of the whole image or boxes.

        Returns:
            The ids that were reserved, the ones that failed with the reason (``not_reservable`` or
            ``last_example``) and the number of boxes that moved into references.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
        """
        require_type(self.projects.get(project_id), annotation_type)
        if annotation_type not in OBJECT_TYPES:
            ensure_image_class_type(annotation_type)
        wanted, kept_back = self._leave_examples(project_id, annotation_type, image_ids)
        report = self._bulk(project_id, annotation_type, wanted, partial(self._reserved, annotation_type))
        return replace(report, failed=(*report.failed, *kept_back))

    def _leave_examples(
        self, project_id: str, annotation_type: str, image_ids: Sequence[str]
    ) -> tuple[list[str], list[BulkFailure]]:
        """Leave out of a keeping the images that would take the last image that teaches a class.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_ids: the images asked, in order; repeated ids count once.

        Returns:
            The ids to keep, in the order asked, and a ``last_example`` failure for each image left to teach
            (the first class it is the last example of).
        """
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
        left = Counter(teaching_per_class(entry for image_id, entry in entries.items() if image_id in known))
        wanted: list[str] = []
        kept_back: list[BulkFailure] = []
        for image_id in dict.fromkeys(image_ids):
            entry = entries.get(image_id)
            classes = () if entry is None or not teaches(entry) else tuple(entry.class_ids or examples(entry))
            last = next((class_id for class_id in classes if left[class_id] <= 1), None)
            if last is not None:
                error = LastExample(image_id, last)
                kept_back.append(BulkFailure(image_id, error.code, error.public_params))
                continue
            left.subtract(classes)
            wanted.append(image_id)
        return wanted, kept_back

    def reserve_share(
        self,
        project_id: str,
        percent: int,
        *,
        annotation_type: str = CLASSIFICATION,
        groups: Mapping[str, str] | None = None,
    ) -> BulkReport:
        """Keep a share of the labelled images to measure, drawn at random and stratified by class.

        Only images that have a label a person gave or reviewed and no reference take part (see
        ``labeling/classes/reserve.py``).
        For boxes, or several classes per image, an image counts for the rarest class it has.

        Args:
            project_id: the project id.
            percent: the share of each class to keep, from 5 to 90.
            annotation_type: the annotation type; its label must be the class of the whole image or boxes.
            groups: the near-duplicate group of each image (drawn whole), or None when the project has none.

        Returns:
            As ``reserve`` for the images drawn (none when no class has two labelled images).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
        """
        chosen = self._share_draw(project_id, percent, annotation_type, groups)
        return self.reserve(project_id, list(chosen), annotation_type=annotation_type)

    def reserve_share_preview(
        self,
        project_id: str,
        percent: int,
        *,
        annotation_type: str = CLASSIFICATION,
        groups: Mapping[str, str] | None = None,
    ) -> dict[str, int]:
        """Tell what ``reserve_share`` would keep, without keeping anything (the dialog shows it before).

        Args:
            project_id: the project id.
            percent: the share of each class, from 5 to 90.
            annotation_type: the annotation type; its label must be the class of the whole image or boxes.
            groups: the near-duplicate group of each image, or None (as ``reserve_share``).

        Returns:
            The images that would be kept per class (per the rarest class of an image for boxes; only the
            classes that give some).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
        """
        return dict(Counter(self._share_draw(project_id, percent, annotation_type, groups).values()))

    def _share_draw(
        self, project_id: str, percent: int, annotation_type: str, groups: Mapping[str, str] | None
    ) -> dict[str, str]:
        """Draw the share of each class among the labelled images that are not kept yet.

        Args:
            project_id: the project id.
            percent: the share of each class.
            annotation_type: the annotation type.
            groups: the near-duplicate group of each image, or None.

        Returns:
            The image ids drawn, each with the class it was drawn for, in the order of the ids.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
        """
        require_type(self.projects.get(project_id), annotation_type)
        if annotation_type not in OBJECT_TYPES:
            ensure_image_class_type(annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = [
                entry
                for image_id, entry in self._index(project_id, annotation_type).entries.items()
                if image_id in known and entry.labeled and entry.reference is None and not entry.held
            ]
            entries = [entry for entry in entries if self._given(project_id, annotation_type, entry)]
        totals: Counter[str] = Counter()
        for entry in entries:
            totals.update(dict(entry.boxes))
            totals.update(entry.class_ids)
        strata = {entry.image_id: stratum(entry, totals) for entry in entries}
        chosen = choose_reserved(strata.items(), percent, default_seed(project_id), groups)
        return {image_id: strata[image_id] for image_id in chosen}

    def _given(self, project_id: str, annotation_type: str, entry: LabelEntry) -> bool:
        """Tell whether a person gave or reviewed the label of an image, from the index when it can tell.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            entry: the entry of the image (labelled, its boxes all examples).

        Returns:
            True when the label can be kept to measure (see ``person_given``); a label the index cannot tell
            about (several classes, polygons, masks) is read from its file.
        """
        if entry.class_id is not None and entry.source not in REVIEWED_SOURCES:
            return False
        if not entry.other_classes and annotation_type not in SHAPE_TYPES:
            return True
        current = self._peek(project_id, entry.image_id, annotation_type)
        return current is not None and person_given(current)

    def _set_class(
        self,
        project_id: str,
        annotation_type: str,
        image_id: str,
        class_id: str,
        rev: int | None,
        source: str,
        via: str | None,
        how: str | None = None,
    ) -> LabelRecord:
        """Write the class of an image in an annotation type under the lock of the project.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_id: the image id.
            class_id: the class.
            rev: the revision to expect, or None to not check it (an import).
            source: a valid provenance of a label.
            via: ``batch`` for a selection, ``import`` for an imported dataset, else None.
            how: how a person picked the class (``click`` or ``key``), or None; ``updated.via`` is ``how`` or
                ``via``.

        Returns:
            The label as written. In a project with several classes per image the class is added to the ones
            the image has (and "none of these" goes); otherwise it replaces the class of the image.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ClassNotFound: if the annotation type has no such class.
            LabelConflict: if ``rev`` is not the current revision.
            LabelProtected: if ``accepted_batch`` would replace a reviewed label.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            find(project, class_id, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            changed = self._class_set(project, annotation_type, current, class_id, source, via, how)
            if changed is None:
                return current  # same class and source: no change, no write
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _bulk_class(
        self,
        project: Project,
        _record: ImageRecord,
        current: LabelRecord,
        *,
        annotation_type: str,
        class_id: str,
    ) -> tuple[LabelRecord | None, int]:
        """Give the label of one image of a bulk label (a ``BulkChange``).

        Args:
            project: the project.
            _record: the image (not needed).
            current: its label in the annotation type.
            annotation_type: the annotation type.
            class_id: the class.

        Returns:
            The new label (None when it already has the class from a person) and 0.

        Raises:
            ClassNotFound: if the class was deleted meanwhile.
        """
        find(project, class_id, annotation_type)
        return self._class_set(project, annotation_type, current, class_id, HUMAN, BATCH, None), 0

    @staticmethod
    def _class_set(
        project: Project,
        annotation_type: str,
        current: LabelRecord,
        class_id: str,
        source: str,
        via: str | None,
        how: str | None,
    ) -> LabelRecord | None:
        """Give the label of an image once a class is set (the caller holds the lock of the project).

        Args:
            project: the project.
            annotation_type: the annotation type.
            current: the label of the image in the annotation type.
            class_id: the class.
            source: a valid provenance of a label.
            via: ``batch`` for a selection, ``import`` for an imported dataset, else None.
            how: how a person picked the class (``click`` or ``key``), or None; ``updated.via`` is ``how`` or
                ``via``.

        Returns:
            The new label with the next revision; None when the image already has the class from the source.
            In a project with several classes per image the class is added to the ones the image has (and
            "none of these" goes); otherwise it replaces the class of the image.

        Raises:
            LabelProtected: if ``accepted_batch`` would replace a reviewed label.
        """
        several = project.multi_label and annotation_type == CLASSIFICATION
        before = next((item for item in current.image_classes if item.class_id == class_id), None)
        if not several:
            before = current.class_label
        if source == ACCEPTED_BATCH and before is not None and before.source in REVIEWED_SOURCES:
            raise LabelProtected(current.image_id, before.source)
        if before is not None and before.class_id == class_id and before.source == source:
            return None
        stamp = utc_now()
        label = ClassLabel(class_id, source, stamp, via)
        return replace(
            current,
            rev=current.rev + 1,
            image_classes=with_class(current, label) if several else (label,),
            complete=False,
            updated=stamp_of(source, stamp, how or via),
            reference=LabelStore._after_label(current.reference, via, stamp),
            history=current.history if several else with_history(current, source, how or via, stamp),
        )

    @staticmethod
    def _class_reference(project: Project, current: LabelRecord, stamp: str) -> ReferenceLabel:
        """Turn the class (or the classes) a person gave an image into its reference.

        Args:
            project: the project.
            current: the label of the image.
            stamp: when it is kept.

        Returns:
            The reference: the class, or every class of the image in a project with several classes per
            image (none for an image completed with "none of these").

        Raises:
            NotReservable: if the image has no class (and, with several classes, is not complete).
        """
        if project.multi_label:
            if not current.image_classes and not current.complete:
                raise NotReservable(current.image_id)
            chosen = tuple(label.class_id for label in current.image_classes)
            return ReferenceLabel("", stamp, MEASURE_HAND, image_classes=chosen)
        label = current.class_label
        if label is None:
            raise NotReservable(current.image_id)
        return ReferenceLabel(label.class_id, stamp, MEASURE_HAND)

    def _reserved(
        self, annotation_type: str, project: Project, record: ImageRecord, current: LabelRecord
    ) -> tuple[LabelRecord, int]:
        """Move the label of an image into its reference (a ``BulkChange`` of ``reserve``).

        Args:
            annotation_type: the annotation type.
            project: the project.
            record: the image.
            current: its label in the annotation type.

        Returns:
            The new label and the number of boxes that moved into the reference (0 for a class).

        Raises:
            NotReservable: if the image has no label of a person (a part of it was accepted in a batch), or
                already has a reference.
        """
        image_id = current.image_id
        if current.reference is not None or current.state != LABELED or not person_given(current):
            raise NotReservable(image_id)
        stamp = utc_now()
        if annotation_type in BOX_TYPES:
            mine = [item for item in current.objects if item.get("kind") == BOX]
            if not mine and not current.complete:
                raise NotReservable(image_id)
            held = reference_objects(
                [
                    BoxInput(
                        None, str(item["class"]), item["bbox"], flags=flags_of(item), track=track_of(item)
                    )
                    for item in mine
                ],
                record.width,
                record.height,
            )
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=tuple(item for item in current.objects if item.get("kind") != BOX),
                complete=False,
                absent=(),
                updated=stamp_of(HUMAN, stamp, MEASURE_HAND),
                reference=ReferenceLabel(
                    "",
                    stamp,
                    MEASURE_HAND,
                    objects=held,
                    complete=current.complete,
                    given=given_of(current, mine),
                ),
            )
            return changed, len(held)
        if annotation_type in SHAPE_TYPES:
            kept = as_reference(current.objects)
            if not kept and not current.complete:
                raise NotReservable(image_id)
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=tuple(item for item in current.objects if item.get("kind") not in SHAPE_KINDS),
                complete=False,
                absent=(),
                updated=stamp_of(HUMAN, stamp, MEASURE_HAND),
                reference=ReferenceLabel(
                    "",
                    stamp,
                    MEASURE_HAND,
                    objects=kept,
                    complete=current.complete,
                    given=given_of(
                        current, (item for item in current.objects if item.get("kind") in SHAPE_KINDS)
                    ),
                ),
            )
            return changed, len(kept)
        changed = replace(
            current,
            rev=current.rev + 1,
            image_classes=(),
            complete=False,
            updated=stamp_of(HUMAN, stamp, MEASURE_HAND),
            reference=replace(self._class_reference(project, current, stamp), given=given_of(current, ())),
        )
        return changed, 0
