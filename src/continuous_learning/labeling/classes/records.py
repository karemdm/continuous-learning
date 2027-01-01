"""The label of one image: its classes, reference, history and the file that holds every annotation type."""

from collections.abc import Iterable
from dataclasses import dataclass, field, replace

from continuous_learning.core.storage import JsonObject, Migration, identity_migration
from continuous_learning.labeling.boxes.boxes import (
    box_counts,
    held_counts,
)
from continuous_learning.labeling.classes.constants import (
    FORMAT_VERSION,
    HISTORY_MAX,
    HUMAN,
    IMPORT,
    LABEL_SOURCES,
    LABELED,
    LEGACY_VERSION,
    MEASURE_HAND,
    REFERENCE_SOURCE,
    SHAPE_TYPES,
    TYPES_KEY,
    UNLABELED,
)
from continuous_learning.labeling.classes.label_index import (
    BOX_REFERENCE,
    LabelEntry,
)
from continuous_learning.labeling.classes.review import (
    rejected_classes,
)
from continuous_learning.labeling.shapes.shapes import (
    shape_counts,
    shape_held_counts,
)
from continuous_learning.projects.project_models import CLASSIFICATION


@dataclass(frozen=True)
class ClassLabel:
    """The class of a whole image.

    Attributes:
        class_id: the stable class id.
        source: the provenance, one of ``LABEL_SOURCES``.
        at: when it was set, ISO 8601 UTC.
        via: ``batch`` when set for a whole selection, ``import`` when it came with an imported dataset, else
            None.
        origin: for a label made from a suggestion (``confirmed``, ``corrected``, ``accepted_batch`` through
            the review), the suggestion the person saw: ``{model, run, level, class}``; stored as ``from``.
    """

    class_id: str
    source: str
    at: str
    via: str | None = None
    origin: JsonObject | None = None

    def to_json(self) -> JsonObject:
        """Turn the item into its JSON shape.

        Returns:
            The JSON object (``via`` and ``from`` only when set).
        """
        data: JsonObject = {"class": self.class_id, "source": self.source, "at": self.at}
        if self.via is not None:
            data["via"] = self.via
        if self.origin is not None:
            data["from"] = dict(self.origin)
        return data

    @classmethod
    def from_json(cls, data: JsonObject) -> "ClassLabel":
        """Build the item from its JSON shape.

        Args:
            data: the JSON object.

        Returns:
            The item.
        """
        via = data.get("via")
        origin = data.get("from")
        return cls(
            str(data["class"]),
            str(data["source"]),
            str(data["at"]),
            None if via is None else str(via),
            None if origin is None else dict(origin),
        )


@dataclass(frozen=True)
class ReferenceLabel:
    """The class an imported dataset gave to an image, kept to measure and never to teach.

    Attributes:
        class_id: the stable class id; empty for the reference of an annotation type of boxes.
        at: when it was kept, ISO 8601 UTC.
        via: the choice of the import that kept it (``measure_some`` or ``measure_all``).
        seen_at: when a person labelled the image (it then left the evaluation), else None.
        source: where it came from; always ``import`` for now.
        objects: the boxes the dataset gave the image (annotation types of boxes only).
        complete: True when the dataset says that every object of the image is among them (boxes only).
        image_classes: the classes of the image in a project with several classes per image (empty for
            "none of these"), else None.
        given: what a person had given the image before keeping it to measure (see ``given_of``), given
            back as it was when the image teaches again; None for a reference that came with an import.
    """

    class_id: str
    at: str
    via: str
    seen_at: str | None = None
    source: str = REFERENCE_SOURCE
    objects: tuple[JsonObject, ...] = ()
    complete: bool = False
    image_classes: tuple[str, ...] | None = None
    given: JsonObject | None = None

    @property
    def marker(self) -> str:
        """Give what the index keeps of the reference.

        Returns:
            The class id, or ``BOX_REFERENCE`` for the reference of boxes or of several classes.
        """
        return self.class_id or BOX_REFERENCE

    @property
    def classes(self) -> tuple[str, ...]:
        """Give the classes of the objects of the reference (what the summary counts per class).

        Returns:
            Each class id once, in the order it first appears (the classes of the image when it has several);
            empty for a reference with a class.
        """
        if self.image_classes is not None:
            return self.image_classes
        return tuple(dict.fromkeys(str(item.get("class")) for item in self.objects))

    @property
    def class_ids(self) -> tuple[str, ...]:
        """Give the classes of the image the reference holds (for the class of the whole image).

        Returns:
            Its classes when it has several, else its class alone (nothing for the reference of objects).
        """
        if self.image_classes is not None:
            return self.image_classes
        return (self.class_id,) if self.class_id else ()

    def to_json(self) -> JsonObject:
        """Turn the reference into its JSON shape.

        Returns:
            The JSON object (``class`` only for a class, ``objects`` and ``complete`` only for boxes,
            ``seen_at`` only when set, ``classes`` only in a project with several classes per image,
            ``given`` only for a label a person kept to measure).
        """
        data: JsonObject = {"source": self.source, "at": self.at, "via": self.via}
        if self.class_id:
            data["class"] = self.class_id
        if self.objects or self.complete:
            data["objects"] = list(self.objects)
        if self.complete:
            data["complete"] = True
        if self.seen_at is not None:
            data["seen_at"] = self.seen_at
        if self.image_classes is not None:
            data["classes"] = list(self.image_classes)
        if self.given is not None:
            data["given"] = dict(self.given)
        return data

    @classmethod
    def from_json(cls, data: JsonObject) -> "ReferenceLabel":
        """Build the reference from its JSON shape.

        Args:
            data: the JSON object.

        Returns:
            The reference.
        """
        seen = data.get("seen_at")
        several = data.get("classes")
        given = data.get("given")
        return cls(
            str(data.get("class", "")),
            str(data["at"]),
            str(data["via"]),
            None if seen is None else str(seen),
            str(data["source"]),
            tuple(dict(item) for item in data.get("objects", [])),
            bool(data.get("complete", False)),
            None if several is None else tuple(str(item) for item in several),
            None if given is None else dict(given),
        )


@dataclass(frozen=True)
class LabelRecord:
    """Everything known about the label of one image (the content of its file).

    Attributes:
        image_id: the image id.
        rev: the revision of the label of this annotation type; 0 for an image that never had a change in it.
        image_classes: the class of the image (at most one), or its classes in a project with several classes
            per image, where ``complete`` with no class means "none of these".
        objects: the boxes, polygons and masks of the image (annotation types of objects).
        suggestions: guesses of a model, apart from the labels.
        rejected_suggestions: guesses a person refused.
        updated: ``{"by": provenance, "at": time}`` of the last change, None before the first.
        annotation_type: the annotation type the label belongs to.
        reference: the answer kept aside to measure (never part of the support), or None.
        complete: True when a person marked every object of the image as drawn (annotation types of boxes), or
            marked an image with no class as "none of these" (several classes per image).
        absent: class ids a person marked "not here" on the image (annotation types of boxes).
        history: the classes the image had before, oldest first, each with who replaced it and when.
        none_answer: how a "none of these" answered the suggestion of the image, as a class keeps it:
            ``{source, from}`` (``confirmed``, ``corrected`` or ``accepted_batch``, and the suggestion as
            ``ClassLabel.origin``); None when it answered none. Kept only while the image is "none of these".
    """

    image_id: str
    rev: int = 0
    image_classes: tuple[ClassLabel, ...] = ()
    objects: tuple[JsonObject, ...] = ()
    suggestions: tuple[JsonObject, ...] = ()
    rejected_suggestions: tuple[JsonObject, ...] = ()
    updated: JsonObject | None = None
    annotation_type: str = CLASSIFICATION
    reference: ReferenceLabel | None = None
    complete: bool = False
    absent: tuple[str, ...] = ()
    history: tuple[JsonObject, ...] = ()
    none_answer: JsonObject | None = None

    @property
    def state(self) -> str:
        """Tell whether the image is labelled.

        Returns:
            ``labeled`` when it has a class, an object, the ``complete`` mark or a class marked absent, else
            ``unlabeled``.
        """
        return LABELED if self.image_classes or self.objects or self.complete or self.absent else UNLABELED

    def reference_hidden(self, include_reference: bool = False) -> bool:
        """Tell whether what a model guessed on the image stays hidden, so the measure on it stays blind.

        Args:
            include_reference: True when the request asks for the images kept to measure anyway.

        Returns:
            True when the image is kept to measure, no person has seen its reference and the request does not
            ask for it.
        """
        return not include_reference and self.reference is not None and self.reference.seen_at is None

    def regions_hidden(self) -> bool:
        """Tell whether the anomaly map and the region of the image stay hidden.

        A map or a region tells the class of the image, so it stays hidden like a suggestion; an image that
        already has a class shows that class anyway, so its map and region tell nothing more.

        Returns:
            True when the reference of the image is hidden and the image has no class.
        """
        return self.reference_hidden() and self.class_label is None

    @property
    def class_label(self) -> ClassLabel | None:
        """Give the class of the image for the classification type.

        Returns:
            The first item of ``image_classes``, or None.
        """
        return self.image_classes[0] if self.image_classes else None

    @property
    def has_content(self) -> bool:
        """Tell whether the label holds anything (a class, an object, a suggestion or a reference).

        Returns:
            True when one of the lists is not empty or there is a reference.
        """
        return bool(
            self.image_classes
            or self.objects
            or self.suggestions
            or self.rejected_suggestions
            or self.reference is not None
            or self.complete
            or bool(self.absent)
        )

    def entry(self) -> LabelEntry:
        """Summarise the record for the index.

        Returns:
            The entry: revision, class id and provenance of the class (None when the image has no class), the
            number of objects, the class of the reference with whether a person has seen the image, the class
            and level of the guess of a model (the first of ``suggestions``; none once a "none of these"
            answered it), the boxes per class, the
            ``complete`` mark, the classes marked absent, the classes a person rejected as its suggestion,
            the classes of the objects of the reference, the other classes of an image that has several and
            the objects that are not examples (boxes, held polygons and masks).
        """
        item = self.class_label
        reference = self.reference
        # "none of these" (several classes per image) answers the suggestion as a class would
        answered = self.annotation_type == CLASSIFICATION and self.complete and item is None
        guess = self.suggestions[0] if self.suggestions and not answered else {}
        return LabelEntry(
            self.image_id,
            self.rev,
            None if item is None else item.class_id,
            None if item is None else item.source,
            len(self.objects),
            None if reference is None else reference.marker,
            reference is not None and reference.seen_at is not None,
            guess.get("class"),
            guess.get("level"),
            shape_counts(self.objects) if self.annotation_type in SHAPE_TYPES else box_counts(self.objects),
            self.complete,
            self.absent,
            rejected_classes(self.rejected_suggestions, None if item is None else item.class_id),
            () if reference is None else reference.classes,
            tuple(label.class_id for label in self.image_classes[1:]),
            (
                shape_held_counts(self.objects)
                if self.annotation_type in SHAPE_TYPES
                else held_counts(self.objects)
            ),
        )

    def block_json(self) -> JsonObject:
        """Turn the record into its block of the label file (the same keys for every annotation type).

        Returns:
            ``rev``, ``state``, ``image_classes``, ``objects``, ``suggestions``, ``rejected_suggestions`` and,
            when there are, ``updated`` (after the first change), ``reference``, ``complete``, ``absent``,
            ``history`` and ``none_answer`` (while the image is "none of these").
        """
        data: JsonObject = {
            "rev": self.rev,
            "state": self.state,
            "image_classes": [item.to_json() for item in self.image_classes],
            "objects": list(self.objects),
            "suggestions": list(self.suggestions),
            "rejected_suggestions": list(self.rejected_suggestions),
        }
        if self.updated is not None:
            data["updated"] = dict(self.updated)
        if self.reference is not None:
            data["reference"] = self.reference.to_json()
        if self.complete:
            data["complete"] = True
        if self.absent:
            data["absent"] = list(self.absent)
        if self.history:
            data["history"] = list(self.history)
        if self.none_answer is not None and self.complete and not self.image_classes:
            data["none_answer"] = dict(self.none_answer)
        return data

    def to_json(self) -> JsonObject:
        """Turn the record into the JSON a client sees (the current label inside ``label_conflict``).

        Returns:
            ``image_id``, ``type`` and the keys of ``block_json``.
        """
        return {"image_id": self.image_id, "type": self.annotation_type, **self.block_json()}

    @classmethod
    def from_json(
        cls, image_id: str, data: JsonObject, annotation_type: str = CLASSIFICATION
    ) -> "LabelRecord":
        """Build a record from its block of the label file.

        Args:
            image_id: the image id (the name of the file).
            data: the block (the root of the file for ``classification``).
            annotation_type: the annotation type of the block.

        Returns:
            The record.

        Raises:
            ValueError: if a stored class has a provenance that cannot be a label.
        """
        updated = data.get("updated")
        reference = data.get("reference")
        none_answer = data.get("none_answer")
        record = cls(
            image_id=image_id,
            rev=int(data["rev"]),
            image_classes=tuple(ClassLabel.from_json(item) for item in data.get("image_classes", [])),
            objects=tuple(dict(item) for item in data.get("objects", [])),
            suggestions=tuple(dict(item) for item in data.get("suggestions", [])),
            rejected_suggestions=tuple(dict(item) for item in data.get("rejected_suggestions", [])),
            updated=None if updated is None else dict(updated),
            annotation_type=annotation_type,
            reference=None if reference is None else ReferenceLabel.from_json(reference),
            complete=bool(data.get("complete", False)),
            absent=tuple(str(item) for item in data.get("absent", [])),
            history=tuple(dict(item) for item in data.get("history", [])),
            none_answer=None if none_answer is None else dict(none_answer),
        )
        if any(item.source not in LABEL_SOURCES for item in record.image_classes):
            raise ValueError("a label has a source that cannot be a label")
        return record


def with_history(current: LabelRecord, by: str, via: str | None, at: str) -> tuple[JsonObject, ...]:
    """Add the class an image is about to lose to its history.

    Args:
        current: the label before the change.
        by: the provenance of the change (who replaces or clears the class).
        via: ``batch`` or ``import`` when the change came that way, else None.
        at: when the change happens, ISO 8601 UTC.

    Returns:
        The history with the current class appended (the last ``HISTORY_MAX`` items), or the history as it is
        when the image has no class.
    """
    before = current.class_label
    if before is None:
        return current.history
    item: JsonObject = {**before.to_json(), "replaced_at": at, "replaced_by": by}
    if via is not None:
        item["replaced_via"] = via
    return (*current.history, item)[-HISTORY_MAX:]


def with_removed(
    current: LabelRecord, kept: Iterable[str], by: str, via: str | None, at: str
) -> tuple[JsonObject, ...]:
    """Add the classes an image with several classes is about to lose to its history.

    Args:
        current: the label before the change.
        kept: the class ids the image keeps.
        by: the provenance of the change.
        via: ``batch`` or ``import`` when the change came that way, else None.
        at: when the change happens, ISO 8601 UTC.

    Returns:
        The history with each lost class appended in the order the image had them (the last ``HISTORY_MAX``
        items).
    """
    staying = set(kept)
    lost: list[JsonObject] = []
    for label in current.image_classes:
        if label.class_id not in staying:
            item: JsonObject = {**label.to_json(), "replaced_at": at, "replaced_by": by}
            if via is not None:
                item["replaced_via"] = via
            lost.append(item)
    return (*current.history, *lost)[-HISTORY_MAX:]


def changed_guess(record: LabelRecord, guess: JsonObject | None = None) -> JsonObject | None:
    """Give what a screen may show of a suggestion that replaced the one it answered.

    Args:
        record: the label of the image (no class, a live suggestion).
        guess: the stored suggestion that replaced it; the first suggestion of the record when None (an image
            class type answers its first suggestion, boxes answer the one with the id they were given).

    Returns:
        ``class``, ``level``, ``model`` and ``run`` of the stored suggestion, or None for an image kept to
        measure (its new suggestion is read again only through the suggestion of that one image).
    """
    if not record.suggestions or record.reference_hidden():
        return None
    guess = guess if guess is not None else record.suggestions[0]
    return {key: guess.get(key) for key in ("class", "level", "model", "run")}


def given_of(current: LabelRecord, objects: Iterable[JsonObject]) -> JsonObject:
    """Keep what a person gave an image, with its provenance, before the image is kept to measure.

    Keeping moves the label into a reference, which holds no provenance; this copy lets the image teach again
    with the objects, classes and time a person gave it, rather than as an import.

    Args:
        current: the label of the image before it is kept.
        objects: its objects that move into the reference, as stored (``source``, ``at``, ``via``...).

    Returns:
        ``{objects, classes, absent}`` plus ``updated`` when the label had one.
    """
    data: JsonObject = {
        "objects": [dict(item) for item in objects],
        "classes": [label.to_json() for label in current.image_classes],
        "absent": list(current.absent),
    }
    if current.updated is not None:
        data["updated"] = dict(current.updated)
    return data


def promoted_via(reference: ReferenceLabel) -> str | None:
    """Tell how the objects or classes of a reference came, once it teaches (when it keeps no ``given``).

    Args:
        reference: the reference that moves into the label.

    Returns:
        ``import`` for a reference that came with an imported dataset; None for one a person kept to measure
        from their own label (it was drawn, not imported).
    """
    return None if reference.via == MEASURE_HAND else IMPORT


def promoted_updated(reference: ReferenceLabel, stamp: str) -> JsonObject:
    """Build the ``updated`` of a label its reference moves into.

    Args:
        reference: the reference.
        stamp: the time of the change.

    Returns:
        The ``updated`` the label had before it was kept to measure, when the reference keeps it; else the
        change now, by a person, ``via`` the import or the keeping it came from.
    """
    given = reference.given or {}
    if "updated" in given:
        return dict(given["updated"])
    return stamp_of(HUMAN, stamp, promoted_via(reference) or MEASURE_HAND)


def stamp_of(by: str, at: str, via: str | None) -> JsonObject:
    """Build the ``updated`` of a write: who, when and, when known, how.

    Args:
        by: the provenance of the change.
        at: when it happens, ISO 8601 UTC.
        via: how it was made (``click``, ``key``, ``accept``, ``batch``, ``import``, ...), or None.

    Returns:
        ``{"by", "at"}`` plus ``via`` when given.
    """
    data: JsonObject = {"by": by, "at": at}
    if via is not None:
        data["via"] = via
    return data


@dataclass(frozen=True)
class LabelFile:
    """The content of the label file of one image: one block per annotation type that has one.

    Attributes:
        image_id: the image id.
        records: the label of each annotation type that has a block, by type id. An image without a file has
            none; a file always has the block of ``classification`` (its root).
    """

    image_id: str
    records: dict[str, LabelRecord] = field(default_factory=dict)

    def has(self, annotation_type: str) -> bool:
        """Tell whether the file has a block for an annotation type.

        Args:
            annotation_type: the annotation type id.

        Returns:
            True when the block is there.
        """
        return annotation_type in self.records

    def record(self, annotation_type: str) -> LabelRecord:
        """Give the label of an annotation type.

        Args:
            annotation_type: the annotation type id.

        Returns:
            Its label; an annotation type without a block gives the empty label of revision 0.
        """
        found = self.records.get(annotation_type)
        return found if found is not None else LabelRecord(self.image_id, annotation_type=annotation_type)

    @property
    def has_reference(self) -> bool:
        """Tell whether any block of the file holds a reference.

        Returns:
            True when at least one annotation type has a reference.
        """
        return any(record.reference is not None for record in self.records.values())

    def with_record(self, record: LabelRecord) -> "LabelFile":
        """Put the label of one annotation type in the file.

        Args:
            record: the label; its ``annotation_type`` says which block it replaces.

        Returns:
            A new file with that block.
        """
        return replace(self, records={**self.records, record.annotation_type: record})

    def to_json(self) -> JsonObject:
        """Turn the file into its content.

        Returns:
            The JSON object: the block of ``classification`` at the root, the other blocks under ``types``;
            ``format_version`` is 1 when there is no other block and no reference (the bytes the released
            versions write) and 2 otherwise.
        """
        others = {
            annotation_type: record.block_json()
            for annotation_type, record in self.records.items()
            if annotation_type != CLASSIFICATION
        }
        data: JsonObject = {
            "format_version": FORMAT_VERSION if others or self.has_reference else LEGACY_VERSION,
            "image_id": self.image_id,
            **self.record(CLASSIFICATION).block_json(),
        }
        if others:
            data[TYPES_KEY] = others
        return data

    @classmethod
    def from_json(cls, image_id: str, data: JsonObject) -> "LabelFile":
        """Build the file from its content.

        Args:
            image_id: the image id (the name of the file).
            data: the JSON object, already at the current format version.

        Returns:
            The file, with the block of ``classification`` and one per entry of ``types``.

        Raises:
            ValueError: if ``types`` is not an object of blocks, repeats the classification block, or a block
                has a provenance that cannot be a label.
        """
        records = {CLASSIFICATION: LabelRecord.from_json(image_id, data, CLASSIFICATION)}
        others = data.get(TYPES_KEY, {})
        if not isinstance(others, dict) or CLASSIFICATION in others:
            raise ValueError("the annotation types of a label file must be an object without classification")
        for annotation_type, block in others.items():
            records[str(annotation_type)] = LabelRecord.from_json(image_id, block, str(annotation_type))
        return cls(image_id, records)


MIGRATIONS: dict[int, Migration] = {LEGACY_VERSION: identity_migration}
