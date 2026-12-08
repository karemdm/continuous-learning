"""Labels with provenance and revision: one JSON file per image, never overwritten by a model.

``projects/<id>/labels/<image_id>.json`` holds everything known about one image. An image with nothing yet has
no file (it reads as revision 0). The file is shaped for every annotation type (see below), so adding boxes,
polygons or masks needs no migration::

    {"format_version": 1, "image_id": "a1b2c3d4e5f60718", "rev": 7, "state": "labeled",
     "image_classes": [{"class": "c002", "source": "human", "at": "2026-12-01T10:00:00+00:00",
                        "via": "batch"}],
     "objects": [],
     "suggestions": [{"id": "s1", "kind": "class", "class": "c003", "score": 0.64, "model": 4, "run": "r2"}],
     "rejected_suggestions": [],
     "updated": {"by": "human", "at": "2026-12-01T10:00:00+00:00"}}

- ``image_classes``: the class of the whole image (classification). ``class`` is the stable class id, so
  renaming or recolouring a class never touches a label. Today it has at most one item.
- ``objects``: items with a ``kind`` (``box``, ``polygon``, ``mask``), a ``class`` and a ``source``; kept
  untouched by every operation here until the annotation types that use them are available.
- ``source`` is the provenance of D5: ``human``, ``corrected``, ``confirmed`` and ``accepted_batch`` can be
  stored as a label; ``model`` and ``rejected`` only live in ``suggestions`` and ``rejected_suggestions``,
  apart from the labels, so a guess can never replace what a person decided.
- ``rev`` counts the changes to the labels (class or objects). Every write says which ``rev`` it saw; another
  value is a ``label_conflict`` that carries the current label. Writing a suggestion does not change ``rev``,
  so a model job never makes a person's edit fail. ``updated`` is the light history: who (the provenance) and
  when of the last change, and ``via`` how it was made when known (``click`` or ``key`` on the Label screen,
  ``accept``, ``correct``, ``reject`` and ``undo`` of a review, ``batch`` for a selection, ``import`` for an
  imported dataset).
- ``history`` (only once a class was replaced or cleared): the classes the image had before, oldest first,
  each with who replaced it and when (``{"class", "source", "at", "via"?, "replaced_at", "replaced_by",
  "replaced_via"?}``), so a changed label can always be traced. It keeps the last ``HISTORY_MAX`` items. The
  released versions read only the keys they know, so a format 1 file with a history stays readable by them.
- ``state``: ``labeled`` when there is a class or an object, else ``unlabeled`` (``reviewed`` and ``skipped``
  arrive with the review). A cleared label keeps its file (and its ``rev``), so a ``rev`` is never reused.

**Annotation types.** Labels belong to an annotation type of the project. The block above (``rev``, ``state``,
``image_classes``, ``objects``, ``suggestions``, ``rejected_suggestions``, ``updated``) is the label of one
annotation type; the root of the file is the block of ``classification`` (the shape of format 1, unchanged)
and every other annotation type has the same block under ``types.<type>``::

    {"format_version": 2, "image_id": "a1b2c3d4e5f60718", "rev": 7, "state": "labeled",
     "image_classes": [...], "objects": [], "suggestions": [], "rejected_suggestions": [], "updated": {...},
     "types": {"detection": {"rev": 2, "state": "labeled", "image_classes": [],
                             "objects": [{"id": "o1", ...}], "suggestions": [], "rejected_suggestions": [],
                             "updated": {...}}}}

**Boxes** (``detection``). Its block holds the boxes in ``objects`` (``boxes.py`` checks them and keeps their
provenance), and two negative signals of the family contract (docs/models/README.md 2.4): ``complete`` (every
object of every class is drawn, so the rest of the image is background) and ``absent`` (class ids marked "not
here"). Both are written only when set, so the other blocks keep their shape; without them a missing box is
unknown, never a negative::

    "types": {"detection": {"rev": 3, "state": "labeled", "objects": [{"id": "o1", "kind": "box", ...}],
                            "complete": true, "absent": ["c004"], ...}}

Each annotation type has its own ``rev``, so editing the boxes of an image never makes a class edit fail with
a conflict. A file without ``types`` is written as format 1, exactly as the released versions write it (and
read by them); a file with the block of another annotation type is written as format 2, which older versions
refuse instead of dropping the block. Reading needs no migration: format 1 is format 2 without ``types``.

**Reference labels.** A label that came with an imported dataset can be kept *to measure* instead of to teach.
It lives in its own optional ``reference`` block of the annotation type (a role, not a provenance), so
``image_classes`` keeps meaning "what the project learns from"::

    "reference": {"class": "c002", "source": "import", "at": "2026-12-01T10:00:00+00:00",
                  "via": "measure_some", "seen_at": "2026-12-02T09:00:00+00:00"}

``via`` is the choice of the import that kept it (``measure_some`` or ``measure_all``); ``seen_at``
appears when a person labels the image: it then leaves the evaluation and the pair (the person's class and the
reference's) feeds the agreement statistic. The support never reads the block, the image stays ``unlabeled``
for the person, and a reference does not change ``rev``. The reference of an annotation type of boxes has no
``class``: it holds the boxes the dataset gave the image in ``objects`` (``{id, kind, class, bbox}``, see
``boxes.reference_objects``) and ``complete`` when the dataset says that all of them are drawn; the Label
screen never shows them, the dataset view of the boxes never reads them and a person who saves the boxes of
the image sets ``seen_at``. A file with a reference is written as format 2 (an
older version refuses it instead of dropping the block); a file without any is byte for byte what the
released versions write.

The support of a training (``derive_support``) is derived from the labels and never stored. The index that
makes counts and filters fast is in ``label_index.py`` (one index per annotation type). Removing an image from
a project removes its label file (every annotation type); a label of an image that the project no longer lists
(a crash between the two steps) is ignored everywhere.
"""

import logging
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from itertools import islice
from pathlib import Path
from typing import Literal

import numpy as np

from continuous_learning.core.errors import (
    AbsentHasBoxes,
    AbsentHasShapes,
    AppError,
    DamagedFile,
    ImageNotFound,
    InvalidProvenance,
    InvalidRequest,
    LabelConflict,
    LabelProtected,
    NoReference,
    NoSuggestion,
    NothingToUndo,
    NotReservable,
    Params,
    SuggestionChanged,
    TypeNotAvailable,
    WriteFailed,
)
from continuous_learning.core.storage import JsonObject, Migration, read_json, write_json
from continuous_learning.core.workspace import now_iso
from continuous_learning.data.images import ID_PATTERN, ImageRecord, Images
from continuous_learning.labeling.boxes.box_review import (
    KIND as BOX_KIND,
)
from continuous_learning.labeling.boxes.box_review import (
    BoxBlock,
    box_suggestions,
    checked_by,
    contradicting,
    review_many,
    undo_boxes,
    without_rejected,
)
from continuous_learning.labeling.boxes.box_status import STATUSES, StatusCounts, has_status, status_counts
from continuous_learning.labeling.boxes.boxes import (
    BOX,
    BoxInput,
    box_counts,
    dataset_item,
    merge_boxes,
    object_signature,
    reference_objects,
)
from continuous_learning.labeling.classes.label_index import (
    BOX_REFERENCE,
    LABEL_SUFFIX,
    SAVE_EVERY,
    LabelEntry,
    LabelIndex,
    save_cache,
    scan,
)
from continuous_learning.labeling.classes.reserve import NO_CLASS, choose_reserved, default_seed
from continuous_learning.labeling.classes.review import (
    ACCEPT,
    CORRECT,
    DONT_KNOW,
    FORGET,
    REJECT,
    UNDO,
    ReviewCounts,
    ReviewOp,
    apply_rejections,
    has_suggestion,
    is_check,
    is_kept,
    is_pending,
    rejected_classes,
    review_counts,
    review_rank,
    shows_suggestion,
    side_rejections,
)
from continuous_learning.labeling.shapes.geometry import (
    MASK_TO_POLYGON_TOLERANCE,
    Mask,
    mask_to_polygons,
    polygon_to_mask,
)
from continuous_learning.labeling.shapes.mask_answer import review_many_masks, undo_masks
from continuous_learning.labeling.shapes.mask_files import prune, remove_image, resolve, write_mask
from continuous_learning.labeling.shapes.mask_pixels import decode_png
from continuous_learning.labeling.shapes.mask_review import (
    KINDS as MASK_SUGGESTION_KINDS,
)
from continuous_learning.labeling.shapes.mask_review import (
    MaskGuess,
    mask_suggestions,
    without_rejected_masks,
)
from continuous_learning.labeling.shapes.shapes import (
    MASK,
    POLYGON,
    SHAPE_KINDS,
    ShapeInput,
    as_imported,
    as_reference,
    class_map,
    kept_shape,
    mask_paths,
    merge_shapes,
    polygon_of,
    shape_counts,
    shape_dataset_item,
    shape_signature,
)
from continuous_learning.projects.classes import find
from continuous_learning.projects.projects import (
    ANOMALY,
    CLASSIFICATION,
    DETECTION,
    SEGMENTATION,
    Project,
    Projects,
    require_type,
)

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 2
LEGACY_VERSION = 1  # a file with only the classification block (what the released versions write)
CLASS_FILTER_MAX = 50  # the most class ids a list or a summary takes in one filter
LABELS_FOLDER = "labels"
# The saved index of classification; another annotation type saves to labels.<type>.index.json
CACHE_FILE = "labels.index.json"
TYPES_KEY = "types"  # the blocks of the annotation types other than classification
# Annotation types whose label is the class of the whole image: only they take a class (set, bulk, import,
# suggestion).
IMAGE_CLASS_TYPES: frozenset[str] = frozenset({CLASSIFICATION, ANOMALY})
# Annotation types a classifier learns (the class of the whole image, trained with the class examples).
CLASSIFIER_TYPES: frozenset[str] = frozenset({CLASSIFICATION})
# Annotation types whose label is a set of boxes: only they take boxes, ``complete`` and ``absent``.
BOX_TYPES: frozenset[str] = frozenset({DETECTION})
# Annotation types whose label is a set of polygons and masks, with ``complete`` and ``absent``.
SHAPE_TYPES: frozenset[str] = frozenset({SEGMENTATION})
# Annotation types whose label is a set of objects: they have the states of boxes (``box_status``).
OBJECT_TYPES: frozenset[str] = BOX_TYPES | SHAPE_TYPES

HUMAN = "human"
CORRECTED = "corrected"
CONFIRMED = "confirmed"
ACCEPTED_BATCH = "accepted_batch"
MODEL = "model"
REJECTED = "rejected"
# Every provenance of D5; only the first four can be the source of a stored label.
SOURCES: tuple[str, ...] = (HUMAN, CORRECTED, CONFIRMED, ACCEPTED_BATCH, MODEL, REJECTED)
LABEL_SOURCES: tuple[str, ...] = (HUMAN, CORRECTED, CONFIRMED, ACCEPTED_BATCH)
# A person saw and decided these: they are part of the support and a bulk acceptance never replaces them.
REVIEWED_SOURCES: frozenset[str] = frozenset({HUMAN, CORRECTED, CONFIRMED})

UNLABELED = "unlabeled"
LABELED = "labeled"
BATCH = "batch"  # ``via`` of a label set for a whole selection
IMPORT = "import"  # ``via`` of a label that came with an imported dataset (the source is ``human``)
REFERENCE_SOURCE = "import"  # ``source`` of a reference label: it came with an imported dataset
MEASURE_SOME = "measure_some"  # ``via`` of a reference kept after teaching from a few
MEASURE_ALL = "measure_all"  # ``via`` of a reference when every label of the import is kept to measure
MEASURE_HAND = "measure_hand"  # ``via`` of a reference a person made by keeping labelled images to measure
# What ``Labels.import_class`` did with one image
SET = "set"  # it had no class
REPLACED = "replaced"  # it had another class and the import replaced it
KEPT = "kept"  # it had another class and the import left it
SAME = "same"  # it already had this class
SUGGESTION_KIND = "class"
SUGGESTION_ID = "s1"
HISTORY_MAX = 50  # the most replaced classes the history of an image keeps (the oldest go first)
CLICK = "click"  # ``via`` of a class picked with the pointer on the Label screen
KEY = "key"  # ``via`` of a class picked with a key on the Label screen
EDIT_VIAS: tuple[str, ...] = (CLICK, KEY)  # what a client may say about how a person set or cleared a class

LabelState = Literal["all", "unlabeled", "labeled"]
# What an image of an annotation type of boxes is: marked complete, with at least one box, or neither (empty)
BoxMarks = Literal["complete", "boxes", "empty"]
# The role of an image in the evaluation of a project: what it is for
ROLE_REFERENCE = "reference"  # has a reference label and no person labelled it: it measures
ROLE_SUPPORT = "support"  # has a class: it teaches
ROLE_UNLABELED = "unlabeled"  # nothing yet, or a reference that a person saw and cleared
Role = Literal["reference", "support", "unlabeled"]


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
    """

    class_id: str
    at: str
    via: str
    seen_at: str | None = None
    source: str = REFERENCE_SOURCE
    objects: tuple[JsonObject, ...] = ()
    complete: bool = False

    @property
    def marker(self) -> str:
        """Give what the index keeps of the reference.

        Returns:
            The class id, or ``BOX_REFERENCE`` for the reference of boxes.
        """
        return self.class_id or BOX_REFERENCE

    def to_json(self) -> JsonObject:
        """Turn the reference into its JSON shape.

        Returns:
            The JSON object (``class`` only for a class, ``objects`` and ``complete`` only for boxes,
            ``seen_at`` only when set).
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
        return cls(
            str(data.get("class", "")),
            str(data["at"]),
            str(data["via"]),
            None if seen is None else str(seen),
            str(data["source"]),
            tuple(dict(item) for item in data.get("objects", [])),
            bool(data.get("complete", False)),
        )


@dataclass(frozen=True)
class LabelRecord:
    """Everything known about the label of one image (the content of its file).

    Attributes:
        image_id: the image id.
        rev: the revision of the label of this annotation type; 0 for an image that never had a change in it.
        image_classes: the class of the image (at most one for now).
        objects: boxes, polygons and masks (not used yet; kept untouched).
        suggestions: guesses of a model, apart from the labels.
        rejected_suggestions: guesses a person refused.
        updated: ``{"by": provenance, "at": time}`` of the last change, None before the first.
        annotation_type: the annotation type the label belongs to.
        reference: the answer kept aside to measure (never part of the support), or None.
        complete: True when a person marked every object of the image as drawn (annotation types of boxes).
        absent: class ids a person marked "not here" on the image (annotation types of boxes).
        history: the classes the image had before, oldest first, each with who replaced it and when.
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

    @property
    def state(self) -> str:
        """Tell whether the image is labelled.

        Returns:
            ``labeled`` when it has a class, an object, the ``complete`` mark or a class marked absent, else
            ``unlabeled``.
        """
        return LABELED if self.image_classes or self.objects or self.complete or self.absent else UNLABELED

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
            and level of the guess of a model (the first of ``suggestions``), the boxes per class, the
            ``complete`` mark, the classes marked absent and the classes a person rejected as its suggestion.
        """
        item = self.class_label
        reference = self.reference
        guess = self.suggestions[0] if self.suggestions else {}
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
        )

    def block_json(self) -> JsonObject:
        """Turn the record into its block of the label file (the same keys for every annotation type).

        Returns:
            ``rev``, ``state``, ``image_classes``, ``objects``, ``suggestions``, ``rejected_suggestions`` and,
            when there are, ``updated`` (after the first change), ``reference``, ``complete``, ``absent`` and
            ``history``.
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
    if not record.suggestions or (record.reference is not None and record.reference.seen_at is None):
        return None
    guess = guess if guess is not None else record.suggestions[0]
    return {key: guess.get(key) for key in ("class", "level", "model", "run")}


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


def same_shape(data: JsonObject) -> JsonObject:
    """Bring a label file of format 1 to format 2: format 2 only adds the optional ``types``.

    Args:
        data: the content of format 1.

    Returns:
        The same content.
    """
    return data


MIGRATIONS: dict[int, Migration] = {LEGACY_VERSION: same_shape}


@dataclass(frozen=True)
class BulkFailure:
    """One image of a bulk label that could not be written.

    Attributes:
        image_id: the image id.
        code: the error code of the reason.
        params: the values for the text of that code.
    """

    image_id: str
    code: str
    params: Params = field(default_factory=dict)


@dataclass(frozen=True)
class BulkReport:
    """The result of labelling a selection: each image is its own write, so some can fail alone.

    Attributes:
        updated: the ids that were labelled, in the order asked.
        failed: the ids that were not, with the reason.
        boxes: the boxes that moved into labels (promoting the reference of boxes; 0 otherwise).
    """

    updated: tuple[str, ...]
    failed: tuple[BulkFailure, ...]
    boxes: int = 0


@dataclass(frozen=True)
class ImportedLabel:
    """What an imported class did to the label of one image.

    Attributes:
        outcome: ``set`` (no class before), ``replaced`` (another class was replaced), ``kept`` (another class
            was left as it was) or ``same`` (it already had the class).
        previous: the class id the image had before; None for ``set``.
    """

    outcome: str
    previous: str | None = None


@dataclass(frozen=True)
class ImportedBoxes:
    """What imported boxes did to the label (or the reference) of one image.

    Attributes:
        outcome: ``set`` (the image had no label), ``replaced`` (its boxes were replaced), ``kept`` (it had
            other boxes and they stay) or ``same`` (it already had these boxes).
        previous: how many boxes the image had before.
        boxes: how many boxes the import brought.
    """

    outcome: str
    previous: int
    boxes: int


@dataclass(frozen=True)
class ReferenceSummary:
    """Counts of the reference labels of a project (what measures the model).

    Attributes:
        total: images that have a reference and that no person labelled (the evaluation set).
        per_class: those images per reference class id, every class of the annotation type included.
        seen: images that left the evaluation because a person labelled them.
        paired: seen images that still have a class of a person, so the pair can be compared.
        agree: pairs where the person's class is the reference's.
    """

    total: int
    per_class: dict[str, int]
    seen: int
    paired: int
    agree: int


@dataclass(frozen=True)
class LabelSummary:
    """Counts of the labels of a project (what the Label area shows).

    Attributes:
        annotation_type: the annotation type counted.
        total_images: images of the project.
        labeled: images with a label in the annotation type (a class, or objects) and no suggestion
            waiting for an answer (an image with a drawn box and a suggested box nobody answered waits).
        unlabeled: ``total_images - labeled`` (an image with a damaged label file counts here).
        per_class: images per class id, every class of the annotation type included (0 when none); for an
            annotation type of boxes, the images with at least one box of the class.
        reference: the reference labels (the evaluation set and what left it).
        damaged: ids of images whose label file cannot be read.
        boxes_per_class: boxes per class id, every class included (0 for an annotation type without boxes).
        complete: images marked complete (every object drawn).
    """

    annotation_type: str
    total_images: int
    labeled: int
    unlabeled: int
    per_class: dict[str, int]
    reference: ReferenceSummary
    damaged: tuple[str, ...]
    boxes_per_class: dict[str, int] = field(default_factory=dict)
    complete: int = 0


@dataclass(frozen=True)
class LabelCounts:
    """What the labels of some images hold, summed over the annotation types of the project.

    Attributes:
        labels: labels with a class or objects (a person's, or accepted from a suggestion).
        references: reference labels kept to measure the model.
        suggestions: suggestions a model made and nobody answered yet.
    """

    labels: int
    references: int
    suggestions: int


def is_image_id(text: str) -> bool:
    """Tell whether a text has the shape of an image id (a label file is never opened for another text).

    Args:
        text: the text.

    Returns:
        True for 16 lower-case hex digits.
    """
    return ID_PATTERN.fullmatch(text) is not None


def is_labeled(entry: LabelEntry | None) -> bool:
    """Tell whether an entry has a label (a class or objects).

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when there is a class or an object.
    """
    return entry is not None and entry.labeled


def is_settled(entry: LabelEntry | None) -> bool:
    """Tell whether an entry has a label and no suggestion left to answer (the "Labeled" bucket).

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when there is a class or an object and no suggested box still waits for an answer.
    """
    return is_labeled(entry) and not has_suggestion(entry)


def role_of(entry: LabelEntry | None) -> str:
    """Tell what an image is for in the evaluation.

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        ``support`` when it has a class (it teaches), ``reference`` when it has a reference no person has seen
        (it measures), else ``unlabeled``.
    """
    if entry is None:
        return ROLE_UNLABELED
    if entry.class_id is not None:
        return ROLE_SUPPORT
    return ROLE_REFERENCE if entry.in_evaluation else ROLE_UNLABELED


def reference_summary(entries: Collection[LabelEntry], class_ids: Iterable[str]) -> ReferenceSummary:
    """Count the references of some entries.

    Args:
        entries: the entries of the images of the project.
        class_ids: the class ids of the annotation type (each gets a count, 0 when none).

    Returns:
        The evaluation set, the images that left it and the agreement of the pairs.
    """
    counts = Counter(entry.reference for entry in entries if entry.in_evaluation)
    pairs = [entry for entry in entries if entry.reference is not None and entry.seen]
    paired = [entry for entry in pairs if entry.class_id is not None]
    return ReferenceSummary(
        total=sum(counts.values()),
        per_class={class_id: counts.get(class_id, 0) for class_id in class_ids},
        seen=len(pairs),
        paired=len(paired),
        agree=sum(1 for entry in paired if entry.class_id == entry.reference),
    )


def ensure_image_class_type(annotation_type: str) -> None:
    """Check that the label of an annotation type is the class of the whole image.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the annotation type labels something else (boxes, masks, ...), which is not
            available yet.
    """
    if annotation_type not in IMAGE_CLASS_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(IMAGE_CLASS_TYPES)))


def ensure_classifier_type(annotation_type: str) -> None:
    """Check that an annotation type is learned by a classifier of its classes.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if it is not one (boxes, masks, anomaly, ...).
    """
    if annotation_type not in CLASSIFIER_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(CLASSIFIER_TYPES)))


def ensure_box_type(annotation_type: str) -> None:
    """Check that the label of an annotation type is a set of boxes.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the annotation type labels something else (the class of the image, masks, ...).
    """
    if annotation_type not in BOX_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(BOX_TYPES)))


def ensure_shape_type(annotation_type: str) -> None:
    """Check that the label of an annotation type is a set of polygons and masks.

    Args:
        annotation_type: the annotation type id.

    Raises:
        TypeNotAvailable: if the annotation type labels something else (the class of the image, boxes, ...).
    """
    if annotation_type not in SHAPE_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(SHAPE_TYPES)))


def object_kinds(annotation_type: str) -> frozenset[str]:
    """Give the kinds of objects the label of an annotation type holds.

    Args:
        annotation_type: the annotation type id.

    Returns:
        ``box`` for boxes, ``polygon`` and ``mask`` for segmentation, nothing for the class of an image.
    """
    if annotation_type in BOX_TYPES:
        return frozenset({BOX})
    if annotation_type in SHAPE_TYPES:
        return SHAPE_KINDS
    return frozenset()


def file_masks(stored: "LabelFile") -> set[str]:
    """Collect every mask file a label file points at (labels, suggestions, rejections and references).

    Args:
        stored: the label file.

    Returns:
        The ``png`` paths.
    """
    found: set[str] = set()
    for record in stored.records.values():
        found |= mask_paths(record.objects)
        found |= mask_paths(record.suggestions)
        found |= mask_paths(record.rejected_suggestions)
        if record.reference is not None:
            found |= mask_paths(record.reference.objects)
    return found


def has_class(entry: LabelEntry | None, class_id: str) -> bool:
    """Tell whether an image is labelled with a class: as its class, or with a box of that class.

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_id: the class id.

    Returns:
        True when the class of the image is ``class_id`` or the image has a box of it.
    """
    return entry is not None and (entry.class_id == class_id or entry.boxes_of(class_id) > 0)


def class_filter(class_id: str | Collection[str] | None) -> tuple[str, ...]:
    """Turn the class filter of a request (one id, several or none) into a tuple of ids.

    Args:
        class_id: a class id, a collection of them or None.

    Returns:
        The ids, without repeats and in order; empty when there is no class filter.

    Raises:
        InvalidRequest: if there are more than ``CLASS_FILTER_MAX`` ids (an unknown id is not an error: it
            matches no image).
    """
    if class_id is None:
        return ()
    ids = (class_id,) if isinstance(class_id, str) else tuple(dict.fromkeys(class_id))
    if len(ids) > CLASS_FILTER_MAX:
        raise InvalidRequest("class_id")
    return ids


def status_filter(status: Collection[str] | None, annotation_type: str) -> tuple[str, ...]:
    """Check the states asked for a list and give them without repeats.

    Args:
        status: the states, or None for no filter.
        annotation_type: the annotation type of the list.

    Returns:
        The states, in order; empty when there is no filter.

    Raises:
        InvalidRequest: if a state is not known, or the label of the annotation type is not a set of objects.
    """
    if status is None:
        return ()
    if annotation_type not in OBJECT_TYPES or any(item not in STATUSES for item in status):
        raise InvalidRequest("status")
    return tuple(dict.fromkeys(status))


def has_any_class(entry: LabelEntry | None, class_ids: Collection[str]) -> bool:
    """Tell whether an image is labelled with one of some classes (its class, or a box of one of them).

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_ids: the class ids; the filter is a union ("any of").

    Returns:
        True when ``has_class`` is true for at least one of them.
    """
    return any(has_class(entry, class_id) for class_id in class_ids)


def suggests_any_class(entry: LabelEntry | None, class_ids: Collection[str]) -> bool:
    """Tell whether an image nobody labelled shows a suggestion of one of some classes.

    An image kept to measure never does (its suggestion is hidden, so the class filter cannot reveal it).

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_ids: the class ids.

    Returns:
        True when the list may show the suggestion of the image and its class is one of ``class_ids``.
    """
    return entry is not None and shows_suggestion(entry) and entry.suggested in class_ids


def in_class_scope(entry: LabelEntry | None, class_ids: Collection[str]) -> bool:
    """Tell whether an image is in the scope of a class filter.

    That is: labelled with one of the classes, or shown with a suggestion of one of them.

    Args:
        entry: the entry of the index, or None for an image without a label file.
        class_ids: the class ids.

    Returns:
        True when the image is labelled with, or suggested as, one of the classes.
    """
    return has_any_class(entry, class_ids) or suggests_any_class(entry, class_ids)


def has_marks(entry: LabelEntry | None, marks: str) -> bool:
    """Tell whether an image of an annotation type of boxes is in a Data filter.

    Args:
        entry: the entry of the index, or None for an image without a label file.
        marks: ``complete`` (marked complete), ``boxes`` (at least one box) or ``empty`` (no box and not
            complete).

    Returns:
        True when the image is in the filter.
    """
    boxes = 0 if entry is None else sum(count for _, count in entry.boxes)
    complete = entry is not None and entry.complete
    if marks == "complete":
        return complete
    if marks == "boxes":
        return boxes > 0
    return boxes == 0 and not complete


def sort_useful(
    records: list[ImageRecord], entries: dict[str, LabelEntry], order: Sequence[str]
) -> list[ImageRecord]:
    """Sort images by a most useful order: the ones in it first, the others after, the held ones last.

    Args:
        records: the images, in import order.
        entries: the label index entry of each image.
        order: image ids, most useful first.

    Returns:
        The same images: those of ``order`` in its order, then the others, then the images kept to measure (an
        entry ``in_evaluation``), each of the last two in the order of ``records`` (the sort is stable).
    """
    place = {image_id: index for index, image_id in enumerate(order)}
    after = len(place)
    return sorted(records, key=partial(useful_rank, entries, place, after))


def useful_rank(
    entries: dict[str, LabelEntry], place: dict[str, int], after: int, record: ImageRecord
) -> tuple[int, int]:
    """Give the sort key of one image in a most useful order (see ``sort_useful``).

    Args:
        entries: the label index entry of each image.
        place: the position of each image of the order.
        after: the position given to an image that is not in the order.
        record: the image.

    Returns:
        ``(0, position)`` for an image of the order, ``(1, after)`` for another one and ``(2, after)`` for an
        image kept to measure.
    """
    entry = entries.get(record.id)
    if entry is not None and entry.in_evaluation:
        return 2, after
    position = place.get(record.id)
    return (1, after) if position is None else (0, position)


def cache_name(annotation_type: str) -> str:
    """Give the name of the file where the index of an annotation type is saved.

    Args:
        annotation_type: the annotation type id.

    Returns:
        ``labels.index.json`` for ``classification`` (the name the released versions use), else
        ``labels.<type>.index.json``.
    """
    return CACHE_FILE if annotation_type == CLASSIFICATION else f"labels.{annotation_type}.index.json"


def derive_support(entries: Iterable[LabelEntry], include_batch_accepted: bool = False) -> dict[str, str]:
    """Derive the training support from the labels. It is never stored.

    The support is ``human``, ``corrected`` and ``confirmed`` labels (D5); ``accepted_batch`` only when the
    project opted in. A model guess is never part of it (it is not a label at all).

    Args:
        entries: the labels (an entry without a class is skipped).
        include_batch_accepted: True when the project accepted bulk-accepted labels as support.

    Returns:
        Image id to class id, in the order of ``entries``.
    """
    allowed = REVIEWED_SOURCES | ({ACCEPTED_BATCH} if include_batch_accepted else frozenset())
    return {
        entry.image_id: entry.class_id
        for entry in entries
        if entry.class_id is not None and entry.source in allowed
    }


def _stratum(entry: LabelEntry, totals: Mapping[str, int]) -> str:
    """Give the class an image is drawn for when keeping images to measure.

    Args:
        entry: the entry of the index.
        totals: the boxes per class among the images that can be drawn (boxes only).

    Returns:
        The class of the image; for boxes, the rarest of the ones it has (``NO_CLASS`` for none).
    """
    if entry.class_id is not None:
        return entry.class_id
    if not entry.boxes:
        return NO_CLASS
    return min((class_id for class_id, _ in entry.boxes), key=lambda name: (totals[name], name))


def clean_source(source: str) -> str:
    """Check that a provenance can be stored as a label.

    Args:
        source: the provenance.

    Returns:
        The same text.

    Raises:
        InvalidProvenance: if it is not one of ``LABEL_SOURCES`` (``model`` and ``rejected`` are suggestions).
    """
    if source not in LABEL_SOURCES:
        raise InvalidProvenance(source, ", ".join(LABEL_SOURCES))
    return source


def box_block(record: LabelRecord) -> BoxBlock:
    """Give what a review of boxes reads from the label of an image.

    Args:
        record: the label of the annotation type of boxes.

    Returns:
        Its objects, suggestions, rejected suggestions, absent classes and ``complete`` mark.
    """
    return BoxBlock(
        record.objects, record.suggestions, record.rejected_suggestions, record.absent, record.complete
    )


class Labels:
    """The labels of the annotation types of the projects of a workspace.

    Writes run under the lock of the project (the one that class changes and deletes also use), so a class
    cannot be deleted while a label is being set to it. Labels stay editable while a job runs: only a project
    that is being deleted refuses them (it is gone by the time the lock is free). Every method takes the
    ``annotation_type`` (``classification`` by default); a project without that type gives ``type_not_found``.

    Attributes:
        projects: the project store.
        images: the image store (a label needs an image the project lists).
    """

    def __init__(self, projects: Projects, images: Images) -> None:
        self.projects = projects
        self.images = images
        self._indexes: dict[tuple[str, str], LabelIndex] = {}

    def path_of(self, project_id: str, image_id: str) -> Path:
        """Give where the label file of an image is (or would be).

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            ``<project>/labels/<image_id>.json``.
        """
        return self.projects.path_of(project_id) / LABELS_FOLDER / f"{image_id}{LABEL_SUFFIX}"

    def get(self, project_id: str, image_id: str, *, annotation_type: str = CLASSIFICATION) -> LabelRecord:
        """Read the label of an image in an annotation type.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type.

        Returns:
            The label; an image that was never labelled in the annotation type gives revision 0 and no class.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ImageNotFound: if the project does not list the image.
            DamagedFile: if its label file cannot be read.
            UnsupportedFormatVersion: if the file is newer than this version understands.
        """
        require_type(self.projects.get(project_id), annotation_type)
        self._ensure_image(project_id, image_id)
        return self._read(project_id, image_id).record(annotation_type)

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
            type is returned as it is.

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
            if not stored.has(annotation_type):
                return current
            kinds = object_kinds(annotation_type)
            stamp = now_iso()
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=(),
                objects=tuple(item for item in current.objects if item.get("kind") not in kinds),
                complete=False if kinds else current.complete,
                absent=() if kinds else current.absent,
                updated=stamp_of(HUMAN, stamp, how),
                history=with_history(current, HUMAN, how, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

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

    def set_shapes(
        self,
        project_id: str,
        image_id: str,
        shapes: Sequence[ShapeInput],
        rev: int,
        *,
        annotation_type: str,
        complete: bool = False,
        absent: Sequence[str] = (),
    ) -> LabelRecord:
        """Save the polygons and masks of an image with its ``complete`` mark and the classes marked absent.

        The request carries the whole state of the image after an edit, in paint order (see
        ``shapes.merge_shapes`` for how each object keeps its provenance); a mask sent without pixels keeps
        its stored file. The new mask files are written before the label file, and the files the label no
        longer points at are removed after it. The classes of the image, its suggestions and its reference
        are not touched.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: every polygon and mask of the image, in display order (a later one is painted on top).
            rev: the revision of the label in the annotation type that the client saw (0 when it had none).
            annotation_type: the annotation type; its label must be a set of polygons and masks.
            complete: True when every object (every region, in a semantic type) of every class is drawn.
            absent: class ids marked "not here"; none of them may have a shape on the image.

        Returns:
            The label as written, with the next revision; when nothing changed it is returned as it is (no
            write, same revision).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if a shape or an absent class is not a class of the annotation type.
            InvalidProvenance: if a new shape has a provenance that cannot be a label.
            ShapeInvalid: if a shape is not valid or an id is used twice.
            ShapeDegenerate: if a shape has no area.
            MaskInvalid: if a mask is not of the size of the image.
            AbsentHasShapes: if a class marked absent has a shape on the image.
            LabelConflict: if ``rev`` is not the current revision; the error carries the current label.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if a file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            return self._write_shapes(project_id, image_id, shapes, rev, annotation_type, complete, absent)

    def convert_shape(
        self,
        project_id: str,
        image_id: str,
        object_id: str,
        rev: int,
        to: str,
        *,
        annotation_type: str,
        tolerance: float = MASK_TO_POLYGON_TOLERANCE,
    ) -> LabelRecord:
        """Turn a polygon into a mask, or a mask into polygons, keeping its class, place and provenance rule.

        A mask of several parts (pixels joined by a side) gives one polygon per part: the largest keeps the
        id, the others are new objects right after it. The change is an edit of the geometry (``confirmed`` or
        ``accepted_batch`` becomes ``corrected``).

        Args:
            project_id: the project id.
            image_id: the image id.
            object_id: the id of the polygon or mask.
            rev: the revision of the label in the annotation type that the client saw.
            to: ``mask`` or ``polygon``.
            annotation_type: the annotation type; its label must be a set of polygons and masks.
            tolerance: for a mask, how far (in pixels) a vertex may be left out of the outline.

        Returns:
            The label as written; the same label when the object is already of that kind.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if ``to`` is not a kind of shape, or the image has no such object.
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file or the mask file cannot be read.
            WriteFailed: if a file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if to not in SHAPE_KINDS:
            raise InvalidRequest("to")
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            ensure_shape_type(annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            _, current = self._checked(project_id, image_id, annotation_type, rev)
            shapes = [item for item in current.objects if item.get("kind") in SHAPE_KINDS]
            target = next((item for item in shapes if item.get("id") == object_id), None)
            if target is None:
                raise InvalidRequest("object_id")
            if target.get("kind") == to:
                return current
            incoming: list[ShapeInput] = []
            for item in shapes:
                if item is not target:
                    incoming.append(kept_shape(item))
                elif to == MASK:
                    pixels = polygon_to_mask(polygon_of(item), record.width, record.height)
                    incoming.append(ShapeInput(object_id, str(item["class"]), MASK, mask=pixels))
                else:
                    pixels = self._mask_pixels(project_id, image_id, item, record.width, record.height)
                    for number, polygon in enumerate(mask_to_polygons(pixels, tolerance)):
                        incoming.append(
                            ShapeInput(
                                object_id if number == 0 else None,
                                str(item["class"]),
                                POLYGON,
                                points=polygon.points,
                                holes=polygon.holes,
                            )
                        )
            return self._write_shapes(
                project_id, image_id, incoming, rev, annotation_type, current.complete, current.absent
            )

    def mask_file(self, project_id: str, image_id: str, object_id: str, *, annotation_type: str) -> Path:
        """Give the PNG file of a mask of the label of an image (a reference is never served).

        Args:
            project_id: the project id.
            image_id: the image id.
            object_id: the id of the mask.
            annotation_type: the annotation type.

        Returns:
            The file.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if the label has no mask with that id.
            DamagedFile: if the label file cannot be read or the mask file is missing.
        """
        current = self.get(project_id, image_id, annotation_type=annotation_type)
        found = next(
            (item for item in current.objects if item.get("kind") == MASK and item.get("id") == object_id),
            None,
        )
        path = (
            None if found is None else resolve(self.projects.path_of(project_id), image_id, str(found["png"]))
        )
        if path is None:
            raise InvalidRequest("object_id")
        if not path.is_file():
            raise DamagedFile(path)
        return path

    def regions(self, project_id: str, image_id: str, *, annotation_type: str) -> dict[str, float]:
        """Read the regions of an image: the union of the polygons and masks of each class, one class a pixel.

        Objects are painted in the order of the label, so where two overlap the later one wins.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            Class id to the share of the image its region covers (0 to 1, rounded to 1e-6), for each class
            that has a pixel, in the order of the classes of the type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            ImageNotFound: if the project does not list the image.
            DamagedFile: if the label file or a mask file cannot be read.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        ensure_shape_type(annotation_type)
        record = self.images.load(project_id).get(image_id)
        if record is None:
            raise ImageNotFound(image_id)
        current = self._read(project_id, image_id).record(annotation_type)
        numbers = {
            item.id: number for number, item in enumerate(project.classes_of(annotation_type), start=1)
        }
        layers = []
        for item in current.objects:
            number = numbers.get(str(item.get("class")))
            if number is None or item.get("kind") not in SHAPE_KINDS:
                continue
            if item.get("kind") == POLYGON:
                pixels = polygon_to_mask(polygon_of(item), record.width, record.height)
            else:
                pixels = self._mask_pixels(project_id, image_id, item, record.width, record.height)
            layers.append((number, pixels))
        painted = class_map(layers, record.width, record.height)
        counts = np.bincount(painted.ravel(), minlength=len(numbers) + 1)
        size = max(painted.size, 1)
        return {
            class_id: round(int(counts[number]) / size, 6)
            for class_id, number in numbers.items()
            if counts[number]
        }

    def _write_shapes(
        self,
        project_id: str,
        image_id: str,
        shapes: Sequence[ShapeInput],
        rev: int,
        annotation_type: str,
        complete: bool,
        absent: Sequence[str],
    ) -> LabelRecord:
        """Save the polygons and masks of an image (see ``set_shapes``); the caller holds the project lock.

        Args:
            project_id: the project id.
            image_id: the image id.
            shapes: every polygon and mask of the image, in display order.
            rev: the revision the client saw.
            annotation_type: the annotation type.
            complete: the ``complete`` mark.
            absent: the classes marked absent.

        Returns:
            The label as written, or as it was when nothing changed.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        ensure_shape_type(annotation_type)
        for item in shapes:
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
        merged = merge_shapes(current.objects, shapes, image_id, record.width, record.height, stamp)
        drawn = {str(item.get("class")) for item in merged.objects if item.get("kind") in SHAPE_KINDS}
        for class_id in wanted_absent:
            if class_id in drawn:
                raise AbsentHasShapes(class_id)
        if (merged.objects, complete, wanted_absent) == (current.objects, current.complete, current.absent):
            return current  # nothing changed: no write
        folder = self.projects.path_of(project_id)
        for name, data in merged.files.items():
            write_mask(folder, image_id, name, data)
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=merged.objects,
            complete=complete,
            absent=wanted_absent,
            updated={"by": HUMAN, "at": stamp},
            reference=self._after_label(current.reference, None, stamp),
        )
        self._store(project_id, stored.with_record(changed), annotation_type)
        return changed

    def _mask_pixels(self, project_id: str, image_id: str, item: JsonObject, width: int, height: int) -> Mask:
        """Read the pixels of a stored mask.

        Args:
            project_id: the project id.
            image_id: the image id.
            item: the stored object of kind ``mask``.
            width: the width of the image in pixels.
            height: the height of the image in pixels.

        Returns:
            ``(height, width)`` booleans.

        Raises:
            DamagedFile: if the file is missing, outside the folder of the image or not a mask of its size.
        """
        folder = self.projects.path_of(project_id)
        path = resolve(folder, image_id, str(item.get("png", "")))
        if path is None:
            raise DamagedFile(folder / LABELS_FOLDER / f"{image_id}{LABEL_SUFFIX}")
        try:
            return decode_png(path.read_bytes(), width, height)
        except (OSError, AppError) as error:
            raise DamagedFile(path) from error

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

    def bulk_set(
        self,
        project_id: str,
        image_ids: Sequence[str],
        class_id: str,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> BulkReport:
        """Label a selection as a person (``human``, ``via: batch``); each image is one write.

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
        updated: list[str] = []
        failed: list[BulkFailure] = []
        for image_id in dict.fromkeys(image_ids):
            try:
                self._set_class(project_id, annotation_type, image_id, class_id, None, HUMAN, BATCH)
            except AppError as error:
                failed.append(BulkFailure(image_id, error.code, error.public_params))
            else:
                updated.append(image_id)
        return BulkReport(tuple(updated), tuple(failed))

    def review(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        *,
        batch: bool = False,
        annotation_type: str = CLASSIFICATION,
        run: str | None = None,
        use_as_example: bool = False,
    ) -> LabelRecord:
        """Answer the suggestion of an image: accept it, correct it or reject it (see ``review.py``).

        The class, model, run and level come from the stored suggestion, never from the client, and the label
        keeps them in ``from``. ``updated.via`` says which answer it was, so ``undo_review`` can take it back.
        For an annotation type of boxes the unit is one suggested box (``box_review.py``).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers; exactly one (the class of an image), or for boxes one or more of the same action
                on different suggested boxes (one write, one undo).
            batch: True for the batch action: ``accept`` writes ``accepted_batch`` (the only way to it).
            annotation_type: the annotation type; its label is the class of the whole image or a set of boxes.
            run: the run of the suggestion the screen showed; when given and the stored suggestion comes from
                another run (a newer version replaced it), nothing is written. None skips the check (older
                clients).
            use_as_example: boxes only: with ``batch``, the accepted box also teaches (explicit opt-in).

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class nor a set of boxes.
            ImageNotFound: if the project does not list the image.
            InvalidRequest: if there is not exactly one answer, the action is unknown, ``correct`` names no
                class or the suggested one, or ``batch`` is used for anything but ``accept``, or a ``bbox``
                comes with a class of the whole image.
            AbsentHasBoxes: if a box would get a class marked "not here" on the image.
            NoSuggestion: if the image has no live suggestion with that id (a person labelled it, or none), or
                the answer is ``accept``, ``correct`` or ``reject`` on a "Don't know" (the model offers no
                class: a class chosen there is a plain label, and there is no guess to reject).
            ClassNotFound: if ``correct`` names a class the annotation type does not have.
            SuggestionChanged: if ``run`` is given and the stored suggestion comes from another run.
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type in BOX_TYPES:
            return self._review_box(
                project_id, image_id, rev, ops, batch, annotation_type, run, use_as_example
            )
        if annotation_type in SHAPE_TYPES:
            if use_as_example:
                raise InvalidRequest("use_as_example")
            return self._review_mask(project_id, image_id, rev, ops, batch, annotation_type, run)
        if len(ops) != 1:
            raise InvalidRequest("ops")
        (op,) = ops
        ensure_image_class_type(annotation_type)
        if use_as_example or op.bbox is not None:
            raise InvalidRequest("use_as_example" if use_as_example else "bbox")
        if op.action not in (ACCEPT, CORRECT, REJECT) or (batch and op.action != ACCEPT):
            raise InvalidRequest("action")
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            guess = current.suggestions[0] if current.class_label is None and current.suggestions else None
            if guess is None or guess.get("id") != op.suggestion_id:
                raise NoSuggestion(image_id)
            if run is not None and guess.get("run") != run:
                raise SuggestionChanged(
                    image_id, guess.get("model"), guess.get("run"), changed_guess(current)
                )
            stamp = now_iso()
            if op.action == REJECT:
                if guess.get("level") == DONT_KNOW:
                    raise NoSuggestion(image_id)  # nothing was offered, so there is nothing to reject
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    suggestions=current.suggestions[1:],
                    rejected_suggestions=(*current.rejected_suggestions, {**guess, "rejected_at": stamp})[
                        -HISTORY_MAX:
                    ],
                    updated={"by": HUMAN, "at": stamp, "via": REJECT},
                )
            else:
                changed = self._answered(project, annotation_type, current, guess, op, batch, stamp)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def undo_review(
        self, project_id: str, image_id: str, rev: int, *, annotation_type: str = CLASSIFICATION
    ) -> LabelRecord:
        """Take back the last review write of an image: it is pending review again.

        An accepted or corrected label is removed (it goes to the history, as any replaced class); a rejected
        suggestion comes back. For boxes, the box an answer added goes and its suggestion comes back. The
        reference of an image that left the measure stays seen (the measure cannot be given back).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type; its label is the class of the whole image or a set of boxes.

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class nor a set of boxes.
            ImageNotFound: if the project does not list the image.
            LabelConflict: if ``rev`` is not the current revision.
            NothingToUndo: if the last write of the image is not a review.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type in BOX_TYPES:
            return self._undo_box(project_id, image_id, rev, annotation_type)
        if annotation_type in SHAPE_TYPES:
            return self._undo_mask(project_id, image_id, rev, annotation_type)
        ensure_image_class_type(annotation_type)
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            via = (current.updated or {}).get("via")
            item = current.class_label
            stamp = now_iso()
            updated: JsonObject = {"by": HUMAN, "at": stamp, "via": UNDO}
            if via in (ACCEPT, CORRECT) and item is not None and item.origin is not None:
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    image_classes=(),
                    updated=updated,
                    history=with_history(current, HUMAN, UNDO, stamp),
                )
            elif via == REJECT and current.rejected_suggestions:
                back = dict(current.rejected_suggestions[-1])
                back.pop("rejected_at", None)
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    suggestions=current.suggestions or (back,),
                    rejected_suggestions=current.rejected_suggestions[:-1],
                    updated=updated,
                )
            else:
                raise NothingToUndo(image_id)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def forget_rejection(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        class_id: str,
        *,
        restore: bool = False,
        annotation_type: str = CLASSIFICATION,
    ) -> LabelRecord:
        """Take back the rejections of one class on an image (Info > Forget), or give them back (its Undo).

        The rejections stay in ``rejected_suggestions`` with ``forgotten_at``, so the history still says what
        happened; a forgotten one no longer changes the next suggestion. The suggestion on the image now is
        not rewritten: the next version (or the version made current) offers the class again. In a type of
        boxes the rejected boxes of the class are forgotten: the next suggestions may offer them again; in the
        segmentation type the rejected masks and regions of the class.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            class_id: the class whose rejections are forgotten.
            restore: True to give back the rejections forgotten last (the Undo of the toast).
            annotation_type: the annotation type; its label must be the class of the whole image or a set of
                boxes.

        Returns:
            The label as written, with the next revision.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is neither a class of the whole image nor
                boxes.
            ImageNotFound: if the project does not list the image.
            NothingToUndo: if the image has no such rejection to forget (or to give back).
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        if annotation_type not in OBJECT_TYPES:
            ensure_image_class_type(annotation_type)
        kinds = (
            {BOX_KIND}
            if annotation_type in BOX_TYPES
            else set(MASK_SUGGESTION_KINDS)
            if annotation_type in SHAPE_TYPES
            else {SUGGESTION_KIND}
        )
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = now_iso()
            items: list[JsonObject] = []
            touched = False
            for item in current.rejected_suggestions:
                same = item.get("class") == class_id and item.get("kind", SUGGESTION_KIND) in kinds
                if same and restore and item.get("forgotten_at") is not None:
                    item = {key: value for key, value in item.items() if key != "forgotten_at"}
                    touched = True
                elif same and not restore and item.get("forgotten_at") is None:
                    item = {**item, "forgotten_at": stamp}
                    touched = True
                items.append(item)
            if not touched:
                raise NothingToUndo(image_id)
            changed = replace(
                current,
                rev=current.rev + 1,
                rejected_suggestions=tuple(items),
                updated={"by": HUMAN, "at": stamp, "via": FORGET},
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _review_box(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        batch: bool,
        annotation_type: str,
        run: str | None = None,
        use_as_example: bool = False,
    ) -> LabelRecord:
        """Answer suggested boxes of an image (``Labels.review`` for an annotation type of boxes).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers: the same action on one or more suggested boxes, written together.
            batch: True for the batch action.
            annotation_type: the annotation type of boxes.
            run: the run of the suggestion the screen showed; another run stored under that id means a newer
                version replaced it (``SuggestionChanged``). None skips the check.
            use_as_example: with ``batch``, the accepted box also teaches.

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            for op in ops:
                if op.action == CORRECT and op.class_id is not None:
                    find(project, op.class_id, annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = now_iso()
            for op in ops:
                shown = next(
                    (item for item in current.suggestions if item.get("id") == op.suggestion_id), None
                )
                if run is not None and shown is not None and shown.get("run") != run:
                    raise SuggestionChanged(
                        image_id, shown.get("model"), shown.get("run"), changed_guess(current, shown)
                    )
            block, updated = review_many(box_block(current), ops, batch, stamp, use_as_example)
            seen = (
                current.reference
                if ops[0].action == REJECT
                else self._after_label(current.reference, None, stamp)
            )
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=block.objects,
                suggestions=block.suggestions,
                rejected_suggestions=block.rejected_suggestions,
                updated=updated,
                reference=seen,
                complete=block.complete,
                absent=block.absent,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _undo_box(self, project_id: str, image_id: str, rev: int, annotation_type: str) -> LabelRecord:
        """Take back the last answer to a suggested box (``Labels.undo_review`` for boxes).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type of boxes.

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            block, updated = undo_boxes(box_block(current), current.updated, now_iso())
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=block.objects,
                suggestions=block.suggestions,
                rejected_suggestions=block.rejected_suggestions,
                updated=updated,
                complete=block.complete,
                absent=block.absent,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _review_mask(
        self,
        project_id: str,
        image_id: str,
        rev: int,
        ops: Sequence[ReviewOp],
        batch: bool,
        annotation_type: str,
        run: str | None = None,
    ) -> LabelRecord:
        """Answer suggested masks or regions of an image (``Labels.review`` for the segmentation type).

        The PNG files of new objects are written before the label, and the files nothing points at are
        removed after it (``_store``). The answer is one write whatever the number of objects it adds.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            ops: the answers: the same action on one or more suggestions, written together.
            batch: True for the batch action.
            annotation_type: the annotation type of polygons and masks.
            run: the run of the suggestion the screen showed; another run stored under that id means a newer
                version replaced it (``SuggestionChanged``). None skips the check.

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            for op in ops:
                if op.action == CORRECT and op.class_id is not None:
                    find(project, op.class_id, annotation_type)
            record = self.images.load(project_id).get(image_id)
            if record is None:
                raise ImageNotFound(image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            stamp = now_iso()
            for op in ops:
                shown = next(
                    (item for item in current.suggestions if item.get("id") == op.suggestion_id), None
                )
                if run is not None and shown is not None and shown.get("run") != run:
                    raise SuggestionChanged(
                        image_id, shown.get("model"), shown.get("run"), changed_guess(current, shown)
                    )
            load = partial(self._mask_pixels, project_id, image_id, width=record.width, height=record.height)
            answer = review_many_masks(box_block(current), ops, batch, stamp, image_id, load)
            folder = self.projects.path_of(project_id)
            for name, data in answer.files.items():
                write_mask(folder, image_id, name, data)
            block = answer.block
            seen = (
                current.reference
                if ops[0].action == REJECT
                else self._after_label(current.reference, None, stamp)
            )
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=block.objects,
                suggestions=block.suggestions,
                rejected_suggestions=block.rejected_suggestions,
                updated=answer.updated,
                reference=seen,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _undo_mask(self, project_id: str, image_id: str, rev: int, annotation_type: str) -> LabelRecord:
        """Take back the last answer to a suggested mask or region (``Labels.undo_review`` for segmentation).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision of the label in the annotation type that the client saw.
            annotation_type: the annotation type of polygons and masks.

        Returns:
            The label as written, with the next revision.
        """
        with self.projects.lock(project_id):
            require_type(self.projects.get(project_id), annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            block, updated = undo_masks(box_block(current), current.updated, now_iso())
            changed = replace(
                current,
                rev=current.rev + 1,
                objects=block.objects,
                suggestions=block.suggestions,
                rejected_suggestions=block.rejected_suggestions,
                updated=updated,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _answered(
        self,
        project: Project,
        annotation_type: str,
        current: LabelRecord,
        guess: JsonObject,
        op: ReviewOp,
        batch: bool,
        stamp: str,
    ) -> LabelRecord:
        """Build the label of an accepted or corrected suggestion (the caller holds the lock and stores it).

        Args:
            project: the project.
            annotation_type: the annotation type.
            current: the label before the answer (no class, a live suggestion).
            guess: the live suggestion.
            op: the answer (``accept`` or ``correct``).
            batch: True for the batch action (``accepted_batch``).
            stamp: the time of the write.

        Returns:
            The label with the class, its provenance and ``from``.

        Raises:
            NoSuggestion: if the suggestion is "Don't know" (no class to accept or correct).
            InvalidRequest: if ``correct`` names no class. Naming the suggested class is an ``accept``: the
                label is ``confirmed``, never ``corrected``.
            ClassNotFound: if ``correct`` names a class the annotation type does not have.
        """
        level = guess.get("level")
        suggested = str(guess.get("class") or "")
        if level == DONT_KNOW or not suggested:
            raise NoSuggestion(current.image_id)
        origin: JsonObject = {
            "model": guess.get("model"),
            "run": guess.get("run"),
            "level": level,
            "class": suggested,
        }
        if op.action == ACCEPT or op.class_id == suggested:  # the same class as the guess is an accept
            class_id = suggested
            source = ACCEPTED_BATCH if batch else CONFIRMED
            via = BATCH if batch else None
        else:
            if op.class_id is None:
                raise InvalidRequest("class_id")
            find(project, op.class_id, annotation_type)
            class_id, source, via = op.class_id, CORRECTED, None
        return replace(
            current,
            rev=current.rev + 1,
            image_classes=(ClassLabel(class_id, source, stamp, via, origin),),
            updated={"by": source, "at": stamp, "via": op.action},
            reference=self._after_label(current.reference, via, stamp),
        )

    def suggest(
        self,
        project_id: str,
        image_id: str,
        class_id: str,
        score: float,
        model: int,
        run: str,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> LabelRecord:
        """Store the guess of a model for an image, apart from the labels.

        A guess never changes ``image_classes`` or ``rev``: what a person decided stays as it is and a person
        who is editing does not get a conflict because a job wrote a guess. It replaces the previous guess.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the guessed class; it must be a class of the annotation type.
            score: the score of the guess, 0 to 1.
            model: the number of the model version that guessed.
            run: the id of the run (round) that produced it.
            annotation_type: the annotation type; its label must be the class of the whole image.

        Returns:
            The label with the guess in ``suggestions``.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the annotation type has no such class.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
        """
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored = self._read(project_id, image_id)
            guess: JsonObject = {
                "id": SUGGESTION_ID,
                "kind": SUGGESTION_KIND,
                "class": class_id,
                "score": float(score),
                "model": model,
                "run": run,
            }
            changed = replace(stored.record(annotation_type), suggestions=(guess,))
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def suggest_many(
        self,
        project_id: str,
        guesses: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> int:
        """Store the guesses of a model for many images, apart from the labels.

        Like ``suggest`` for each image (``image_classes`` and ``rev`` never change), but an image that
        already has a class keeps its file as it is: a guess is only for images nobody labelled. Each image
        is one write under the lock of the project, so a person who labels meanwhile is never kept waiting
        for the whole batch. The classes a person rejected on an image (and that still exist) are taken out
        of its guess (``review.apply_rejections``): the next class is offered, at most Uncertain. In the
        anomaly type a rejected defect class rejects every defect class there (``review.side_rejections``).

        Args:
            project_id: the project id.
            guesses: ``(image id, guess)``; a guess has ``class`` (a class of the annotation type), ``score``,
                ``level``, ``model``, ``run`` and may carry more keys (``margin``, ``top``, ``near``). Its
                ``id`` and ``kind`` are filled in. Ids the project does not list are skipped.
            annotation_type: the annotation type; its label must be the class of the whole image.

        Returns:
            How many images got the guess.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ClassNotFound: if a guess names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        known = self.images.load(project_id)
        written = 0
        for image_id, guess in guesses:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                find(project, str(guess["class"]), annotation_type)
                ensure_image_class_type(annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                if current.class_label is not None:
                    continue
                classes = project.classes_of(annotation_type)
                existing = {item.id for item in classes}
                rejected: Sequence[str] = [
                    name for name in rejected_classes(current.rejected_suggestions) if name in existing
                ]
                if annotation_type == ANOMALY:
                    rejected = side_rejections(rejected, [item.id for item in classes if not item.reserved])
                shown = apply_rejections(guess, rejected)
                changed = replace(
                    current, suggestions=({"id": SUGGESTION_ID, "kind": SUGGESTION_KIND, **shown},)
                )
                self._store(project_id, stored.with_record(changed), annotation_type)
                written += 1
        return written

    def suggest_boxes_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = DETECTION,
    ) -> int:
        """Store the boxes a model guessed for many images as suggestions of kind ``box``, apart from labels.

        Only an image nobody labelled in the annotation type gets them (no box, no ``complete``, no class
        marked absent); they replace its previous suggestions, ``rejected_suggestions`` stay, and ``rev`` and
        the boxes never change. A box that repeats a rejection of the image (same class, IoU 0.5) is left out
        until the rejection is forgotten. Each image is one write under the lock of the project.

        Args:
            project_id: the project id.
            answers: ``(image id, answer)``; an answer is ``{boxes: [{class, bbox, score, level}], model,
                run}``. Ids the project does not list are skipped.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            How many images got new suggestions.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ClassNotFound: if a box names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        known = self.images.load(project_id)
        written = 0
        for image_id, answer in answers:
            if image_id not in known:
                continue
            boxes = list(answer.get("boxes") or [])
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                for item in boxes:
                    find(project, str(item["class"]), annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                shown = without_rejected(boxes, current.rejected_suggestions)
                guesses = box_suggestions(shown, int(answer["model"]), str(answer["run"]))
                if current.state == LABELED or guesses == current.suggestions:
                    continue
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=guesses)), annotation_type
                )
                written += 1
        return written

    def suggest_masks_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, Sequence[MaskGuess], int, str]],
        *,
        kind: str,
        annotation_type: str = SEGMENTATION,
    ) -> int:
        """Store the masks or regions a model guessed for many images as suggestions, apart from labels.

        Only an image nobody labelled in the annotation type gets them (no object, no ``complete``, no class
        marked absent); they replace its previous suggestions, ``rejected_suggestions`` stay, and ``rev`` and
        the objects never change. The pixels go to PNG files under ``masks/<image id>/``, written before the
        label, and the files no label points at are removed with the write. A guess that repeats a rejection
        of the image (same class, IoU 0.5) is left out until the rejection is forgotten. Each image is one
        write under the lock of the project; ``answers`` is read one image at a time, so the masks of every
        image are never in memory together.

        Args:
            project_id: the project id.
            answers: ``(image id, guesses, model, run)``; ids the project does not list are skipped.
            kind: ``mask`` (separate objects) or ``region`` (the pixels of a class).
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            How many images got new suggestions.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            InvalidRequest: if ``kind`` is not ``mask`` or ``region``.
            ClassNotFound: if a guess names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_shape_type(annotation_type)
        if kind not in MASK_SUGGESTION_KINDS:
            raise InvalidRequest("kind")
        known = self.images.load(project_id)
        folder = self.projects.path_of(project_id)
        written = 0
        for image_id, guesses, model, run in answers:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                for guess in guesses:
                    find(project, guess.class_id, annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                if current.state == LABELED:
                    continue
                shown = without_rejected_masks(guesses, current.rejected_suggestions, kind, folder, image_id)
                suggestions, files = mask_suggestions(shown, image_id, kind, model, run)
                if suggestions == current.suggestions:
                    continue
                for name, data in files.items():
                    write_mask(folder, image_id, name, data)
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=suggestions)), annotation_type
                )
                written += 1
        return written

    def suggest_checks_many(
        self,
        project_id: str,
        answers: Iterable[tuple[str, JsonObject]],
        *,
        annotation_type: str = DETECTION,
    ) -> int:
        """Flag the images marked as having no object where a version found boxes (suggestions to check).

        An image marked complete with no box, or with a class marked absent and no box, keeps its label; the
        boxes of the answer that contradict a mark (``box_review.contradicting``) become suggestions with
        ``check: true``, which replace its previous checks. An image whose answer contradicts nothing loses
        its previous checks. An image that still has other suggestions to review, or where a person already
        rejected a check of the same version, is left alone, as is a box that repeats a rejection.

        Args:
            project_id: the project id.
            answers: ``(image id, answer)``; an answer is ``{boxes: [{class, bbox, score, level}], model,
                run}``. Ids the project does not list are skipped.
            annotation_type: the annotation type; its label must be a set of boxes.

        Returns:
            How many images have checks after the write.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of boxes.
            ClassNotFound: if a box names a class the annotation type does not have.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_box_type(annotation_type)
        known = self.images.load(project_id)
        flagged = 0
        for image_id, answer in answers:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                for item in answer.get("boxes") or []:
                    find(project, str(item["class"]), annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                model = int(answer["model"])
                others = [item for item in current.suggestions if not item.get("check")]
                if current.objects or not (current.complete or current.absent) or others:
                    continue
                if checked_by(current.rejected_suggestions, model):
                    continue
                found = contradicting(list(answer.get("boxes") or []), current.complete, current.absent)
                shown = without_rejected(found, current.rejected_suggestions)
                checks = box_suggestions(shown, model, str(answer["run"]), check=True)
                flagged += int(bool(checks))
                if checks == current.suggestions:
                    continue
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=checks)), annotation_type
                )
        return flagged

    def import_class(
        self,
        project_id: str,
        image_id: str,
        class_id: str,
        replace_existing: bool,
        *,
        annotation_type: str = CLASSIFICATION,
    ) -> ImportedLabel:
        """Set the class that came with an imported dataset: ``human``, ``via: import``.

        An image that already has a different class keeps it unless ``replace_existing`` is True; the answer
        says which of the two happened so the import report can list the conflicts. Nothing is written when
        the image already has the class.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must be a class of the annotation type.
            replace_existing: True to replace a different class, False to keep it.
            annotation_type: the annotation type; its label must be the class of the whole image.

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
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            before = self._read(project_id, image_id).record(annotation_type).class_label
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
                seen = now_iso()  # a person labelled it already: the pair counts from the start
            reference = ReferenceLabel(class_id, now_iso(), via, seen)
            changed = replace(current, reference=reference)
            self._store(project_id, stored.with_record(changed), annotation_type)
            return ImportedLabel(
                SET if before is None else REPLACED, None if before is None else before.class_id
            )

    def promote_reference(
        self, project_id: str, image_ids: Sequence[str], *, annotation_type: str = CLASSIFICATION
    ) -> BulkReport:
        """Turn the reference labels of some images into examples (``human``, ``via: import``), by request.

        The reference moves into the label: the image is no longer part of the evaluation. For the class of
        the image that is its class; for boxes they are the boxes (each ``human`` with ``via: import``) and
        the ``complete`` mark of the reference. An image without a reference, or that a person already
        labelled, is not changed. Each image is its own write.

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

    def reserve(
        self, project_id: str, image_ids: Sequence[str], *, annotation_type: str = CLASSIFICATION
    ) -> BulkReport:
        """Keep labelled images to measure the models: the label of each moves into its reference.

        The reverse of ``promote_reference``: the class (or the boxes and the ``complete`` mark) the person
        gave the image become its reference, the image stops teaching and the measure uses it. An image
        with no label, or that already has a reference, is not changed. Each image is its own write.

        Args:
            project_id: the project id.
            image_ids: the images; repeated ids count once.
            annotation_type: the annotation type; its label must be the class of the whole image or boxes.

        Returns:
            The ids that were reserved, the ones that failed with the reason (``not_reservable``) and the
            number of boxes that moved into references.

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
                boxes += self._reserve(project_id, annotation_type, image_id)
            except AppError as error:
                failed.append(BulkFailure(image_id, error.code, error.public_params))
            else:
                updated.append(image_id)
        return BulkReport(tuple(updated), tuple(failed), boxes)

    def reserve_share(
        self, project_id: str, percent: int, *, annotation_type: str = CLASSIFICATION
    ) -> BulkReport:
        """Keep a share of the labelled images to measure, drawn at random and stratified by class.

        Only images that have a label and no reference take part (see ``labeling/classes/reserve.py``).
        For boxes an image counts for the rarest class it has.

        Args:
            project_id: the project id.
            percent: the share of each class to keep, from 1 to 90.
            annotation_type: the annotation type; its label must be the class of the whole image or boxes.

        Returns:
            As ``reserve`` for the images drawn (none when no class has two labelled images).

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
                if image_id in known and entry.labeled and entry.reference is None
            ]
        totals: Counter[str] = Counter()
        for entry in entries:
            totals.update(dict(entry.boxes))
        items = [(entry.image_id, _stratum(entry, totals)) for entry in entries]
        chosen = choose_reserved(items, percent, default_seed(project_id))
        return self.reserve(project_id, chosen, annotation_type=annotation_type)

    def summary(self, project_id: str, *, annotation_type: str = CLASSIFICATION) -> LabelSummary:
        """Count the labels of an annotation type from the index (no label file is read).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The totals, the count per class, the reference labels and the damaged label files.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            found = [entry for image_id, entry in index.entries.items() if image_id in known]
            damaged = tuple(sorted(image_id for image_id in index.damaged if image_id in known))
        counts = Counter(entry.class_id for entry in found if entry.class_id is not None)
        boxes: Counter[str] = Counter()
        for entry in found:
            counts.update(class_id for class_id, _ in entry.boxes)
            boxes.update(dict(entry.boxes))
        # an image whose suggestions wait for an answer is in review, not labeled (as in ``review_counts``)
        labeled = sum(1 for entry in found if entry.labeled and not is_pending(entry))
        class_ids = [item.id for item in project.classes_of(annotation_type)]
        reference = reference_summary(found, class_ids)
        if any(entry.reference == BOX_REFERENCE for entry in found):
            reference = replace(
                reference, per_class=self._reference_box_images(project_id, annotation_type, found, class_ids)
            )
        return LabelSummary(
            annotation_type=annotation_type,
            total_images=len(known),
            labeled=labeled,
            unlabeled=len(known) - labeled,
            per_class={class_id: counts.get(class_id, 0) for class_id in class_ids},
            damaged=damaged,
            reference=reference,
            boxes_per_class={class_id: boxes.get(class_id, 0) for class_id in class_ids},
            complete=sum(1 for entry in found if entry.complete),
        )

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

    def list_images(
        self,
        project_id: str,
        state: LabelState,
        offset: int,
        limit: int,
        class_id: str | Collection[str] | None = None,
        *,
        annotation_type: str = CLASSIFICATION,
        only: Sequence[str] | None = None,
        role: Role | None = None,
        level: str | Collection[str] | None = None,
        marks: BoxMarks | None = None,
        status: Collection[str] | None = None,
        suggested: bool | None = None,
        include_reference: bool = False,
        review_order: bool = False,
        useful_order: Sequence[str] | None = None,
        check: bool = False,
        name: str | None = None,
    ) -> tuple[int, list[tuple[ImageRecord, LabelEntry | None]]]:
        """Give one page of the images of a project, filtered by label state or class in a type.

        Args:
            project_id: the project id.
            state: ``all``, ``labeled`` or ``unlabeled``.
            offset: how many matching images to skip.
            limit: the most images to return.
            class_id: a class id, or several (any of them): only the images labelled with it, or with a box
                of it (in a ``suggested`` or ``level`` list: the images whose suggestion shown by the list is
                of that class; an image kept to measure never matches by its hidden suggestion). It composes
                (AND) with ``state``, ``suggested``, ``level`` and ``only``; ``role`` and ``marks`` ignore it.
            annotation_type: the annotation type whose labels filter and go with each image.
            only: when given, only these image ids (a task or a job), in this order; ids the project does not
                have are skipped.
            role: when given, only the images with this role (``reference``, ``support`` or ``unlabeled``, see
                ``role_of``); ``state`` and ``class_id`` are then ignored.
            level: when given, only the images nobody labelled whose suggestion has this level, or one of
                these levels (``likely``, ``uncertain`` or ``dont_know``); ``state`` is then ignored.
            marks: when given, only the images of an annotation type of boxes that are ``complete``, have
                ``boxes`` or are ``empty`` (no box and not complete); ``state`` and ``class_id`` are then
                ignored.
            status: for an annotation type of boxes, only the images in one of these states (``to_label``,
                ``in_progress``, ``complete`` or ``no_object``, see ``box_status``); it composes (AND) with
                the other filters but ``marks`` and ``role``, which ignore it. ``to_label`` leaves out the
                images pending review (they are in Suggestions to review).
            suggested: True for only the images pending review (no label and a suggestion, see
                ``review.is_pending``), of ``level`` when given; False for only the images to label (no label
                and not pending, and not kept to measure unless ``include_reference``); ``state`` and
                ``role`` are then ignored.
            include_reference: True to keep the images whose reference no person has seen in a ``suggested``
                filter (by default they are held back, so the measure stays blind); they never match ``level``
                and go after every level in the review order, so their level is not revealed.
            review_order: with ``suggested``, sort Uncertain, Don't know, then Likely (import order inside a
                level); the order is stable, so a page boundary never repeats an image.
            useful_order: with ``suggested`` (True or False), the most useful order of a version (image ids,
                ``ml/ranking.py``): the images in it first in that order, then the others in import order, and
                the images kept to measure last in import order whatever the file says, so their place reveals
                nothing. It replaces ``review_order``; the filter and the total stay the same.
            check: with ``suggested``, only the images to check: marked as having no object, with a suggested
                box of a version (``review.is_check``).
            name: when given (and not blank), only the images whose file name contains this text, ignoring
                case; it composes (AND) with every other filter, ``role`` and ``marks`` included.

        Returns:
            The number of matching images and the page, in import order (the order of ``only`` when given,
            the review order when asked), each image with its entry in the annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            InvalidRequest: if ``status`` is given for a type that is not of boxes, names an unknown state or
                ``class_id`` has too many ids.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        statuses = status_filter(status, annotation_type)
        known = self.images.load(project_id)
        records: Collection[ImageRecord] = (
            known.values() if only is None else [known[item] for item in only if item in known]
        )
        part = (name or "").strip().casefold()
        if part:
            records = [item for item in records if part in item.name.casefold()]
        entries = self._index(project_id, annotation_type).entries
        chosen: Sequence[ImageRecord] | Iterable[ImageRecord]
        levels = () if level is None else (level,) if isinstance(level, str) else tuple(level)
        wanted_classes = class_filter(class_id)
        if marks is not None:
            chosen = [item for item in records if has_marks(entries.get(item.id), marks)]
        elif role is not None and suggested is None and not levels:
            chosen = [item for item in records if role_of(entries.get(item.id)) == role]
        elif suggested is False:
            chosen = [
                item
                for item in records
                if not is_labeled(entries.get(item.id))
                and not is_pending(entries.get(item.id), (), include_reference)
                and not is_kept(entries.get(item.id), include_reference)
            ]
            if wanted_classes:
                chosen = [item for item in chosen if has_any_class(entries.get(item.id), wanted_classes)]
        elif suggested or levels:
            pending = [
                item for item in records if is_pending(entries.get(item.id), levels, include_reference)
            ]
            if wanted_classes:
                pending = [
                    item for item in pending if suggests_any_class(entries.get(item.id), wanted_classes)
                ]
            if check:
                pending = [item for item in pending if is_check(entries.get(item.id))]
            if suggested and review_order:
                pending.sort(key=lambda item: review_rank(entries.get(item.id)))
            chosen = pending
        else:
            chosen = [
                item
                for item in records
                if state == "all" or is_settled(entries.get(item.id)) == (state == LABELED)
            ]
            if wanted_classes:
                chosen = [item for item in chosen if has_any_class(entries.get(item.id), wanted_classes)]
        if statuses and marks is None and not (role is not None and suggested is None and not levels):
            chosen = [
                item for item in chosen if has_status(entries.get(item.id), statuses, include_reference)
            ]
        if useful_order is not None and suggested is not None:
            chosen = sort_useful(list(chosen), entries, useful_order)
        total = len(chosen)
        page = islice(chosen, offset, offset + limit)
        return total, [(item, entries.get(item.id)) for item in page]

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

    def pending_mask_suggestions(
        self, project_id: str, annotation_type: str, only: Sequence[str] | None = None
    ) -> list[tuple[str, tuple[JsonObject, ...]]]:
        """Read the suggested masks and regions of the images pending review (none kept to measure).

        Args:
            project_id: the project id.
            annotation_type: the annotation type of polygons and masks.
            only: when given, only these image ids (a task or a job); ids the project does not have are
                skipped.

        Returns:
            ``[(image_id, suggestions)]`` in import order, the suggestions of kind ``mask`` and ``region`` in
            review order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
        """
        return self._pending_suggestions(project_id, annotation_type, only, MASK_SUGGESTION_KINDS)

    def _pending_suggestions(
        self, project_id: str, annotation_type: str, only: Sequence[str] | None, kinds: frozenset[str]
    ) -> list[tuple[str, tuple[JsonObject, ...]]]:
        """Read the suggestions of some kinds of the images pending review.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            only: when given, only these image ids; ids the project does not have are skipped.
            kinds: the kinds of suggestion to keep.

        Returns:
            ``[(image_id, suggestions)]`` in import order; an image with none of the kinds is left out.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        wanted: Iterable[str] = known if only is None else [item for item in only if item in known]
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            waiting = [image_id for image_id in wanted if is_pending(entries.get(image_id))]
        found: list[tuple[str, tuple[JsonObject, ...]]] = []
        for image_id in waiting:
            record = self.get(project_id, image_id, annotation_type=annotation_type)
            kept = tuple(item for item in record.suggestions if item.get("kind") in kinds)
            if kept:
                found.append((image_id, kept))
        return found

    def review_summary(
        self,
        project_id: str,
        *,
        annotation_type: str = CLASSIFICATION,
        only: Sequence[str] | None = None,
        include_reference: bool = False,
        class_id: str | Collection[str] | None = None,
    ) -> ReviewCounts:
        """Count the images of a scope to label, to review and labelled, and the suggestions per level.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            only: when given, only these image ids (a task or a job); ids the project does not have are
                skipped.
            include_reference: True to count the images held back by the reference rule as to review.
            class_id: a class id, or several (any of them): the scope is then only the images labelled with
                one of them (or with a box of it) or shown with a suggestion of one of them, so every count is
                of the filtered scope and the counts of a segment equal the total of its list.

        Returns:
            The counts, from the index (no label file is read); the three buckets add up to the images of the
            scope.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        wanted: Iterable[str] = known if only is None else [item for item in only if item in known]
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            found: Iterable[LabelEntry | None] = (entries.get(image_id) for image_id in wanted)
            classes = class_filter(class_id)
            if classes:
                found = (entry for entry in found if in_class_scope(entry, classes))
            return review_counts(found, include_reference)

    def status_summary(
        self,
        project_id: str,
        *,
        annotation_type: str,
        only: Sequence[str] | None = None,
        include_reference: bool = False,
        class_id: str | Collection[str] | None = None,
    ) -> StatusCounts:
        """Count the images of a scope in the states of boxes (To label, In progress, Complete, No object).

        Args:
            project_id: the project id.
            annotation_type: the annotation type, of boxes.
            only: when given, only these image ids (a task or a job).
            include_reference: True to count the images held back by the reference rule as to review.
            class_id: a class id or several; the scope is the same as ``review_summary`` has for them.

        Returns:
            The counts, from the index; with ``review_summary(...).to_review`` they add up to the images of
            the scope.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            InvalidRequest: if the label of the annotation type is not a set of objects.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        status_filter(STATUSES, annotation_type)
        known = self.images.load(project_id)
        wanted: Iterable[str] = known if only is None else [item for item in only if item in known]
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            found: Iterable[LabelEntry | None] = (entries.get(image_id) for image_id in wanted)
            classes = class_filter(class_id)
            if classes:
                found = (entry for entry in found if in_class_scope(entry, classes))
            return status_counts(found, include_reference)

    def support(
        self, project_id: str, include_batch_accepted: bool = False, *, annotation_type: str = CLASSIFICATION
    ) -> dict[str, str]:
        """Derive the training support of an annotation type from its labels (see ``derive_support``).

        Args:
            project_id: the project id.
            include_batch_accepted: True when the project accepted bulk-accepted labels as support.
            annotation_type: the annotation type.

        Returns:
            Image id to class id, in import order, only for images the project lists.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            found = [entries[image_id] for image_id in known if image_id in entries]
        return derive_support(found, include_batch_accepted)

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

    def shape_dataset(self, project_id: str, *, annotation_type: str = SEGMENTATION) -> list[JsonObject]:
        """Give the dataset view of an annotation type of polygons and masks: what a family learns from.

        Each line is ``shape_dataset_item`` of one image. As for boxes, only the images marked complete are
        read: Complete (every object is drawn) and No object (complete with no object); an In progress image
        may miss objects, which would be taught as background, so it is left out. Reference labels are never
        read.

        Args:
            project_id: the project id.
            annotation_type: the annotation type; its label must be a set of polygons and masks.

        Returns:
            One line per image, in import order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a set of polygons and masks.
            DamagedFile: if ``images.json`` or a label file cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_shape_type(annotation_type)
        folder = self.projects.path_of(project_id)
        known = self.images.load(project_id)
        lines: list[JsonObject] = []
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            for image_id in known:
                entry = entries.get(image_id)
                if entry is None or not entry.complete:
                    continue
                record = self._read(project_id, image_id).record(annotation_type)
                line = shape_dataset_item(folder, image_id, record.objects, record.complete, record.absent)
                if line is not None:
                    lines.append(line)
        return lines

    def labeled_ids(self, project_id: str, annotation_type: str) -> set[str]:
        """Give the ids of the images with a label in an annotation type (from the index: no file is read).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The ids of the images of the project with a class or at least one object in the annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            return {image_id for image_id, entry in entries.items() if entry.labeled and image_id in known}

    def reviewed_origins(self, project_id: str, annotation_type: str) -> list[tuple[str, JsonObject]]:
        """Give the origin of every label a person made from a suggestion, one by one (the review of a round).

        Only the index is scanned; a label file is read only for the images whose label is ``confirmed`` or
        ``corrected`` (an ``accepted_batch`` label is not a one-by-one answer and is left out).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            ``(source, origin)`` for each such image, ``origin`` being ``{model, run, level, class}`` of the
            suggestion that was answered; a label file that cannot be read is left out.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_image_class_type(annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            ids = [
                image_id
                for image_id, entry in entries.items()
                if entry.source in (CONFIRMED, CORRECTED) and image_id in known
            ]
            found: list[tuple[str, JsonObject]] = []
            for image_id in ids:
                try:
                    item = self._read(project_id, image_id).record(annotation_type).class_label
                except AppError:
                    continue
                if item is not None and item.origin is not None:
                    found.append((item.source, item.origin))
            return found

    def evaluation_stamps(self, project_id: str, annotation_type: str) -> dict[str, tuple[int, int]]:
        """Give the stamp of the label file of every image in the evaluation (a cheap way to see a change).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            Image id to (modified time, size) for the images that keep a reference no person has labelled.
        """
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            return {
                image_id: index.stamps[image_id]
                for image_id, entry in index.entries.items()
                if entry.in_evaluation and image_id in index.stamps
            }

    def reference_ids(self, project_id: str, annotation_type: str) -> set[str]:
        """Give the ids of the images that keep a reference label no person has labelled (the evaluation set).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The ids of the images of the project whose role is ``reference`` in the annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            return {
                image_id
                for image_id, entry in entries.items()
                if role_of(entry) == ROLE_REFERENCE and image_id in known
            }

    def count_class(self, project_id: str, class_id: str, annotation_type: str = CLASSIFICATION) -> int:
        """Count the images labelled with a class or with a box of it (to refuse deleting a used class).

        Args:
            project_id: the project id.
            class_id: the class id.
            annotation_type: the annotation type of the class.

        Returns:
            The number of images of the project whose label in the annotation type has that class (as the
            class of the image or on a box).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            return sum(
                1 for image_id, entry in entries.items() if has_class(entry, class_id) and image_id in known
            )

    def count_labeled(self, project_id: str, annotation_type: str) -> int:
        """Count the images that have a label in an annotation type (what removing the type would delete).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The number of images of the project with a class or objects in the annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            return sum(1 for image_id, entry in entries.items() if entry.labeled and image_id in known)

    def count_for(self, project_id: str, image_ids: Collection[str]) -> LabelCounts:
        """Count the labels, references and suggestions of some images (what deleting them would delete).

        Args:
            project_id: the project id.
            image_ids: the images; ids the project does not have are ignored.

        Returns:
            The counts over every annotation type of the project, from the index (no label file is read).

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``images.json`` cannot be read.
        """
        project = self.projects.get(project_id)
        known = self.images.load(project_id)
        wanted = {image_id for image_id in image_ids if image_id in known}
        labels = references = suggestions = 0
        with self.projects.lock(project_id):
            for annotation_type in project.types:
                entries = self._index(project_id, annotation_type).entries
                found = [entries[image_id] for image_id in wanted if image_id in entries]
                labels += sum(1 for entry in found if entry.labeled)
                references += sum(1 for entry in found if entry.reference is not None)
                suggestions += sum(1 for entry in found if entry.suggested is not None)
        return LabelCounts(labels, references, suggestions)

    def clear_type(self, project_id: str, annotation_type: str) -> int:
        """Empty the label of an annotation type in every label file of a project (the type is being removed).

        The emptied blocks stay in the files (so a file with another type stays format 2, which older
        versions refuse even after the type is gone). Each block that holds anything is emptied (classes,
        objects and suggestions) with the next revision,
        so a revision is never reused if the annotation type is added again; damaged files are left as they
        are. The index of the annotation type and its saved cache are dropped.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The number of label files changed.

        Raises:
            WriteFailed: if a label file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        changed = 0
        folder = self.projects.path_of(project_id) / LABELS_FOLDER
        with self.projects.lock(project_id):
            for path in sorted(folder.glob(f"*{LABEL_SUFFIX}")) if folder.is_dir() else ():
                image_id = path.name.removesuffix(LABEL_SUFFIX)
                if not is_image_id(image_id):
                    continue
                try:
                    stored = self._read_path(path, image_id)
                except AppError:
                    continue
                current = stored.record(annotation_type)
                if not current.has_content:
                    continue
                emptied = LabelRecord(
                    image_id,
                    current.rev + 1,
                    updated={"by": HUMAN, "at": now_iso()},
                    annotation_type=annotation_type,
                )
                self._store(project_id, stored.with_record(emptied), annotation_type)
                changed += 1
            self._indexes.pop((project_id, annotation_type), None)
            self._cache_path(project_id, annotation_type).unlink(missing_ok=True)
        return changed

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Delete the labels of images that left the project (the whole file, every type, and its masks).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without a label are ignored.

        Raises:
            WriteFailed: if another program keeps a label file open.
        """
        with self.projects.lock(project_id):
            indexes = self._loaded(project_id)
            for image_id in image_ids:
                if not is_image_id(image_id):
                    continue
                path = self.path_of(project_id, image_id)
                try:
                    path.unlink(missing_ok=True)
                except PermissionError as error:
                    raise WriteFailed(path) from error
                remove_image(self.projects.path_of(project_id), image_id)
                for index in indexes:
                    if image_id in index.stamps:
                        index.drop(image_id)

    def flush(self) -> None:
        """Save the index files that have changes not yet saved (the server calls it when it stops)."""
        for (project_id, annotation_type), index in list(self._indexes.items()):
            if index.unsaved and self.projects.path_of(project_id).is_dir():
                with self.projects.lock(project_id):
                    save_cache(index, self._cache_path(project_id, annotation_type))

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
            rev: the revision to expect, or None to not check it (bulk).
            source: a valid provenance of a label.
            via: ``batch`` for a selection, ``import`` for an imported dataset, else None.
            how: how a person picked the class (``click`` or ``key``), or None; ``updated.via`` is ``how`` or
                ``via``.

        Returns:
            The label as written.

        Raises:
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the label of the annotation type is not a class of the whole image.
            ClassNotFound: if the annotation type has no such class.
            LabelConflict: if ``rev`` is not the current revision.
            LabelProtected: if ``accepted_batch`` would replace a reviewed label.
        """
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id, annotation_type)
            ensure_image_class_type(annotation_type)
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, rev)
            before = current.class_label
            if source == ACCEPTED_BATCH and before is not None and before.source in REVIEWED_SOURCES:
                raise LabelProtected(image_id, before.source)
            if before is not None and before.class_id == class_id and before.source == source:
                return current  # same class and source: no change, no write
            stamp = now_iso()
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=(ClassLabel(class_id, source, stamp, via),),
                updated=stamp_of(source, stamp, how or via),
                reference=self._after_label(current.reference, via, stamp),
                history=with_history(current, source, how or via, stamp),
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

    def _reserve(self, project_id: str, annotation_type: str, image_id: str) -> int:
        """Move the label of an image into its reference under the lock of the project.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_id: the image id.

        Returns:
            The number of boxes that moved into the reference (0 for a class).

        Raises:
            ImageNotFound: if the project does not list the image.
            NotReservable: if the image has no label of a person, or already has a reference.
        """
        with self.projects.lock(project_id):
            self._ensure_image(project_id, image_id)
            stored, current = self._checked(project_id, image_id, annotation_type, None)
            if current.reference is not None or current.state != LABELED:
                raise NotReservable(image_id)
            stamp = now_iso()
            if annotation_type in BOX_TYPES:
                record = self.images.load(project_id)[image_id]
                mine = [item for item in current.objects if item.get("kind") == BOX]
                if not mine and not current.complete:
                    raise NotReservable(image_id)
                held = reference_objects(
                    [BoxInput(None, str(item["class"]), item["bbox"]) for item in mine],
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
                        "", stamp, MEASURE_HAND, objects=held, complete=current.complete
                    ),
                )
                boxes = len(held)
            elif annotation_type in SHAPE_TYPES:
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
                        "", stamp, MEASURE_HAND, objects=kept, complete=current.complete
                    ),
                )
                boxes = len(kept)
            else:
                label = current.class_label
                if label is None:
                    raise NotReservable(image_id)
                changed = replace(
                    current,
                    rev=current.rev + 1,
                    image_classes=(),
                    updated=stamp_of(HUMAN, stamp, MEASURE_HAND),
                    reference=ReferenceLabel(label.class_id, stamp, MEASURE_HAND),
                )
                boxes = 0
            self._store(project_id, stored.with_record(changed), annotation_type)
            return boxes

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
            if reference is None or current.class_label is not None:
                raise NoReference(image_id)
            stamp = now_iso()
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=(ClassLabel(reference.class_id, HUMAN, stamp, IMPORT),),
                updated=stamp_of(HUMAN, stamp, IMPORT),
                reference=None,
            )
            self._store(project_id, stored.with_record(changed), annotation_type)
            return changed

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

    def _promote_shapes(
        self, project_id: str, stored: LabelFile, current: LabelRecord, annotation_type: str
    ) -> LabelRecord:
        """Move the reference polygons and masks of an image into its label (the caller holds the lock).

        Args:
            project_id: the project id.
            stored: the label file of the image.
            current: the label of the annotation type.
            annotation_type: the annotation type (polygons and masks).

        Returns:
            The label as written.

        Raises:
            NoReference: if the image has no reference, or a person already labelled it.
        """
        reference = current.reference
        if reference is None or current.state == LABELED:
            raise NoReference(stored.image_id)
        stamp = now_iso()
        others = tuple(item for item in current.objects if item.get("kind") not in SHAPE_KINDS)
        changed = replace(
            current,
            rev=current.rev + 1,
            objects=(*others, *as_imported(reference.objects, stamp)),
            complete=reference.complete,
            updated=stamp_of(HUMAN, stamp, IMPORT),
            reference=None,
        )
        self._store(project_id, stored.with_record(changed), annotation_type)
        return changed

    @staticmethod
    def _after_label(reference: ReferenceLabel | None, via: str | None, stamp: str) -> ReferenceLabel | None:
        """Decide what happens to the reference of an image when its class is set.

        A class that came with the same import moves the reference into the label (it is dropped); a class a
        person gave marks the image as seen, so it leaves the evaluation.

        Args:
            reference: the reference before the write, or None.
            via: how the class was set (``import``, ``batch`` or None).
            stamp: the time of the write.

        Returns:
            The reference to keep: None, the same one, or the same one with ``seen_at``.
        """
        if reference is None or via == IMPORT:
            return None
        return reference if reference.seen_at is not None else replace(reference, seen_at=stamp)

    def _checked(
        self, project_id: str, image_id: str, annotation_type: str, rev: int | None
    ) -> tuple[LabelFile, LabelRecord]:
        """Read the current label and compare the revision of the annotation type with the one the client saw.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type.
            rev: the revision to expect, or None to not check.

        Returns:
            The label file and the current label of the annotation type.

        Raises:
            LabelConflict: if ``rev`` is given and is not the current revision of the annotation type.
        """
        stored = self._read(project_id, image_id)
        current = stored.record(annotation_type)
        if rev is not None and rev != current.rev:
            raise LabelConflict(image_id, rev, current.to_json())
        return stored, current

    def _ensure_image(self, project_id: str, image_id: str) -> None:
        """Check that the project lists the image (so a label file is only opened for a real id).

        Args:
            project_id: the project id.
            image_id: the image id.

        Raises:
            ImageNotFound: if the project does not list it.
        """
        if image_id not in self.images.load(project_id):
            raise ImageNotFound(image_id)

    def _read(self, project_id: str, image_id: str) -> LabelFile:
        """Read a label file; no file is a file without any block (every annotation type at revision 0).

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            The label file.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        path = self.path_of(project_id, image_id)
        if not path.is_file():
            return LabelFile(image_id)
        return self._read_path(path, image_id)

    @staticmethod
    def _read_path(path: Path, image_id: str) -> LabelFile:
        """Read one label file.

        Args:
            path: the file.
            image_id: the image id.

        Returns:
            The label file.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        try:
            return LabelFile.from_json(image_id, read_json(path, FORMAT_VERSION, MIGRATIONS))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error

    @staticmethod
    def _entry_of(annotation_type: str, path: Path) -> LabelEntry:
        """Read the index entry of a label file in an annotation type (the id is the file name).

        Args:
            annotation_type: the annotation type.
            path: the file.

        Returns:
            The entry.

        Raises:
            AppError: if the file is damaged or newer than this version understands.
        """
        return Labels._read_path(path, path.name.removesuffix(LABEL_SUFFIX)).record(annotation_type).entry()

    def _store(self, project_id: str, stored: LabelFile, annotation_type: str) -> None:
        """Write a label file, remove the mask files it no longer points at and update the loaded indexes.

        The index of the annotation type that changed is built first when it is not loaded yet, so it is saved
        on ``flush`` and a restart does not read the files again.

        Args:
            project_id: the project id.
            stored: the label file.
            annotation_type: the annotation type whose label changed.

        Raises:
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        self._index(project_id, annotation_type)
        path = self.path_of(project_id, stored.image_id)
        write_json(path, stored.to_json())
        info = path.stat()
        prune(self.projects.path_of(project_id), stored.image_id, file_masks(stored))
        for (owner, other_type), index in list(self._indexes.items()):
            if owner != project_id:
                continue
            index.put(stored.record(other_type).entry(), (info.st_mtime_ns, info.st_size))
            if index.unsaved >= SAVE_EVERY:
                save_cache(index, self._cache_path(project_id, other_type))

    def _cache_path(self, project_id: str, annotation_type: str) -> Path:
        """Give the file where the index of an annotation type is saved.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            ``<project>/labels.index.json`` for classification, ``<project>/labels.<type>.index.json`` else.
        """
        return self.projects.path_of(project_id) / cache_name(annotation_type)

    def _loaded(self, project_id: str) -> list[LabelIndex]:
        """Give the indexes of a project that are in memory.

        Args:
            project_id: the project id.

        Returns:
            The indexes, one per annotation type already used.
        """
        return [index for (owner, _), index in self._indexes.items() if owner == project_id]

    def _index(self, project_id: str, annotation_type: str = CLASSIFICATION) -> LabelIndex:
        """Give the index of an annotation type of a project, building it on first use.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The index (callers that read all of it hold the lock of the project).
        """
        with self.projects.lock(project_id):
            index = self._indexes.get((project_id, annotation_type))
            if index is None:
                folder = self.projects.path_of(project_id) / LABELS_FOLDER
                cache = self._cache_path(project_id, annotation_type)
                index, read = scan(folder, cache, partial(self._entry_of, annotation_type), is_image_id)
                if read:
                    save_cache(index, cache)
                self._indexes[(project_id, annotation_type)] = index
            return index
