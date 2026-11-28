"""Labels with provenance and revision: one JSON file per image, never overwritten by a model.

``projects/<id>/labels/<image_id>.json`` holds everything known about one image. An image with nothing yet has
no file (it reads as revision 0). The file is shaped for the tasks that come later, so adding boxes, polygons
or masks needs no migration::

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
  untouched by every operation here until the annotation tasks arrive.
- ``source`` is the provenance of D5: ``human``, ``corrected``, ``confirmed`` and ``accepted_batch`` can be
  stored as a label; ``model`` and ``rejected`` only live in ``suggestions`` and ``rejected_suggestions``,
  apart from the labels, so a guess can never replace what a person decided.
- ``rev`` counts the changes to the labels (class or objects). Every write says which ``rev`` it saw; another
  value is a ``label_conflict`` that carries the current label. Writing a suggestion does not change ``rev``,
  so a model job never makes a person's edit fail. ``updated`` is the light history: who (the provenance) and
  when of the last change.
- ``state``: ``labeled`` when there is a class or an object, else ``unlabeled`` (``reviewed`` and ``skipped``
  arrive with the review). A cleared label keeps its file (and its ``rev``), so a ``rev`` is never reused.

The support of a training (``derive_support``) is derived from the labels and never stored. The index that
makes counts and filters fast is in ``label_index.py``. Removing an image from a project removes its label;
a label of an image that the project no longer lists (a crash between the two steps) is ignored everywhere.
"""

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from itertools import islice
from pathlib import Path
from typing import Literal

from continuous_learning.classes import find
from continuous_learning.errors import (
    AppError,
    DamagedFile,
    ImageNotFound,
    InvalidProvenance,
    LabelConflict,
    LabelProtected,
    Params,
    WriteFailed,
)
from continuous_learning.images import ID_PATTERN, ImageRecord, Images
from continuous_learning.label_index import (
    LABEL_SUFFIX,
    SAVE_EVERY,
    LabelEntry,
    LabelIndex,
    save_cache,
    scan,
)
from continuous_learning.projects import Projects
from continuous_learning.storage import JsonObject, read_json, write_json
from continuous_learning.workspace import now_iso

LOGGER = logging.getLogger(__name__)

FORMAT_VERSION = 1
LABELS_FOLDER = "labels"
CACHE_FILE = "labels.index.json"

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
# What ``Labels.import_class`` did with one image
SET = "set"  # it had no class
REPLACED = "replaced"  # it had another class and the import replaced it
KEPT = "kept"  # it had another class and the import left it
SAME = "same"  # it already had this class
SUGGESTION_KIND = "class"
SUGGESTION_ID = "s1"

LabelState = Literal["all", "unlabeled", "labeled"]


@dataclass(frozen=True)
class ClassLabel:
    """The class of a whole image.

    Attributes:
        class_id: the stable class id.
        source: the provenance, one of ``LABEL_SOURCES``.
        at: when it was set, ISO 8601 UTC.
        via: ``batch`` when set for a whole selection, ``import`` when it came with an imported dataset, else
            None.
    """

    class_id: str
    source: str
    at: str
    via: str | None = None

    def to_json(self) -> JsonObject:
        """Turn the item into its JSON shape.

        Returns:
            The JSON object (``via`` only when set).
        """
        data: JsonObject = {"class": self.class_id, "source": self.source, "at": self.at}
        if self.via is not None:
            data["via"] = self.via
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
        return cls(
            str(data["class"]), str(data["source"]), str(data["at"]), None if via is None else str(via)
        )


@dataclass(frozen=True)
class LabelRecord:
    """Everything known about the label of one image (the content of its file).

    Attributes:
        image_id: the image id.
        rev: the revision; 0 for an image that never had a change.
        image_classes: the class of the image (at most one for now).
        objects: boxes, polygons and masks (not used yet; kept untouched).
        suggestions: guesses of a model, apart from the labels.
        rejected_suggestions: guesses a person refused.
        updated: ``{"by": provenance, "at": time}`` of the last change, None before the first.
    """

    image_id: str
    rev: int = 0
    image_classes: tuple[ClassLabel, ...] = ()
    objects: tuple[JsonObject, ...] = ()
    suggestions: tuple[JsonObject, ...] = ()
    rejected_suggestions: tuple[JsonObject, ...] = ()
    updated: JsonObject | None = None

    @property
    def state(self) -> str:
        """Tell whether the image is labelled.

        Returns:
            ``labeled`` when it has a class or an object, else ``unlabeled``.
        """
        return LABELED if self.image_classes or self.objects else UNLABELED

    @property
    def class_label(self) -> ClassLabel | None:
        """Give the class of the image for the classification task.

        Returns:
            The first item of ``image_classes``, or None.
        """
        return self.image_classes[0] if self.image_classes else None

    def entry(self) -> LabelEntry:
        """Summarise the record for the index.

        Returns:
            The entry: revision, class id and provenance of the class (None when the image has no class).
        """
        item = self.class_label
        return LabelEntry(
            self.image_id,
            self.rev,
            None if item is None else item.class_id,
            None if item is None else item.source,
        )

    def to_json(self) -> JsonObject:
        """Turn the record into the content of its file.

        Returns:
            The JSON object, with ``format_version``.
        """
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "image_id": self.image_id,
            "rev": self.rev,
            "state": self.state,
            "image_classes": [item.to_json() for item in self.image_classes],
            "objects": list(self.objects),
            "suggestions": list(self.suggestions),
            "rejected_suggestions": list(self.rejected_suggestions),
        }
        if self.updated is not None:
            data["updated"] = dict(self.updated)
        return data

    @classmethod
    def from_json(cls, image_id: str, data: JsonObject) -> "LabelRecord":
        """Build a record from the content of its file.

        Args:
            image_id: the image id (the name of the file).
            data: the JSON object, already at the current format version.

        Returns:
            The record.
        """
        updated = data.get("updated")
        record = cls(
            image_id=image_id,
            rev=int(data["rev"]),
            image_classes=tuple(ClassLabel.from_json(item) for item in data.get("image_classes", [])),
            objects=tuple(dict(item) for item in data.get("objects", [])),
            suggestions=tuple(dict(item) for item in data.get("suggestions", [])),
            rejected_suggestions=tuple(dict(item) for item in data.get("rejected_suggestions", [])),
            updated=None if updated is None else dict(updated),
        )
        if any(item.source not in LABEL_SOURCES for item in record.image_classes):
            raise ValueError("a label has a source that cannot be a label")
        return record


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
    """

    updated: tuple[str, ...]
    failed: tuple[BulkFailure, ...]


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
class LabelSummary:
    """Counts of the labels of a project (what the Label area shows).

    Attributes:
        total_images: images of the project.
        labeled: images with a class.
        unlabeled: ``total_images - labeled`` (an image with a damaged label file counts here).
        per_class: images per class id, every class of the project included (0 when none).
        damaged: ids of images whose label file cannot be read.
    """

    total_images: int
    labeled: int
    unlabeled: int
    per_class: dict[str, int]
    damaged: tuple[str, ...]


def is_image_id(text: str) -> bool:
    """Tell whether a text has the shape of an image id (a label file is never opened for another text).

    Args:
        text: the text.

    Returns:
        True for 16 lower-case hex digits.
    """
    return ID_PATTERN.fullmatch(text) is not None


def is_labeled(entry: LabelEntry | None) -> bool:
    """Tell whether an entry has a class.

    Args:
        entry: the entry of the index, or None for an image without a label file.

    Returns:
        True when there is a class.
    """
    return entry is not None and entry.class_id is not None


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


class Labels:
    """The labels of the projects of a workspace.

    Writes run under the lock of the project (the one that class changes and deletes also use), so a class
    cannot be deleted while a label is being set to it. Labels stay editable while a job runs: only a project
    that is being deleted refuses them (it is gone by the time the lock is free).

    Attributes:
        projects: the project store.
        images: the image store (a label needs an image the project lists).
    """

    def __init__(self, projects: Projects, images: Images) -> None:
        self.projects = projects
        self.images = images
        self._indexes: dict[str, LabelIndex] = {}

    def path_of(self, project_id: str, image_id: str) -> Path:
        """Give where the label file of an image is (or would be).

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            ``<project>/labels/<image_id>.json``.
        """
        return self.projects.path_of(project_id) / LABELS_FOLDER / f"{image_id}{LABEL_SUFFIX}"

    def get(self, project_id: str, image_id: str) -> LabelRecord:
        """Read the label of an image.

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            The label; an image that was never labelled gives revision 0 and no class.

        Raises:
            ProjectNotFound: if there is no such project.
            ImageNotFound: if the project does not list the image.
            DamagedFile: if its label file cannot be read.
            UnsupportedFormatVersion: if the file is newer than this version understands.
        """
        self.projects.get(project_id)
        self._ensure_image(project_id, image_id)
        return self._read(project_id, image_id)

    def set_class(
        self, project_id: str, image_id: str, class_id: str, rev: int, source: str = HUMAN
    ) -> LabelRecord:
        """Set the class of an image.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must exist in the project.
            rev: the revision the client saw (0 for an image it saw without label).
            source: the provenance; one of ``LABEL_SOURCES``. ``accepted_batch`` never replaces a label a
                person made or reviewed.

        Returns:
            The label as written, with the next revision; when the image already has this class from the same
            source it is returned as it is (no write, same revision).

        Raises:
            ProjectNotFound: if there is no such project.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the project has no such class.
            InvalidProvenance: if ``source`` cannot be stored as a label.
            LabelConflict: if ``rev`` is not the current revision; the error carries the current label.
            LabelProtected: if ``accepted_batch`` would replace a reviewed label.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        return self._set_class(project_id, image_id, class_id, rev, clean_source(source), None)

    def clear(self, project_id: str, image_id: str, rev: int) -> LabelRecord:
        """Remove the class of an image (the file and its revision stay, the suggestions too).

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision the client saw.

        Returns:
            The label as written (``unlabeled``, next revision); an image without a file is returned as it is.

        Raises:
            ProjectNotFound: if there is no such project.
            ImageNotFound: if the project does not list the image.
            LabelConflict: if ``rev`` is not the current revision.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            self.projects.get(project_id)
            self._ensure_image(project_id, image_id)
            current = self._checked(project_id, image_id, rev)
            if not self._exists(project_id, image_id):
                return current
            changed = replace(
                current,
                rev=current.rev + 1,
                image_classes=(),
                updated={"by": HUMAN, "at": now_iso()},
            )
            self._store(project_id, changed)
            return changed

    def bulk_set(self, project_id: str, image_ids: Sequence[str], class_id: str) -> BulkReport:
        """Label a selection as a person (``human``, ``via: batch``); each image is one write.

        A bulk write does not check revisions (the person chose the class for the whole selection and
        replaces whatever each image had). An image that cannot be written does not stop the others.

        Args:
            project_id: the project id.
            image_ids: the images; repeated ids count once.
            class_id: the class; it must exist in the project.

        Returns:
            The ids that were labelled and the ones that failed with the reason.

        Raises:
            ProjectNotFound: if there is no such project.
            ClassNotFound: if the project has no such class.
        """
        find(self.projects.get(project_id), class_id)
        updated: list[str] = []
        failed: list[BulkFailure] = []
        for image_id in dict.fromkeys(image_ids):
            try:
                self._set_class(project_id, image_id, class_id, None, HUMAN, BATCH)
            except AppError as error:
                failed.append(BulkFailure(image_id, error.code, dict(error.params)))
            else:
                updated.append(image_id)
        return BulkReport(tuple(updated), tuple(failed))

    def suggest(
        self, project_id: str, image_id: str, class_id: str, score: float, model: int, run: str
    ) -> LabelRecord:
        """Store the guess of a model for an image, apart from the labels.

        A guess never changes ``image_classes`` or ``rev``: what a person decided stays as it is and a person
        who is editing does not get a conflict because a job wrote a guess. It replaces the previous guess.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the guessed class; it must exist in the project.
            score: the score of the guess, 0 to 1.
            model: the number of the model version that guessed.
            run: the id of the run (round) that produced it.

        Returns:
            The label with the guess in ``suggestions``.

        Raises:
            ProjectNotFound: if there is no such project.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the project has no such class.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
        """
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id)
            self._ensure_image(project_id, image_id)
            current = self._read(project_id, image_id)
            guess: JsonObject = {
                "id": SUGGESTION_ID,
                "kind": SUGGESTION_KIND,
                "class": class_id,
                "score": float(score),
                "model": model,
                "run": run,
            }
            changed = replace(current, suggestions=(guess,))
            self._store(project_id, changed)
            return changed

    def import_class(
        self, project_id: str, image_id: str, class_id: str, replace_existing: bool
    ) -> ImportedLabel:
        """Set the class that came with an imported dataset: ``human``, ``via: import``.

        An image that already has a different class keeps it unless ``replace_existing`` is True; the answer
        says which of the two happened so the import report can list the conflicts. Nothing is written when
        the image already has the class.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class; it must exist in the project.
            replace_existing: True to replace a different class, False to keep it.

        Returns:
            What was done and the class the image had before.

        Raises:
            ProjectNotFound: if there is no such project.
            ImageNotFound: if the project does not list the image.
            ClassNotFound: if the project has no such class.
            DamagedFile: if the label file cannot be read.
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id)
            self._ensure_image(project_id, image_id)
            before = self._read(project_id, image_id).class_label
            if before is not None and before.class_id == class_id:
                return ImportedLabel(SAME, class_id)
            if before is not None and not replace_existing:
                return ImportedLabel(KEPT, before.class_id)
            self._set_class(project_id, image_id, class_id, None, HUMAN, IMPORT)
            return ImportedLabel(
                SET if before is None else REPLACED, None if before is None else before.class_id
            )

    def summary(self, project_id: str) -> LabelSummary:
        """Count the labels of a project from the index (no label file is read).

        Args:
            project_id: the project id.

        Returns:
            The totals, the count per class and the damaged label files.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``images.json`` cannot be read.
        """
        project = self.projects.get(project_id)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            index = self._index(project_id)
            counts = Counter(
                entry.class_id
                for image_id, entry in index.entries.items()
                if image_id in known and entry.class_id is not None
            )
            damaged = tuple(sorted(image_id for image_id in index.damaged if image_id in known))
        labeled = sum(counts.values())
        per_class = {item.id: counts.get(item.id, 0) for item in project.classes}
        return LabelSummary(len(known), labeled, len(known) - labeled, per_class, damaged)

    def list_images(
        self, project_id: str, state: LabelState, offset: int, limit: int, class_id: str | None = None
    ) -> tuple[int, list[tuple[ImageRecord, LabelEntry | None]]]:
        """Give one page of the images of a project, filtered by label state or class, with their label entry.

        Args:
            project_id: the project id.
            state: ``all``, ``labeled`` or ``unlabeled``.
            offset: how many matching images to skip.
            limit: the most images to return.
            class_id: when given, only the images labelled with this class (``state`` is then ignored).

        Returns:
            The number of matching images and the page, in import order.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``images.json`` cannot be read.
        """
        self.projects.get(project_id)
        records = self.images.load(project_id).values()
        entries = self._index(project_id).entries
        chosen: Sequence[ImageRecord] | Iterable[ImageRecord]
        if class_id is not None:
            chosen = [item for item in records if getattr(entries.get(item.id), "class_id", None) == class_id]
            total = len(chosen)
        elif state == "all":
            chosen = records
            total = len(records)
        else:
            wanted = state == LABELED
            chosen = [item for item in records if is_labeled(entries.get(item.id)) == wanted]
            total = len(chosen)
        page = islice(chosen, offset, offset + limit)
        return total, [(item, entries.get(item.id)) for item in page]

    def support(self, project_id: str, include_batch_accepted: bool = False) -> dict[str, str]:
        """Derive the training support of a project from its labels (see ``derive_support``).

        Args:
            project_id: the project id.
            include_batch_accepted: True when the project accepted bulk-accepted labels as support.

        Returns:
            Image id to class id, in import order, only for images the project lists.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``images.json`` cannot be read.
        """
        self.projects.get(project_id)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id).entries
            found = [entries[image_id] for image_id in known if image_id in entries]
        return derive_support(found, include_batch_accepted)

    def count_class(self, project_id: str, class_id: str) -> int:
        """Count the images labelled with a class (the counter of ``Classes``, to refuse deleting a used one).

        Args:
            project_id: the project id.
            class_id: the class id.

        Returns:
            The number of images of the project whose label has that class.

        Raises:
            DamagedFile: if ``images.json`` cannot be read.
        """
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id).entries
            return sum(
                1 for image_id, entry in entries.items() if entry.class_id == class_id and image_id in known
            )

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Delete the labels of images that left the project.

        Args:
            project_id: the project id.
            image_ids: the ids; ids without a label are ignored.

        Raises:
            WriteFailed: if another program keeps a label file open.
        """
        with self.projects.lock(project_id):
            index = self._index(project_id)
            for image_id in image_ids:
                if not is_image_id(image_id):
                    continue
                path = self.path_of(project_id, image_id)
                try:
                    path.unlink(missing_ok=True)
                except PermissionError as error:
                    raise WriteFailed(path) from error
                if image_id in index.stamps:
                    index.drop(image_id)

    def flush(self) -> None:
        """Save the index files that have changes not yet saved (the server calls it when it stops)."""
        for project_id, index in list(self._indexes.items()):
            if index.unsaved and self.projects.path_of(project_id).is_dir():
                with self.projects.lock(project_id):
                    save_cache(index, self._cache_path(project_id))

    def _set_class(
        self, project_id: str, image_id: str, class_id: str, rev: int | None, source: str, via: str | None
    ) -> LabelRecord:
        """Write the class of an image under the lock of the project.

        Args:
            project_id: the project id.
            image_id: the image id.
            class_id: the class.
            rev: the revision to expect, or None to not check it (bulk).
            source: a valid provenance of a label.
            via: ``batch`` for a selection, else None.

        Returns:
            The label as written.

        Raises:
            ClassNotFound: if the project has no such class.
            LabelConflict: if ``rev`` is not the current revision.
            LabelProtected: if ``accepted_batch`` would replace a reviewed label.
        """
        with self.projects.lock(project_id):
            find(self.projects.get(project_id), class_id)
            self._ensure_image(project_id, image_id)
            current = self._checked(project_id, image_id, rev)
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
                updated={"by": source, "at": stamp},
            )
            self._store(project_id, changed)
            return changed

    def _checked(self, project_id: str, image_id: str, rev: int | None) -> LabelRecord:
        """Read the current label and compare its revision with the one the client saw.

        Args:
            project_id: the project id.
            image_id: the image id.
            rev: the revision to expect, or None to not check.

        Returns:
            The current label.

        Raises:
            LabelConflict: if ``rev`` is given and is not the current revision.
        """
        current = self._read(project_id, image_id)
        if rev is not None and rev != current.rev:
            raise LabelConflict(image_id, rev, current.to_json())
        return current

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

    def _exists(self, project_id: str, image_id: str) -> bool:
        """Tell whether an image has a label file.

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            True when the file exists.
        """
        return self.path_of(project_id, image_id).is_file()

    def _read(self, project_id: str, image_id: str) -> LabelRecord:
        """Read a label file; no file is the empty label of revision 0.

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            The label.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        path = self.path_of(project_id, image_id)
        if not path.is_file():
            return LabelRecord(image_id)
        return self._read_path(path, image_id)

    @staticmethod
    def _read_path(path: Path, image_id: str) -> LabelRecord:
        """Read one label file.

        Args:
            path: the file.
            image_id: the image id.

        Returns:
            The label.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        try:
            return LabelRecord.from_json(image_id, read_json(path, FORMAT_VERSION))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error

    @staticmethod
    def _entry_of(path: Path) -> LabelEntry:
        """Read the index entry of a label file (the id is the file name).

        Args:
            path: the file.

        Returns:
            The entry.

        Raises:
            AppError: if the file is damaged or newer than this version understands.
        """
        return Labels._read_path(path, path.name.removesuffix(LABEL_SUFFIX)).entry()

    def _store(self, project_id: str, record: LabelRecord) -> None:
        """Write a label file and update the index.

        Args:
            project_id: the project id.
            record: the label.

        Raises:
            WriteFailed: if the file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        index = self._index(project_id)
        path = self.path_of(project_id, record.image_id)
        write_json(path, record.to_json())
        info = path.stat()
        index.put(record.entry(), (info.st_mtime_ns, info.st_size))
        if index.unsaved >= SAVE_EVERY:
            save_cache(index, self._cache_path(project_id))

    def _cache_path(self, project_id: str) -> Path:
        """Give the file where the index is saved.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/labels.index.json``.
        """
        return self.projects.path_of(project_id) / CACHE_FILE

    def _index(self, project_id: str) -> LabelIndex:
        """Give the index of a project, building it on first use.

        Args:
            project_id: the project id.

        Returns:
            The index (callers that read all of it hold the lock of the project).
        """
        with self.projects.lock(project_id):
            index = self._indexes.get(project_id)
            if index is None:
                folder = self.projects.path_of(project_id) / LABELS_FOLDER
                index, read = scan(folder, self._cache_path(project_id), self._entry_of, is_image_id)
                if read:
                    save_cache(index, self._cache_path(project_id))
                self._indexes[project_id] = index
            return index
