"""Listing, counting and summarising the labels of a project."""

from collections import Counter
from collections.abc import Callable, Collection, Mapping, Sequence
from itertools import islice
from typing import NamedTuple, cast

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.labels import BoxLabels
from continuous_learning.labeling.boxes.status import has_status
from continuous_learning.labeling.classes.constants import (
    CONFIRMED,
    CORRECTED,
    IMPORT,
    LABEL_SOURCES,
    LABELED,
    ROLE_MEASURE,
    ROLE_UNLABELED,
    BoxMarks,
    LabelState,
    Role,
)
from continuous_learning.labeling.classes.filters import (
    class_filter,
    derive_set_support,
    derive_support,
    ensure_image_class_type,
    has_any_class,
    has_class,
    has_marks,
    object_support,
    sort_useful,
    status_filter,
    suggests_any_class,
    teaching_per_class,
)
from continuous_learning.labeling.classes.label_index import (
    LabelEntry,
)
from continuous_learning.labeling.classes.review import (
    is_check,
    is_kept,
    is_pending,
    review_rank,
    shows_suggestion,
)
from continuous_learning.labeling.classes.summaries import (
    LabelCounts,
    LabelSummary,
    is_labeled,
    is_settled,
    reference_summary,
    role_of,
)
from continuous_learning.projects.annotation_types import TypeFacts
from continuous_learning.projects.image_order import ImageOrder, order_images
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import CLASSIFICATION, require_type


class Listed(NamedTuple):
    """What a list reads of the index, kept until a label is written (see ``LabelQueries._listed``).

    Attributes:
        entries: image id to its entry.
        settled: the ids with a label and no suggestion left to answer (``is_settled``).
        classed: class id to the ids of the images labelled with it (``has_class``).
    """

    entries: dict[str, LabelEntry]
    settled: frozenset[str]
    classed: dict[str, frozenset[str]]


def _choose(
    records: Collection[ImageRecord],
    listed: Listed,
    state: LabelState,
    wanted_classes: tuple[str, ...],
    role: Role | None,
    levels: tuple[str, ...],
    marks: BoxMarks | None,
    suggested: bool | None,
    include_reference: bool,
    review_order: bool,
    check: bool,
) -> list[ImageRecord]:
    """Pick the images a list shows, by the filter that applies (see ``LabelQueries.list_images``).

    Args:
        records: the images that pass the ``only`` and name filters, in order.
        listed: what the index holds for the annotation type.
        state: ``all``, ``labeled`` or ``unlabeled``.
        wanted_classes: the class ids of the filter (empty for none).
        role: the role filter, or None.
        levels: the suggestion levels of the filter (empty for none).
        marks: the marks filter of an annotation type of boxes, or None.
        suggested: True for the images pending review, False for the ones to label, None for neither.
        include_reference: whether the images whose reference nobody has seen stay in a ``suggested`` filter.
        review_order: with ``suggested``, whether to sort by review rank.
        check: with ``suggested``, whether to keep only the images to check.

    Returns:
        The chosen images, before the status filter, the useful order and the page.
    """
    entries = listed.entries
    holders = frozenset().union(*(listed.classed.get(class_id, ()) for class_id in wanted_classes))
    chosen: list[ImageRecord]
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
            chosen = [item for item in chosen if item.id in holders]
    elif suggested or levels:
        pending = [item for item in records if is_pending(entries.get(item.id), levels, include_reference)]
        if wanted_classes:
            pending = [item for item in pending if suggests_any_class(entries.get(item.id), wanted_classes)]
        if check:
            pending = [item for item in pending if is_check(entries.get(item.id))]
        if suggested and review_order:
            pending.sort(key=lambda item: review_rank(entries.get(item.id)))
        chosen = pending
    else:
        chosen = [
            item for item in records if state == "all" or (item.id in listed.settled) == (state == LABELED)
        ]
        if wanted_classes:
            chosen = [item for item in chosen if item.id in holders]
    return chosen


def _records_of(
    known: Mapping[str, ImageRecord], only: Sequence[str] | None, name: str | None
) -> Collection[ImageRecord]:
    """The records a list starts from: every known image, or the ones of ``only``, by file name.

    Args:
        known: image id to record, in import order.
        only: when given, only these image ids, in this order; unknown ids are skipped.
        name: when given (and not blank), only the images whose file name contains this text, ignoring case.

    Returns:
        The records, in import order (the order of ``only`` when given).
    """
    records: Collection[ImageRecord] = (
        known.values() if only is None else [known[item] for item in only if item in known]
    )
    part = (name or "").strip().casefold()
    if part:
        records = [item for item in records if part in item.name.casefold()]
    return records


def _with_status(
    chosen: list[ImageRecord],
    entries: dict[str, LabelEntry],
    statuses: Collection[str],
    include_reference: bool,
) -> list[ImageRecord]:
    """Keep the images in one of some box states (``box_status``).

    Args:
        chosen: the matching images, in their order.
        entries: image id to its entry in the annotation type.
        statuses: the states wanted.
        include_reference: whether the images kept to measure are listed.

    Returns:
        The images in one of the states, in their order.
    """
    return [item for item in chosen if has_status(entries.get(item.id), statuses, include_reference)]


def _page(
    chosen: list[ImageRecord],
    entries: dict[str, LabelEntry],
    offset: int,
    limit: int,
    useful_order: Sequence[str] | None,
) -> tuple[int, list[tuple[ImageRecord, LabelEntry | None]]]:
    """Order the matching images by usefulness when asked and cut one page of them.

    Args:
        chosen: the matching images, in their order.
        entries: image id to its entry in the annotation type.
        offset: how many matching images to skip.
        limit: the most images to return.
        useful_order: when given, the most useful order of a version (``sort_useful``).

    Returns:
        The number of matching images and the page, each image with its entry.
    """
    if useful_order is not None:
        chosen = sort_useful(list(chosen), entries, useful_order)
    page = islice(chosen, offset, offset + limit)
    return len(chosen), [(item, entries.get(item.id)) for item in page]


def summarize(
    annotation_type: str,
    known: Mapping[str, ImageRecord],
    found: Sequence[LabelEntry],
    damaged: tuple[str, ...],
    class_ids: Sequence[str],
) -> LabelSummary:
    """Count the entries of the images a summary covers.

    Args:
        annotation_type: the annotation type.
        known: the images the summary covers.
        found: the entries of those images.
        damaged: the ids of the covered images whose label file is damaged.
        class_ids: the classes of the annotation type.

    Returns:
        The totals, the count per class, the reference labels and the damaged label files.
    """
    counts = Counter(class_id for entry in found for class_id in entry.class_ids)
    boxes: Counter[str] = Counter()
    for entry in found:
        counts.update(class_id for class_id, _ in entry.boxes)
        boxes.update(dict(entry.boxes))
    # an image whose suggestions wait for an answer is in review, not labeled (as in ``review_counts``)
    labeled = sum(1 for entry in found if entry.labeled and not is_pending(entry))
    teaching = teaching_per_class(found)
    return LabelSummary(
        annotation_type=annotation_type,
        total_images=len(known),
        labeled=labeled,
        unlabeled=len(known) - labeled,
        per_class={class_id: counts.get(class_id, 0) for class_id in class_ids},
        damaged=damaged,
        reference=reference_summary(found, class_ids),
        boxes_per_class={class_id: boxes.get(class_id, 0) for class_id in class_ids},
        complete=sum(1 for entry in found if entry.complete),
        teaching_per_class={class_id: teaching.get(class_id, 0) for class_id in class_ids},
    )


class LabelQueries(BoxLabels):
    """Listing, counting and summarising the labels of a project."""

    def summary(
        self, project_id: str, *, annotation_type: str = CLASSIFICATION, only: Collection[str] | None = None
    ) -> LabelSummary:
        """Count the labels of an annotation type from the index (no label file is read).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            only: count only these images (a task or a job), or None for the whole project.

        Returns:
            The totals, the count per class, the reference labels and the damaged label files.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        known = self.images.active(project_id)
        if only is not None:
            known = {image_id: known[image_id] for image_id in only if image_id in known}
        class_ids = [item.id for item in project.classes_of(annotation_type)]
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            key = (annotation_type, *class_ids)
            kept = index.summaries.get(key) if only is None else None
            if kept is not None and kept[0] is known:  # the same images and no write since
                return cast(LabelSummary, kept[1])
            found = [entry for image_id, entry in index.entries.items() if image_id in known]
            damaged = tuple(sorted(image_id for image_id in index.damaged if image_id in known))
            summary = summarize(annotation_type, known, found, damaged, class_ids)
            if only is None:
                index.summaries[key] = (known, summary)
            return summary

    def recent_label_times(
        self, project_id: str, since_ns: int, *, annotation_type: str = CLASSIFICATION
    ) -> list[str]:
        """Give the times a person last labeled the images whose label file changed since a moment.

        The stamp of a file (its modification time, kept in the index) tells which files can hold a recent
        time; the time itself is the ``updated.at`` stored in the label. A label kept by the store for that
        stamp (written or read before) is not read again, so the labels of a large import are not read on
        every call.

        Args:
            project_id: the project id.
            since_ns: the modification time (nanoseconds since the epoch) from which a file is read.
            annotation_type: the annotation type.

        Returns:
            The ``updated.at`` (ISO 8601 UTC) of each image with a label whose last change was a person's
            (an import is left out).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.active(project_id)
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            wanted = [
                (image_id, index.stamps[image_id])
                for image_id, entry in index.entries.items()
                if image_id in known and entry.labeled and index.stamps[image_id][0] >= since_ns
            ]
        times: list[str] = []
        for image_id, file_stamp in wanted:
            try:
                record = self._stamped_record(project_id, annotation_type, image_id, file_stamp)
            except AppError:
                continue  # a damaged file holds no time
            stamp = record.updated or {}
            if stamp.get("by") in LABEL_SOURCES and stamp.get("via") != IMPORT and "at" in stamp:
                times.append(str(stamp["at"]))  # an import is not a pace of labeling
        return times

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
        excluded: bool = False,
        order: ImageOrder | None = None,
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
            role: when given, only the images with this role (``taught``, ``measure``, ``in_progress`` or
                ``unlabeled``, see ``role_of``); ``state`` and ``class_id`` are then ignored.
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
                ``ml/embeddings/ranking.py``): the images in it first in that order, then the others in import
                order, and the images kept to measure last in import order whatever the file says, so their
                place reveals nothing. It replaces ``review_order``; the filter and the total stay the same.
            check: with ``suggested``, only the images to check: marked as having no object, with a suggested
                box of a version (``review.is_check``).
            name: when given (and not blank), only the images whose file name contains this text, ignoring
                case; it composes (AND) with every other filter, ``role`` and ``marks`` included.
            excluded: True to list only the excluded images (the other lists never give them).
            order: when given, the order a person chose (``image_order.sort_images``): it replaces the import,
                task, review and most useful orders; the filter and the total stay the same.

        Returns:
            The number of matching images and the page, in import order (the order of ``only`` when given,
            the review order when asked, ``order`` when given), each image with its entry in the type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            InvalidRequest: if ``status`` is given for a type that is not of boxes, names an unknown state or
                ``class_id`` has too many ids.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        statuses = status_filter(status, annotation_type)
        known = self.images.excluded(project_id) if excluded else self.images.active(project_id)
        records = _records_of(known, only, name)
        listed = self._listed(project_id, annotation_type)
        entries = listed.entries
        levels = () if level is None else (level,) if isinstance(level, str) else tuple(level)
        wanted = class_filter(class_id)
        ranked = review_order and order is None  # a chosen order replaces the review order
        chosen = _choose(
            records, listed, state, wanted, role, levels, marks, suggested, include_reference, ranked, check
        )
        if statuses and marks is None and not (role is not None and suggested is None and not levels):
            chosen = _with_status(chosen, entries, statuses, include_reference)
        if order is not None:
            return _page(
                order_images(chosen, order, self.images.load(project_id)), entries, offset, limit, None
            )
        return _page(chosen, entries, offset, limit, useful_order if suggested is not None else None)

    def _listed(self, project_id: str, annotation_type: str) -> Listed:
        """Give what a list reads of the index, kept until a label is written.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            A copy of the entries and the ids picked out of them, so a list does not copy and test every
            entry again. Do not change it.
        """
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            key = ("listed", annotation_type)
            kept = index.summaries.get(key)
            if kept is None:
                entries = dict(index.entries)
                classed: dict[str, set[str]] = {}
                for image_id, entry in entries.items():
                    for class_id in (
                        *entry.class_ids,
                        *(class_id for class_id, count in entry.boxes if count > 0),
                    ):
                        classed.setdefault(class_id, set()).add(image_id)
                listed = Listed(
                    entries,
                    frozenset(image_id for image_id, entry in entries.items() if is_settled(entry)),
                    {class_id: frozenset(ids) for class_id, ids in classed.items()},
                )
                kept = (None, listed)  # nothing to compare: a write empties the summaries
                index.summaries[key] = kept
            return cast(Listed, kept[1])

    def _active(
        self, project_id: str, annotation_type: str
    ) -> tuple[Mapping[str, ImageRecord], dict[str, LabelEntry]]:
        """Give the images the project lists (none in the trash) with their index entries.

        The answer is kept with the index until a label is written or the images of the project change.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The images and, by id, their entries in the index, in the order of the index. Do not change them.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.active(project_id)
        key = ("active", annotation_type)
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            kept = index.summaries.get(key)
            if kept is None or kept[0] is not known:
                entries = {image_id: entry for image_id, entry in index.entries.items() if image_id in known}
                kept = (known, entries)
                index.summaries[key] = kept
            return known, cast(dict[str, LabelEntry], kept[1])

    def _active_entries(self, project_id: str, annotation_type: str) -> dict[str, LabelEntry]:
        """Give the index entries of the images the project lists (see ``_active``).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            Image id to its entry in the index. Do not change it.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return self._active(project_id, annotation_type)[1]

    def _from_active[T](
        self,
        project_id: str,
        annotation_type: str,
        key: tuple[str, ...],
        build: Callable[[Mapping[str, ImageRecord], dict[str, LabelEntry]], T],
    ) -> T:
        """Give what ``build`` makes of the active images and entries, kept until they change.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            key: what the answer is kept under, with the annotation type.
            build: makes the answer from the images and the entries of ``_active``.

        Returns:
            The answer; the same object while no label is written and the images do not change.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        known, entries = self._active(project_id, annotation_type)
        key = (*key, annotation_type)
        with self.projects.lock(project_id):
            summaries = self._index(project_id, annotation_type).summaries
            kept = summaries.get(key)
            if kept is not None and kept[0] is entries:
                return cast(T, kept[1])
            answer = build(known, entries)
            summaries[key] = (entries, answer)
            return answer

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
        found = self._from_active(
            project_id,
            annotation_type,
            ("support", str(include_batch_accepted)),
            lambda known, entries: derive_support(
                [entries[image_id] for image_id in known if image_id in entries], include_batch_accepted
            ),
        )
        return dict(found)

    def support_sets(
        self, project_id: str, include_batch_accepted: bool = False, *, annotation_type: str = CLASSIFICATION
    ) -> dict[str, tuple[str, ...]]:
        """Derive the training support of a project with several classes per image (``derive_set_support``).

        Args:
            project_id: the project id.
            include_batch_accepted: True when the project accepted bulk-accepted labels as support.
            annotation_type: the annotation type.

        Returns:
            Image id to its classes (empty for "none of these"), in import order, only for images the project
            lists.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        known = self.images.active(project_id)
        entries = self._active_entries(project_id, annotation_type)
        return derive_set_support(
            [entries[image_id] for image_id in known if image_id in entries], include_batch_accepted
        )

    def object_support(self, project_id: str, annotation_type: str) -> tuple[int, dict[str, int]]:
        """Count the support of a type of objects from the index (see ``filters.object_support``).

        Args:
            project_id: the project id.
            annotation_type: the annotation type (boxes, polygons or masks).

        Returns:
            The number of images of the support and its objects per class id.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            return object_support(entries[image_id] for image_id in known if image_id in entries)

    def labeled_ids(self, project_id: str, annotation_type: str) -> frozenset[str]:
        """Give the ids of the images with a label in an annotation type (from the index: no file is read).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The ids of the images of the project labeled in the annotation type (a class, or marked complete).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return self._from_active(
            project_id,
            annotation_type,
            ("labeled",),
            lambda _, entries: frozenset(image_id for image_id, entry in entries.items() if entry.labeled),
        )

    def ids_of_classes(self, project_id: str, annotation_type: str, class_ids: Collection[str]) -> set[str]:
        """Give the ids of the images labeled with one of some classes (from the index: no file is read).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            class_ids: the class ids; an image counts when it has any of them (its class, or a box of one).

        Returns:
            The ids of the images of the project with one of the classes; an unknown class matches nothing.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        entries = self._active_entries(project_id, annotation_type)
        return {image_id for image_id, entry in entries.items() if has_any_class(entry, class_ids)}

    def revisions(self, project_id: str, annotation_type: str, started: bool = False) -> Mapping[str, int]:
        """Give the ``rev`` of the label of every labelled image in an annotation type (from the index).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            started: True to also give the images in progress (objects that nobody marked complete).

        Returns:
            The revision, by id, of the labeled (or, with ``started``, started) images of the project in the
            annotation type; kept until a label is written or the images change. Do not change it.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return self._from_active(
            project_id,
            annotation_type,
            ("revisions", str(started)),
            lambda _, entries: {
                image_id: entry.rev
                for image_id, entry in entries.items()
                if (entry.started if started else entry.labeled)
            },
        )

    def reviewed_origins(self, project_id: str, annotation_type: str) -> list[tuple[str, JsonObject]]:
        """Give the origin of every label a person made from a suggestion, one by one (the review of a round).

        Only the index is scanned; a label file is read only for the images whose label is ``confirmed`` or
        ``corrected``, or "none of these", which keeps its answer in ``none_answer`` (an ``accepted_batch``
        label is not a one-by-one answer and is left out).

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
        entries = self._active_entries(project_id, annotation_type)
        ensure_image_class_type(annotation_type)
        reviewed = (CONFIRMED, CORRECTED)
        ids = [
            image_id
            for image_id, entry in entries.items()
            if entry.source in reviewed or (entry.complete and entry.class_id is None)
        ]
        found: list[tuple[str, JsonObject]] = []
        for image_id in ids:
            record = self._peek(project_id, image_id, annotation_type)
            item = record.class_label if record is not None else None
            if item is not None and item.origin is not None:
                found.append((item.source, item.origin))
            elif record is not None and record.none_answer and record.none_answer.get("source") in reviewed:
                found.append((str(record.none_answer["source"]), dict(record.none_answer["from"])))
        return found

    def evaluation_stamps(self, project_id: str, annotation_type: str) -> dict[str, tuple[int, int]]:
        """Give the stamp of the label file of every image in the evaluation (a cheap way to see a change).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            Image id to (modified time, size) for the images that keep a reference no person has labelled.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
        """
        require_type(self.projects.get(project_id), annotation_type)
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            return {
                image_id: index.stamps[image_id]
                for image_id, entry in index.entries.items()
                if entry.in_evaluation and image_id in index.stamps
            }

    def roles(self, project_id: str, annotation_type: str) -> Mapping[str, Role]:
        """Give the role of every active image that has one (``role_of``); an image left out is ``unlabeled``.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The role by image id of the images that teach, are kept to measure or are in progress; kept
            until a label is written or the images change. Do not change it.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return self._from_active(
            project_id,
            annotation_type,
            ("roles",),
            lambda _, entries: {
                image_id: role
                for image_id, entry in entries.items()
                if (role := role_of(entry)) != ROLE_UNLABELED
            },
        )

    def suggestions(
        self, project_id: str, annotation_type: str
    ) -> Mapping[str, tuple[str | None, str | None]]:
        """Give the suggestion an unlabeled image shows (the one its list shows: none while it is held back).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The class id and the level of the suggestion by image id, for the active images with no label and
            a suggestion they may show; kept until a label is written or the images change. Do not change it.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return self._from_active(
            project_id,
            annotation_type,
            ("suggestions",),
            lambda _, entries: {
                image_id: (entry.suggested, entry.level)
                for image_id, entry in entries.items()
                if role_of(entry) == ROLE_UNLABELED and shows_suggestion(entry)
            },
        )

    def reference_ids(self, project_id: str, annotation_type: str) -> frozenset[str]:
        """Give the ids of the images that keep a reference label no person has labelled (the evaluation set).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The ids of the images of the project whose role is ``measure`` in the annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return self._from_active(
            project_id,
            annotation_type,
            ("reference",),
            lambda _, entries: frozenset(
                image_id for image_id, entry in entries.items() if role_of(entry) == ROLE_MEASURE
            ),
        )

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
        return sum(
            1
            for entry in self._active_entries(project_id, annotation_type).values()
            if has_class(entry, class_id)
        )

    def count_labeled(self, project_id: str, annotation_type: str) -> int:
        """Count the images with work in an annotation type, in progress too (what removing the type deletes).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The number of images of the project labeled or in progress in the annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        return sum(1 for entry in self._active_entries(project_id, annotation_type).values() if entry.started)

    def type_facts(self, project_id: str, annotation_type: str) -> TypeFacts:
        """Count what an annotation type holds in one pass: labeled, kept to measure and whether it is in use.

        The answer is kept with the index until a label is written or the images of the project change.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The images labeled by the rule of the Label area (``summary``), the images kept to measure, and
            whether any image of the project, in the trash too (its labels come back with it), holds a label,
            a reference or a suggestion.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.active(project_id)
        key = ("facts", annotation_type)
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            kept = index.summaries.get(key)
            if kept is not None and kept[0] is known:
                return cast(TypeFacts, kept[1])
            labeled = references = 0
            used = False
            for image_id, entry in index.entries.items():
                used = used or entry.started or entry.reference is not None or entry.suggested is not None
                if image_id in known:
                    labeled += entry.labeled and not is_pending(entry)
                    references += role_of(entry) == ROLE_MEASURE
            facts = TypeFacts(labeled, references, used)
            index.summaries[key] = (known, facts)
            return facts

    def count_for(self, project_id: str, image_ids: Collection[str]) -> LabelCounts:
        """Count the labels, references and suggestions of some images (what deleting them would delete).

        The suggestions are the ones the person could still review: an image kept to measure (it has a
        reference label) holds suggestions nobody reviews, so they are not counted, as in the Overview.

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
        known = self.images.active(project_id)
        wanted = {image_id for image_id in image_ids if image_id in known}
        labels = references = suggestions = 0
        with self.projects.lock(project_id):
            for annotation_type in project.types:
                entries = self._index(project_id, annotation_type).entries
                found = [entries[image_id] for image_id in wanted if image_id in entries]
                labels += sum(1 for entry in found if entry.started)
                references += sum(1 for entry in found if entry.reference is not None)
                suggestions += sum(
                    1 for entry in found if entry.suggested is not None and entry.reference is None
                )
        return LabelCounts(labels, references, suggestions)
