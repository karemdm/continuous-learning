"""Writing the suggestions of a model, and counting what is left to review."""

from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import replace
from typing import cast

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.boxes.status import STATUSES, StatusCounts, status_counts
from continuous_learning.labeling.classes.constants import SUGGESTION_ID, SUGGESTION_KIND
from continuous_learning.labeling.classes.filters import (
    class_filter,
    ensure_image_class_type,
    in_class_scope,
    status_filter,
)
from continuous_learning.labeling.classes.label_index import (
    LabelEntry,
)
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.classes.review import (
    ReviewCounts,
    apply_rejections,
    rejected_classes,
    rejected_none,
    review_counts,
    side_rejections,
    skip_none,
)
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.projects.classes import find
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION, Project, require_type


class ClassSuggestions(LabelStore):
    """Writing the suggestions of a model, and counting what is left to review."""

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
        With several classes per image a rejected "none of these" is not offered again (``review.skip_none``).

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
            ClassNotFound: if a guess names no class or a class the annotation type does not have; the
                images before it are already written.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        ensure_image_class_type(annotation_type)
        known = self.images.active(project_id)
        written = 0
        for image_id, guess in guesses:
            if image_id not in known:
                continue
            with self.projects.lock(project_id):
                project = self.projects.get(project_id)
                find(project, str(guess.get("class", "")), annotation_type)
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                if current.class_label is not None:
                    continue
                shown = apply_rejections(guess, _standing_rejections(project, current, annotation_type))
                if rejected_none(current.rejected_suggestions):
                    shown = skip_none(shown)
                changed = replace(
                    current, suggestions=({"id": SUGGESTION_ID, "kind": SUGGESTION_KIND, **shown},)
                )
                self._store(project_id, stored.with_record(changed), annotation_type)
                written += 1
        return written

    def pending_class_suggestions(
        self, project_id: str, annotation_type: str, only: Sequence[str] | None = None
    ) -> list[tuple[str, tuple[JsonObject, ...]]]:
        """Read the suggested class of the images pending review (none kept to measure).

        Args:
            project_id: the project id.
            annotation_type: the annotation type of a class of the whole image.
            only: when given, only these image ids (a task or a job); ids the project does not have are
                skipped.

        Returns:
            ``[(image_id, (suggestion,))]`` in import order: the one suggestion a person answers per image.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
        """
        found = self._pending_suggestions(project_id, annotation_type, only, frozenset({SUGGESTION_KIND}))
        return [(image_id, suggestions[:1]) for image_id, suggestions in found]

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
            The counts, from the index (no label file is read); the four buckets (to label, to review,
            labelled, kept) add up to the images of the scope.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        scope = (only, include_reference, class_id)
        return cast(ReviewCounts, self._scope_counts(project_id, annotation_type, scope, review_counts))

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
        scope = (only, include_reference, class_id)
        return cast(StatusCounts, self._scope_counts(project_id, annotation_type, scope, status_counts))

    def _scope_counts(
        self,
        project_id: str,
        annotation_type: str,
        scope: tuple[Sequence[str] | None, bool, str | Collection[str] | None],
        count: Callable[[Iterable[LabelEntry | None], bool], object],
    ) -> object:
        """Count the entries of a scope, keeping the counts of the whole project until the next write.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            scope: ``only``, ``include_reference`` and ``class_id`` as ``review_summary`` takes them.
            count: what counts the entries (``review_counts`` or ``status_counts``).

        Returns:
            What ``count`` gives for the entries of the images of the scope.
        """
        only, include_reference, class_id = scope
        known = self.images.active(project_id)
        wanted: Iterable[str] = known if only is None else [item for item in only if item in known]
        classes = class_filter(class_id)
        whole = only is None and not classes
        key = (count.__name__, annotation_type, str(include_reference))
        with self.projects.lock(project_id):
            index = self._index(project_id, annotation_type)
            kept = index.summaries.get(key) if whole else None
            if kept is not None and kept[0] is known:  # the same images and no write since
                return kept[1]
            found: Iterable[LabelEntry | None] = (index.entries.get(image_id) for image_id in wanted)
            if classes:
                found = (entry for entry in found if in_class_scope(entry, classes))
            counts = count(found, include_reference)
            if whole:
                index.summaries[key] = (known, counts)
            return counts


def _standing_rejections(project: Project, current: LabelRecord, annotation_type: str) -> Sequence[str]:
    """Give the classes a person rejected on an image that a new guess must skip.

    Args:
        project: the project.
        current: the label of the image in the annotation type.
        annotation_type: the annotation type.

    Returns:
        The rejected classes that still exist; in the anomaly type a rejected defect class stands for every
        defect class (``review.side_rejections``).
    """
    if not current.rejected_suggestions:
        return ()
    classes = project.classes_of(annotation_type)
    existing = {item.id for item in classes}
    rejected: Sequence[str] = [
        name for name in rejected_classes(current.rejected_suggestions) if name in existing
    ]
    if annotation_type == ANOMALY:
        rejected = side_rejections(rejected, [item.id for item in classes if not item.reserved])
    return rejected
