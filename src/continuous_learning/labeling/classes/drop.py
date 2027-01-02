"""Removing the pending suggestions of some model versions, and the references of a class that is deleted.

A pending suggestion is an item of ``suggestions`` in the block of an annotation type: a class of the whole
image, a box, a mask or a region, each with the ``model`` (the version) that wrote it. Removing them never
touches a label (``image_classes``, ``objects``, ``complete``, ``absent``), nor ``rejected_suggestions``, nor
``rev``: a label that came from an accepted or corrected suggestion is a label, not a suggestion. The mask
files the removed suggestions pointed at go with them (``LabelStore._store`` prunes them).
"""

from collections.abc import Callable
from dataclasses import replace
from functools import partial

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.constants import IMAGE_CLASS_TYPES
from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.projects.project_models import Project, require_type

# Tells, from the ``model`` of a suggestion (an int, or None when it has none), whether it is removed
ModelTest = Callable[[object], bool]


def is_model(number: int, model: object) -> bool:
    """Tell whether a suggestion comes from a version.

    Args:
        number: the version.
        model: the ``model`` of the suggestion.

    Returns:
        True when they are the same version.
    """
    return isinstance(model, int) and not isinstance(model, bool) and model == number


def made_by_version(model: object) -> bool:
    """Take the suggestions a version wrote, not the ones found from a text (they have no version).

    Args:
        model: the ``model`` of the suggestion.

    Returns:
        True when the suggestion has a version.
    """
    return model is not None


def of_models(chosen: ModelTest, item: JsonObject) -> bool:
    """Tell whether a suggestion comes from one of the chosen versions.

    Args:
        chosen: tells, from the ``model`` of a suggestion, whether it is removed.
        item: the suggestion.

    Returns:
        True when ``chosen`` takes its ``model``.
    """
    return chosen(item.get("model"))


def of_class(class_id: str, item: JsonObject) -> bool:
    """Tell whether a suggestion names a class.

    Args:
        class_id: the class id.
        item: the suggestion (a class of the whole image, a box, a mask or a region).

    Returns:
        True when its ``class`` is ``class_id``.
    """
    return item.get("class") == class_id


def of_unknown_class(known: frozenset[str], item: JsonObject) -> bool:
    """Tell whether a suggestion names a class the annotation type no longer has.

    Args:
        known: the class ids of the annotation type.
        item: the suggestion.

    Returns:
        True when its ``class`` is a class id that is not among ``known``.
    """
    class_id = item.get("class")
    return isinstance(class_id, str) and class_id not in known


class SuggestionDrops(LabelStore):
    """Removing the pending suggestions of some model versions, and the references of a deleted class."""

    def _with_suggestions(
        self, project_id: str, annotation_type: str, unlabeled_only: bool = False
    ) -> list[str]:
        """List the images whose label of an annotation type holds a suggestion, from the index.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            unlabeled_only: True to leave out the images that already have a label.

        Returns:
            The image ids, in import order.
        """
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            return [
                image_id
                for image_id in known
                if (entry := entries.get(image_id)) is not None
                and (entry.suggested is not None or entry.level is not None)
                and not (unlabeled_only and entry.started)
            ]

    def has_suggestion_of(self, project_id: str, annotation_type: str, chosen: ModelTest) -> bool:
        """Tell whether an unlabelled image holds a pending suggestion of the chosen versions.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            chosen: tells, from the ``model`` of a suggestion, whether it counts.

        Returns:
            True at the first such suggestion.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        return any(
            any(
                chosen(item.get("model"))
                for item in self._read(project_id, image_id).record(annotation_type).suggestions
            )
            for image_id in self._with_suggestions(project_id, annotation_type, unlabeled_only=True)
        )

    def suggested_by(self, project_id: str, annotation_type: str, chosen: ModelTest) -> list[str]:
        """List the unlabelled images that hold a pending suggestion of the chosen versions.

        An image that already has a label is left out: its old suggestion waits for no answer (removing it
        still takes it away, see ``drop_suggestions``).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            chosen: tells, from the ``model`` of a suggestion, whether it counts (``is_model``).

        Returns:
            The image ids, in import order.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        require_type(self.projects.get(project_id), annotation_type)
        found: list[str] = []
        for image_id in self._with_suggestions(project_id, annotation_type, unlabeled_only=True):
            record = self._read(project_id, image_id).record(annotation_type)
            if any(chosen(item.get("model")) for item in record.suggestions):
                found.append(image_id)
        return found

    def drop_suggestions(self, project_id: str, annotation_type: str, chosen: ModelTest) -> int:
        """Remove the pending suggestions of the chosen versions; labels never change.

        Each image is one write under the lock of the project. The other suggestions of an image stay.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            chosen: tells, from the ``model`` of a suggestion, whether it is removed.

        Returns:
            How many images lost a suggestion.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        return self._drop_where(project_id, annotation_type, partial(of_models, chosen))

    def drop_class(self, project_id: str, class_id: str, annotation_type: str) -> int:
        """Remove what still points at a class that is being deleted: its references and pending suggestions.

        An image whose only suggestion named the class goes back to the images to label.

        Args:
            project_id: the project id.
            class_id: the class id.
            annotation_type: the annotation type of the class.

        Returns:
            How many images lost a reference or a suggestion.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        dropped = self.drop_references(project_id, class_id, annotation_type)
        return dropped + self._drop_where(project_id, annotation_type, partial(of_class, class_id))

    def drop_unknown_classes(self, project: Project) -> int:
        """Remove the pending suggestions whose class the project no longer has, in every annotation type.

        Deleting a class takes its suggestions with it; this clears the ones a class deleted without them
        left behind. Labels never change. For a class of the whole image the index tells the images (it holds
        their one suggestion); for objects it holds only the first, so every image with a suggestion is read.

        Args:
            project: the project.

        Returns:
            How many images lost a suggestion.

        Raises:
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        changed = 0
        for annotation_type in project.types:
            known = frozenset(item.id for item in project.classes_of(annotation_type))
            gone = partial(of_unknown_class, known)
            if annotation_type not in IMAGE_CLASS_TYPES:
                changed += self._drop_where(project.id, annotation_type, gone)
                continue
            with self.projects.lock(project.id):
                entries = self._index(project.id, annotation_type).entries
                waiting = [
                    image_id
                    for image_id, entry in entries.items()
                    if entry.suggested is not None and entry.suggested not in known
                ]
            if waiting:
                changed += self._drop_where(project.id, annotation_type, gone, waiting)
        return changed

    def _drop_where(
        self,
        project_id: str,
        annotation_type: str,
        gone: Callable[[JsonObject], bool],
        only: list[str] | None = None,
    ) -> int:
        """Remove the pending suggestions that a test takes; labels never change.

        Each image is one write under the lock of the project. The other suggestions of an image stay.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            gone: tells, from a suggestion, whether it is removed.
            only: when given, only these image ids are looked at; else every image with a suggestion.

        Returns:
            How many images lost a suggestion.
        """
        require_type(self.projects.get(project_id), annotation_type)
        changed = 0
        waiting = self._with_suggestions(project_id, annotation_type) if only is None else only
        for image_id in waiting:
            with self.projects.lock(project_id):
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                kept = tuple(item for item in current.suggestions if not gone(item))
                if len(kept) == len(current.suggestions):
                    continue
                self._store(
                    project_id, stored.with_record(replace(current, suggestions=kept)), annotation_type
                )
                changed += 1
        return changed

    def drop_references(self, project_id: str, class_id: str, annotation_type: str) -> int:
        """Remove the reference labels (kept to measure) that carry a class (it is being deleted).

        Args:
            project_id: the project id.
            class_id: the class id.
            annotation_type: the annotation type of the class.

        Returns:
            How many images lost their reference.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if a label file cannot be read.
            WriteFailed: if a file stays locked by another program.
        """
        require_type(self.projects.get(project_id), annotation_type)
        known = self.images.load(project_id)
        with self.projects.lock(project_id):
            entries = self._index(project_id, annotation_type).entries
            waiting = [
                image_id
                for image_id in known
                if (entry := entries.get(image_id)) is not None and entry.reference == class_id
            ]
        changed = 0
        for image_id in waiting:
            with self.projects.lock(project_id):
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                if current.reference is None or current.reference.class_id != class_id:
                    continue
                self._store(project_id, stored.with_record(replace(current, reference=None)), annotation_type)
                changed += 1
        return changed
