"""Removing the pending suggestions of some model versions, and the references of a class that is deleted.

A pending suggestion is an item of ``suggestions`` in the block of an annotation type: a class of the whole
image, a box, a mask or a region, each with the ``model`` (the version) that wrote it. Removing them never
touches a label (``image_classes``, ``objects``, ``complete``, ``absent``), nor ``rejected_suggestions``, nor
``rev``: a label that came from an accepted or corrected suggestion is a label, not a suggestion. The mask
files the removed suggestions pointed at go with them (``LabelStore._store`` prunes them).
"""

from collections.abc import Callable
from dataclasses import replace

from continuous_learning.labeling.classes.store import LabelStore
from continuous_learning.projects.project_models import require_type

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


def is_gone(existing: frozenset[int], model: object) -> bool:
    """Tell whether a suggestion comes from a version that no longer exists.

    Args:
        existing: the numbers of the versions of the annotation type.
        model: the ``model`` of the suggestion.

    Returns:
        True when the suggestion names no version, or one that is not among ``existing``.
    """
    return not isinstance(model, int) or isinstance(model, bool) or model not in existing


def every_model(model: object) -> bool:
    """Take every suggestion, whatever version wrote it.

    Args:
        model: the ``model`` of the suggestion.

    Returns:
        Always True.
    """
    del model
    return True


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

    def suggested_by(self, project_id: str, annotation_type: str, chosen: ModelTest) -> list[str]:
        """List the unlabelled images that hold a pending suggestion of the chosen versions.

        An image that already has a label is left out: its old suggestion waits for no answer (removing it
        still takes it away, see ``drop_suggestions``).

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            chosen: tells, from the ``model`` of a suggestion, whether it counts (``is_model``, ``is_gone``).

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
        require_type(self.projects.get(project_id), annotation_type)
        changed = 0
        for image_id in self._with_suggestions(project_id, annotation_type):
            with self.projects.lock(project_id):
                stored = self._read(project_id, image_id)
                current = stored.record(annotation_type)
                kept = tuple(item for item in current.suggestions if not chosen(item.get("model")))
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
