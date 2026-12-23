"""Annotation types of a project: the catalogue, and listing, adding and removing them.

A project is a dataset with one or more annotation types (``projects.py``); classes and labels belong to an
annotation type. Adding an annotation type is allowed only for the annotation types this version knows
(``type_unknown`` for the others). Removing an annotation type deletes its classes and empties its
labels in every label file, which cannot be undone, so an annotation type with labels is removed only when the
request confirms with the number of labelled images it saw (``type_has_labels`` otherwise, carrying the
current number). A project keeps at least one annotation type (``type_last``) and a project used by a job
refuses the removal (``project_busy``).

Changing an annotation type puts another one in its place with the same classes, for a type chosen by mistake:
only while the type holds no work, that is no label, reference, suggestion or model version
(``type_not_empty`` otherwise). Images and tasks do not depend on the type and stay as they are. The same
rule holds for the choice of the classification type between one class per image and several
(``set_multi_label``).
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from typing import Protocol

from continuous_learning.core.errors_projects import (
    ProjectBusy,
    TypeHasLabels,
    TypeNotAvailable,
    TypeNotEmpty,
)
from continuous_learning.projects.project_models import (
    CLASSIFICATION,
    DEFECT_NAME,
    KNOWN_TYPES,
    ProjectClass,
    changed_type,
    ensure_available,
    require_type,
)
from continuous_learning.projects.projects import Projects


@dataclass(frozen=True)
class TypeInfo:
    """An annotation type of a project with what the interface shows about it.

    Attributes:
        id: the annotation type id.
        available: True when this version knows the type (a type of a project always is, unless the workspace
            was written by a newer version).
        classes: the classes of the annotation type, in display order.
        labeled: the number of images with a label in the annotation type.
        changeable: True when the annotation type holds no work, so another type can take its place.
        references: the number of images kept to measure in the annotation type (they are not work to label).
        multi_label: True when an image can have several classes (the classification type only).
    """

    id: str
    available: bool
    classes: tuple[ProjectClass, ...]
    labeled: int
    changeable: bool = False
    references: int = 0
    multi_label: bool = False


@dataclass(frozen=True)
class TypeFacts:
    """What the labels of an annotation type say of it, counted together.

    Attributes:
        labeled: the images with a label in the type, as Label counts them (none waiting for an answer).
        references: the images kept to measure in the type (they are not work to label).
        in_use: True when any image, in the trash too, holds a label, a reference or a suggestion in the type.
    """

    labeled: int
    references: int
    in_use: bool


def no_versions(project_id: str, annotation_type: str) -> int:
    """Count no model version (the counter of a store that does not learn, as in tests).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.

    Returns:
        Always 0.
    """
    return 0


def catalogue() -> list[str]:
    """List every kind of annotation type, in display order; each can be added to a project.

    Returns:
        The ids of ``KNOWN_TYPES``.
    """
    return list(KNOWN_TYPES)


class TypeLabels(Protocol):
    """What the annotation types need of the label store: count the labels of a type and empty them."""

    def count_labeled(self, project_id: str, annotation_type: str) -> int:
        """Give how many images of a project hold work of an annotation type, in progress too."""
        ...

    def type_facts(self, project_id: str, annotation_type: str) -> TypeFacts:
        """Give the labeled images, the images kept to measure and the use of an annotation type."""
        ...

    def clear_type(self, project_id: str, annotation_type: str) -> int:
        """Empty the labels of an annotation type in every label file and give how many files changed."""
        ...


class AnnotationTypes:
    """The annotation types of the projects of a workspace.

    Attributes:
        projects: the project store (``project.json`` holds the annotation types and their classes).
        labels: the label store (counts the labels of an annotation type and empties them on removal).
        versions: counts the model versions of an annotation type of a project.
    """

    def __init__(
        self, projects: Projects, labels: TypeLabels, versions: Callable[[str, str], int] = no_versions
    ) -> None:
        self.projects = projects
        self.labels = labels
        self.versions = versions

    def list_types(self, project_id: str) -> list[TypeInfo]:
        """List the annotation types of a project in display order.

        Args:
            project_id: the project id.

        Returns:
            The annotation types with their classes and the number of labelled images.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``images.json`` cannot be read.
        """
        project = self.projects.get(project_id)
        return [self.info(project_id, annotation_type) for annotation_type in project.types]

    def info(self, project_id: str, annotation_type: str) -> TypeInfo:
        """Describe one annotation type of a project.

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.

        Returns:
            The annotation type with its classes and the number of labelled images.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            DamagedFile: if ``images.json`` cannot be read.
        """
        project = self.projects.get(project_id)
        require_type(project, annotation_type)
        facts = self.labels.type_facts(project_id, annotation_type)
        return TypeInfo(
            annotation_type,
            annotation_type in KNOWN_TYPES,
            project.classes_of(annotation_type),
            facts.labeled,
            not (facts.in_use or self.versions(project_id, annotation_type) > 0),
            facts.references,
            annotation_type == CLASSIFICATION and project.multi_label,
        )

    def in_use(self, project_id: str, annotation_type: str) -> bool:
        """Tell whether an annotation type holds work: a label, a reference, a suggestion or a model version.

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.

        Returns:
            True when changing the type would lose something.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
        """
        return (
            self.labels.type_facts(project_id, annotation_type).in_use
            or self.versions(project_id, annotation_type) > 0
        )

    def change(self, project_id: str, old: str, new: str, defect_name: str = DEFECT_NAME) -> TypeInfo:
        """Put another annotation type in the place of one that holds no work, keeping its classes.

        Args:
            project_id: the project id.
            old: the annotation type the project has.
            new: the annotation type that takes its place.
            defect_name: the name of the first defect class when the anomaly type arrives with no class.

        Returns:
            The new annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have ``old``.
            TypeUnknown: if the app does not know ``new``.
            TypeExists: if the project already has ``new``.
            ProjectBusy: if a job is using the project.
            TypeNotEmpty: if ``old`` has a label, a reference, a suggestion or a model version.
        """
        ensure_available(new)
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, old)
            reason = self.projects.busy_reason(project_id)
            if reason is not None:
                raise ProjectBusy(project.name, reason, project_id)
            if self.in_use(project_id, old):
                raise TypeNotEmpty(old)
            self.labels.clear_type(project_id, old)  # the index files of the old type, with nothing in them
            self.projects.update(project_id, partial(changed_type, old, new, defect_name=defect_name))
        return self.info(project_id, new)

    def set_multi_label(self, project_id: str, annotation_type: str, multi_label: bool) -> TypeInfo:
        """Choose one class or several classes per image, while the annotation type holds no work.

        Args:
            project_id: the project id.
            annotation_type: the annotation type id; only the classification type has the choice.
            multi_label: True for several classes per image, False for one.

        Returns:
            The annotation type as it is now (unchanged when it already had the choice).

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            TypeNotAvailable: if the annotation type is not the classification type.
            ProjectBusy: if a job is using the project.
            TypeNotEmpty: if the annotation type has a label, a reference, a suggestion or a model version.
        """
        with self.projects.lock(project_id):
            project = self.projects.get(project_id)
            require_type(project, annotation_type)
            if annotation_type != CLASSIFICATION:
                raise TypeNotAvailable(annotation_type, CLASSIFICATION)
            if project.multi_label != multi_label:
                reason = self.projects.busy_reason(project_id)
                if reason is not None:
                    raise ProjectBusy(project.name, reason, project_id)
                if self.in_use(project_id, annotation_type):
                    raise TypeNotEmpty(annotation_type)
                self.projects.update(project_id, partial(replace, multi_label=multi_label))
        return self.info(project_id, annotation_type)

    def add(self, project_id: str, annotation_type: str, defect_name: str = DEFECT_NAME) -> TypeInfo:
        """Add an annotation type to a project, last in the display order, with no classes and no labels.

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.
            defect_name: the name of the first defect class of an anomaly type.

        Returns:
            The new annotation type.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeUnknown: if the app does not know the annotation type.
            TypeExists: if the project already has the annotation type.
        """
        self.projects.add_type(project_id, annotation_type, defect_name)
        return self.info(project_id, annotation_type)

    def remove(self, project_id: str, annotation_type: str, confirm: int | None = None) -> int:
        """Remove an annotation type: labels are emptied in every file, then the type and its classes go.

        Everything runs under the lock of the project, so no label is written between the count and the
        removal. The labels are emptied first: if writing ``project.json`` then fails, the type stays listed
        with no labels, and removing it again needs no confirmation (nothing is left to lose).

        Args:
            project_id: the project id.
            annotation_type: the annotation type id.
            confirm: the number of labelled images the person was shown; required when the type has labels.

        Returns:
            The number of label files that were emptied.

        Raises:
            ProjectNotFound: if there is no such project.
            TypeNotFound: if the project does not have the annotation type.
            LastType: if it is the only annotation type of the project.
            ProjectBusy: if a job is using the project.
            TypeHasLabels: if the annotation type has labels and ``confirm`` is not their current number.
            WriteFailed: if a label file stays locked by another program.
            DiskFull: if the disk has no space left.
        """
        with self.projects.lock(project_id):
            self.projects.check_removable(self.projects.get(project_id), annotation_type)
            count = self.labels.count_labeled(project_id, annotation_type)
            if count and confirm != count:
                raise TypeHasLabels(annotation_type, count)
            emptied = self.labels.clear_type(project_id, annotation_type)
            self.projects.remove_type(project_id, annotation_type)
        return emptied
