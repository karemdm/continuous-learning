"""Annotation types of a project: the catalogue, and listing, adding and removing them.

A project is a dataset with one or more annotation types (``projects.py``); classes and labels belong to an
annotation type. Adding an annotation type is allowed only for the annotation types available now
(``type_not_available`` for the others). Removing an annotation type deletes its classes and empties its
labels in every label file, which cannot be undone, so an annotation type with labels is removed only when the
request confirms with the number of labelled images it saw (``type_has_labels`` otherwise, carrying the
current number). A project keeps at least one annotation type (``type_last``) and a project used by a job
refuses the removal (``project_busy``).
"""

from dataclasses import dataclass

from continuous_learning.core.errors_projects import TypeHasLabels
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.project_models import (
    AVAILABLE_TYPES,
    DEFECT_NAME,
    KNOWN_TYPES,
    ProjectClass,
    require_type,
)
from continuous_learning.projects.projects import Projects


@dataclass(frozen=True)
class TypeKind:
    """A kind of annotation type the data model knows.

    Attributes:
        id: the annotation type id (the name of the functionality).
        available: True when it can be added to a project now.
    """

    id: str
    available: bool


@dataclass(frozen=True)
class TypeInfo:
    """An annotation type of a project with what the interface shows about it.

    Attributes:
        id: the annotation type id.
        available: True when the type is available in this version (a type of a project always is, unless the
            workspace was written by a newer version).
        classes: the classes of the annotation type, in display order.
        labeled: the number of images with a label in the annotation type.
    """

    id: str
    available: bool
    classes: tuple[ProjectClass, ...]
    labeled: int


def catalogue() -> list[TypeKind]:
    """List every kind of annotation type, in display order, with its availability.

    Returns:
        One item per kind of ``KNOWN_TYPES``.
    """
    return [TypeKind(annotation_type, annotation_type in AVAILABLE_TYPES) for annotation_type in KNOWN_TYPES]


class AnnotationTypes:
    """The annotation types of the projects of a workspace.

    Attributes:
        projects: the project store (``project.json`` holds the annotation types and their classes).
        labels: the label store (counts the labels of an annotation type and empties them on removal).
    """

    def __init__(self, projects: Projects, labels: Labels) -> None:
        self.projects = projects
        self.labels = labels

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
        return TypeInfo(
            annotation_type,
            annotation_type in AVAILABLE_TYPES,
            project.classes_of(annotation_type),
            self.labels.count_labeled(project_id, annotation_type),
        )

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
            TypeNotAvailable: if the annotation type is not available yet.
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
