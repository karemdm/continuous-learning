"""Route of the Projects page: every project with what its row or tile shows, in one answer.

``GET /api/project-cards`` gives the list of ``GET /api/projects`` and, for each project, its annotation types
(their kind, classes and labeled images), the images of the project and the images of its first type kept to
measure (the reference labels). The page needs nothing else, so it reads the whole list in one request; what a
type costs to read for its other traits (``changeable``) is left to ``GET .../types``.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.core.errors import AppError
from continuous_learning.projects.project_models import KNOWN_TYPES, Project
from continuous_learning.web.api.deps import LabelsDep, ProjectsDep
from continuous_learning.web.api.projects.projects_api import (
    ClassOut,
    DamagedOut,
    ProjectOut,
    class_out,
    project_out,
)
from continuous_learning.web.api.projects.types_api import TypeKindOut, kind_out

router = APIRouter(prefix="/api")


class CardTypeOut(TypeKindOut):
    """An annotation type of a project as the Projects page shows it: traits, classes, labeled images."""

    available: bool
    classes: list[ClassOut]
    labeled: int


class ProjectCardOut(ProjectOut):
    """A project with its types and the counts of its first type.

    ``type_list`` is empty and ``images`` null when they cannot be read; the list still shows the project.
    """

    type_list: list[CardTypeOut]
    images: int | None
    references: int


class ProjectCardListOut(BaseModel):
    """Answer of ``GET /api/project-cards``: the good projects with their counts and the damaged folders."""

    projects: list[ProjectCardOut]
    damaged: list[DamagedOut]


def project_card(project: Project, labels: LabelsDep) -> ProjectCardOut:
    """Read what the Projects page shows of one project.

    Args:
        project: the project.
        labels: the label store.

    Returns:
        The project with its types, its images and the reference images of its first type.
    """
    type_list: list[CardTypeOut] = []
    images: int | None = None
    references = 0
    try:
        for annotation_type in project.types:
            summary = labels.summary(project.id, annotation_type=annotation_type)
            type_list.append(
                CardTypeOut(
                    **kind_out(annotation_type).model_dump(),
                    available=annotation_type in KNOWN_TYPES,
                    classes=[class_out(item) for item in project.classes_of(annotation_type)],
                    labeled=summary.labeled,
                )
            )
            if len(type_list) == 1:
                images, references = summary.total_images, summary.reference.total
    except AppError:
        type_list, images, references = [], None, 0  # a damaged file leaves the counts empty; the row opens
    return ProjectCardOut(
        **project_out(project).model_dump(), type_list=type_list, images=images, references=references
    )


@router.get("/project-cards")
def list_project_cards(projects: ProjectsDep, labels: LabelsDep) -> ProjectCardListOut:
    """List the projects with their types and counts; a damaged folder is reported apart.

    Args:
        projects: the project store.
        labels: the label store.

    Returns:
        The readable projects with their types, images and reference images, and the damaged folders.
    """
    listing = projects.scan()
    return ProjectCardListOut(
        projects=[project_card(project, labels) for project in listing.projects],
        damaged=[DamagedOut(id=item.id, code=item.code, file=item.file) for item in listing.damaged],
    )
