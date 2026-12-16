"""Route of the Projects page: every project with what its row or tile shows, in one answer.

``GET /api/project-cards`` gives the list of ``GET /api/projects`` and, for each project, its annotation types
(as ``GET .../types`` gives them), the images of the project and the images of its first type kept to measure
(the reference labels). The page needs nothing else, so it reads the whole list in one request.
"""

from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.core.errors import AppError
from continuous_learning.projects.project_models import Project
from continuous_learning.web.api.deps import LabelsDep, ProjectsDep, TypesDep
from continuous_learning.web.api.projects.projects_api import DamagedOut, ProjectOut, project_out
from continuous_learning.web.api.projects.types_api import TypeOut, type_out

router = APIRouter(prefix="/api")


class ProjectCardOut(ProjectOut):
    """A project with its types and the counts of its first type.

    ``type_list`` is empty and ``images`` null when they cannot be read; the list still shows the project.
    """

    type_list: list[TypeOut]
    images: int | None
    references: int


class ProjectCardListOut(BaseModel):
    """Answer of ``GET /api/project-cards``: the good projects with their counts and the damaged folders."""

    projects: list[ProjectCardOut]
    damaged: list[DamagedOut]


def project_card(project: Project, types: TypesDep, labels: LabelsDep) -> ProjectCardOut:
    """Read what the Projects page shows of one project.

    Args:
        project: the project.
        types: the annotation type store.
        labels: the label store.

    Returns:
        The project with its types, its images and the reference images of its first type.
    """
    type_list: list[TypeOut] = []
    images: int | None = None
    references = 0
    try:
        type_list = [type_out(info) for info in types.list_types(project.id)]
        if type_list:
            summary = labels.summary(project.id, annotation_type=type_list[0].id)
            images, references = summary.total_images, summary.reference.total
    except AppError:
        pass  # a damaged file leaves the counts empty; the row still opens the project
    return ProjectCardOut(
        **project_out(project).model_dump(), type_list=type_list, images=images, references=references
    )


@router.get("/project-cards")
def list_project_cards(projects: ProjectsDep, types: TypesDep, labels: LabelsDep) -> ProjectCardListOut:
    """List the projects with their types and counts; a damaged folder is reported apart.

    Args:
        projects: the project store.
        types: the annotation type store.
        labels: the label store.

    Returns:
        The readable projects with their types, images and reference images, and the damaged folders.
    """
    listing = projects.scan()
    return ProjectCardListOut(
        projects=[project_card(project, types, labels) for project in listing.projects],
        damaged=[DamagedOut(id=item.id, code=item.code, file=item.file) for item in listing.damaged],
    )
