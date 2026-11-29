"""Routes of the API: health, projects and classes. Routers only validate and call the domain."""

from typing import Annotated

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel, ConfigDict

from continuous_learning import __version__
from continuous_learning.classes import Classes
from continuous_learning.projects import Project, ProjectClass, Projects

router = APIRouter(prefix="/api")


class Strict(BaseModel):
    """Base of the request bodies: unknown fields are refused (``invalid_request``)."""

    model_config = ConfigDict(extra="forbid")


class HealthOut(BaseModel):
    """Answer of ``GET /api/health``."""

    status: str
    version: str


class ClassOut(BaseModel):
    """A class of a project."""

    id: str
    name: str
    color: str


class ProjectOut(BaseModel):
    """A project with its classes in display order."""

    id: str
    name: str
    description: str
    tasks: list[str]
    created: str
    updated: str
    classes: list[ClassOut]


class DamagedOut(BaseModel):
    """A folder of the workspace that is not a readable project."""

    id: str
    code: str


class ProjectListOut(BaseModel):
    """Answer of ``GET /api/projects``: the good projects and, apart, the damaged folders."""

    projects: list[ProjectOut]
    damaged: list[DamagedOut]


class ProjectCreate(Strict):
    """Body of ``POST /api/projects``."""

    name: str
    description: str = ""
    task: str = "classification"


class ProjectPatch(Strict):
    """Body of ``PATCH /api/projects/{id}``; omitted fields stay as they are."""

    name: str | None = None
    description: str | None = None


class ClassCreate(Strict):
    """Body of ``POST /api/projects/{id}/classes``; no colour takes the next palette colour."""

    name: str
    color: str | None = None


class ClassPatch(Strict):
    """Body of ``PATCH /api/projects/{id}/classes/{class_id}``; omitted fields stay as they are."""

    name: str | None = None
    color: str | None = None


class ClassOrder(Strict):
    """Body of ``PUT /api/projects/{id}/classes/order``: every class id once, in the new order."""

    order: list[str]


def get_projects(request: Request) -> Projects:
    """Give the projects of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Projects`` kept in the application state.
    """
    projects: Projects = request.app.state.projects
    return projects


def get_classes(request: Request) -> Classes:
    """Give the classes of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Classes`` kept in the application state.
    """
    classes: Classes = request.app.state.classes
    return classes


ProjectsDep = Annotated[Projects, Depends(get_projects)]
ClassesDep = Annotated[Classes, Depends(get_classes)]


def class_out(item: ProjectClass) -> ClassOut:
    """Turn a class of the domain into its JSON shape.

    Args:
        item: the class.

    Returns:
        The response model.
    """
    return ClassOut(id=item.id, name=item.name, color=item.color)


def project_out(project: Project) -> ProjectOut:
    """Turn a project of the domain into its JSON shape.

    Args:
        project: the project.

    Returns:
        The response model.
    """
    return ProjectOut(
        id=project.id,
        name=project.name,
        description=project.description,
        tasks=list(project.types),
        created=project.created,
        updated=project.updated,
        classes=[class_out(item) for item in project.classes],
    )


@router.get("/health")
def health() -> HealthOut:
    """Tell that the server is up.

    Returns:
        The status and the version.
    """
    return HealthOut(status="ok", version=__version__)


@router.get("/projects")
def list_projects(projects: ProjectsDep) -> ProjectListOut:
    """List the projects; a damaged folder is reported apart instead of breaking the list.

    Args:
        projects: the project store.

    Returns:
        The readable projects and the damaged folders.
    """
    listing = projects.scan()
    return ProjectListOut(
        projects=[project_out(project) for project in listing.projects],
        damaged=[DamagedOut(id=item.id, code=item.code) for item in listing.damaged],
    )


@router.post("/projects", status_code=status.HTTP_201_CREATED)
def create_project(body: ProjectCreate, projects: ProjectsDep) -> ProjectOut:
    """Create a project.

    Args:
        body: name, description and task.
        projects: the project store.

    Returns:
        The new project.
    """
    return project_out(projects.create(body.name, body.description, body.task))


@router.get("/projects/{project_id}")
def get_project(project_id: str, projects: ProjectsDep) -> ProjectOut:
    """Read a project.

    Args:
        project_id: the project id.
        projects: the project store.

    Returns:
        The project.
    """
    return project_out(projects.get(project_id))


@router.patch("/projects/{project_id}")
def patch_project(project_id: str, body: ProjectPatch, projects: ProjectsDep) -> ProjectOut:
    """Change the name and/or the description of a project.

    Args:
        project_id: the project id.
        body: the new values.
        projects: the project store.

    Returns:
        The updated project.
    """
    return project_out(projects.edit(project_id, body.name, body.description))


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(project_id: str, projects: ProjectsDep) -> Response:
    """Delete a project (its folder goes to the workspace trash).

    Args:
        project_id: the project id.
        projects: the project store.

    Returns:
        An empty 204 response.
    """
    projects.delete(project_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/projects/{project_id}/classes")
def list_classes(project_id: str, projects: ProjectsDep) -> list[ClassOut]:
    """List the classes of a project in display order.

    Args:
        project_id: the project id.
        projects: the project store.

    Returns:
        The classes.
    """
    return [class_out(item) for item in projects.get(project_id).classes]


@router.post("/projects/{project_id}/classes", status_code=status.HTTP_201_CREATED)
def create_class(project_id: str, body: ClassCreate, classes: ClassesDep) -> ClassOut:
    """Add a class at the end of the list.

    Args:
        project_id: the project id.
        body: the name and optional colour.
        classes: the class store.

    Returns:
        The new class.
    """
    return class_out(classes.add(project_id, body.name, body.color))


@router.put("/projects/{project_id}/classes/order")
def reorder_classes(project_id: str, body: ClassOrder, classes: ClassesDep) -> list[ClassOut]:
    """Set the display order of the classes.

    Args:
        project_id: the project id.
        body: every class id once, in the new order.
        classes: the class store.

    Returns:
        The classes in the new order.
    """
    return [class_out(item) for item in classes.reorder(project_id, body.order)]


@router.patch("/projects/{project_id}/classes/{class_id}")
def patch_class(project_id: str, class_id: str, body: ClassPatch, classes: ClassesDep) -> ClassOut:
    """Change the name and/or the colour of a class.

    Args:
        project_id: the project id.
        class_id: the class id.
        body: the new values.
        classes: the class store.

    Returns:
        The updated class.
    """
    return class_out(classes.edit(project_id, class_id, body.name, body.color))


@router.delete("/projects/{project_id}/classes/{class_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_class(project_id: str, class_id: str, classes: ClassesDep) -> Response:
    """Delete a class that has no labels.

    Args:
        project_id: the project id.
        class_id: the class id.
        classes: the class store.

    Returns:
        An empty 204 response.
    """
    classes.delete(project_id, class_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
