"""Routes of the API: health, projects and the classes of an annotation type.

Routers only validate and call the domain.

The classes belong to an annotation type: ``/api/projects/{id}/types/{annotation_type}/classes...``. The
routes without the annotation type (``/api/projects/{id}/classes...``) are deprecated aliases of the
``classification`` annotation type, kept while the interface moves to the annotation type routes.
"""

from typing import Annotated, Self

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import BaseModel, ConfigDict, model_validator

from continuous_learning import __version__
from continuous_learning.classes import Classes
from continuous_learning.projects import CLASSIFICATION, Project, ProjectClass, Projects, require_type
from continuous_learning.tasks import Tasks

router = APIRouter(prefix="/api")

TYPE_PATH = "/projects/{project_id}/types/{annotation_type}"


class Strict(BaseModel):
    """Base of the request bodies: unknown fields are refused (``invalid_request``)."""

    model_config = ConfigDict(extra="forbid")


class HealthOut(BaseModel):
    """Answer of ``GET /api/health``."""

    status: str
    version: str


class ClassOut(BaseModel):
    """A class of an annotation type of a project."""

    id: str
    name: str
    color: str
    type: str


class ProjectOut(BaseModel):
    """A project with its annotation type ids.

    Deprecated fields, kept while the interface moves to the type routes: ``tasks`` repeats ``types`` (the
    name the first versions used) and ``classes`` are the classes of ``classification`` (``GET
    /api/projects/{id}/types`` gives the classes of every annotation type).
    """

    id: str
    name: str
    description: str
    types: list[str]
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
    """Body of ``POST /api/projects``: ``types`` (one or more), or ``task`` (deprecated); not both."""

    name: str
    description: str = ""
    task: str | None = None
    types: list[str] | None = None

    @model_validator(mode="after")
    def one_way_to_say_the_types(self) -> Self:
        """Refuse a body that gives both ``task`` and ``types``.

        Returns:
            The body.

        Raises:
            ValueError: if both are given (answered as ``invalid_request``).
        """
        if self.task is not None and self.types is not None:
            raise ValueError("give types or task, not both")
        return self

    def chosen_types(self) -> list[str]:
        """Give the annotation types asked for.

        Returns:
            ``types``, or ``[task]``, or ``["classification"]`` when the body names none.
        """
        if self.types is not None:
            return self.types
        return [CLASSIFICATION if self.task is None else self.task]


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


def get_tasks(request: Request) -> Tasks:
    """Give the tasks of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Tasks`` kept in the application state.
    """
    tasks: Tasks = request.app.state.tasks
    return tasks


ProjectsDep = Annotated[Projects, Depends(get_projects)]
ClassesDep = Annotated[Classes, Depends(get_classes)]
TasksDep = Annotated[Tasks, Depends(get_tasks)]


def class_out(item: ProjectClass) -> ClassOut:
    """Turn a class of the domain into its JSON shape.

    Args:
        item: the class.

    Returns:
        The response model.
    """
    return ClassOut(id=item.id, name=item.name, color=item.color, type=item.annotation_type)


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
        types=list(project.types),
        tasks=list(project.types),
        created=project.created,
        updated=project.updated,
        classes=[class_out(item) for item in project.classes_of(CLASSIFICATION)],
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
        body: name, description and the annotation types.
        projects: the project store.

    Returns:
        The new project.
    """
    return project_out(projects.create(body.name, body.description, types=body.chosen_types()))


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


@router.get(TYPE_PATH + "/classes")
def list_type_classes(project_id: str, annotation_type: str, projects: ProjectsDep) -> list[ClassOut]:
    """List the classes of an annotation type in display order.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        projects: the project store.

    Returns:
        The classes; 404 ``type_not_found`` when the project does not have the annotation type.
    """
    project = projects.get(project_id)
    require_type(project, annotation_type)
    return [class_out(item) for item in project.classes_of(annotation_type)]


@router.post(TYPE_PATH + "/classes", status_code=status.HTTP_201_CREATED)
def create_type_class(
    project_id: str, annotation_type: str, body: ClassCreate, classes: ClassesDep
) -> ClassOut:
    """Add a class at the end of the classes of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: the name and optional colour.
        classes: the class store.

    Returns:
        The new class.
    """
    return class_out(classes.add(project_id, body.name, body.color, annotation_type=annotation_type))


@router.put(TYPE_PATH + "/classes/order")
def reorder_type_classes(
    project_id: str, annotation_type: str, body: ClassOrder, classes: ClassesDep
) -> list[ClassOut]:
    """Set the display order of the classes of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: every class id of the annotation type once, in the new order.
        classes: the class store.

    Returns:
        The classes of the annotation type in the new order.
    """
    return [
        class_out(item) for item in classes.reorder(project_id, body.order, annotation_type=annotation_type)
    ]


@router.patch(TYPE_PATH + "/classes/{class_id}")
def patch_type_class(
    project_id: str, annotation_type: str, class_id: str, body: ClassPatch, classes: ClassesDep
) -> ClassOut:
    """Change the name and/or the colour of a class of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        class_id: the class id.
        body: the new values.
        classes: the class store.

    Returns:
        The updated class.
    """
    return class_out(
        classes.edit(project_id, class_id, body.name, body.color, annotation_type=annotation_type)
    )


@router.delete(TYPE_PATH + "/classes/{class_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_type_class(project_id: str, annotation_type: str, class_id: str, classes: ClassesDep) -> Response:
    """Delete a class of an annotation type that has no labels.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        class_id: the class id.
        classes: the class store.

    Returns:
        An empty 204 response; 409 ``class_in_use`` when the class has labels.
    """
    classes.delete(project_id, class_id, annotation_type=annotation_type)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/projects/{project_id}/classes", deprecated=True)
def list_classes(project_id: str, projects: ProjectsDep) -> list[ClassOut]:
    """List the classes of the classification type (deprecated alias of the type route).

    Args:
        project_id: the project id.
        projects: the project store.

    Returns:
        The classes.
    """
    return list_type_classes(project_id, CLASSIFICATION, projects)


@router.post("/projects/{project_id}/classes", status_code=status.HTTP_201_CREATED, deprecated=True)
def create_class(project_id: str, body: ClassCreate, classes: ClassesDep) -> ClassOut:
    """Add a class to the classification type (deprecated alias of the type route).

    Args:
        project_id: the project id.
        body: the name and optional colour.
        classes: the class store.

    Returns:
        The new class.
    """
    return create_type_class(project_id, CLASSIFICATION, body, classes)


@router.put("/projects/{project_id}/classes/order", deprecated=True)
def reorder_classes(project_id: str, body: ClassOrder, classes: ClassesDep) -> list[ClassOut]:
    """Set the display order of the classes of the classification type (deprecated alias).

    Args:
        project_id: the project id.
        body: every class id once, in the new order.
        classes: the class store.

    Returns:
        The classes in the new order.
    """
    return reorder_type_classes(project_id, CLASSIFICATION, body, classes)


@router.patch("/projects/{project_id}/classes/{class_id}", deprecated=True)
def patch_class(project_id: str, class_id: str, body: ClassPatch, classes: ClassesDep) -> ClassOut:
    """Change a class of the classification type (deprecated alias of the type route).

    Args:
        project_id: the project id.
        class_id: the class id.
        body: the new values.
        classes: the class store.

    Returns:
        The updated class.
    """
    return patch_type_class(project_id, CLASSIFICATION, class_id, body, classes)


@router.delete(
    "/projects/{project_id}/classes/{class_id}", status_code=status.HTTP_204_NO_CONTENT, deprecated=True
)
def delete_class(project_id: str, class_id: str, classes: ClassesDep) -> Response:
    """Delete a class of the classification type (deprecated alias of the type route).

    Args:
        project_id: the project id.
        class_id: the class id.
        classes: the class store.

    Returns:
        An empty 204 response.
    """
    return delete_type_class(project_id, CLASSIFICATION, class_id, classes)
