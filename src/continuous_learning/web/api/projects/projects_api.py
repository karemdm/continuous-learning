"""Routes of the API: health, projects and the classes of an annotation type.

Routers only validate and call the domain.

The classes belong to an annotation type: ``/api/projects/{id}/types/{annotation_type}/classes...``.
"""

from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response, status
from pydantic import BaseModel, ConfigDict, model_validator

from continuous_learning import __version__
from continuous_learning.core.errors import texts
from continuous_learning.core.logs import log_file
from continuous_learning.core.workspace import workspace_key
from continuous_learning.ml.core import purge
from continuous_learning.ml.learning.project_templates import create_from, source_of
from continuous_learning.projects.project_models import (
    CLASS_DESCRIPTION_MAX,
    CLASSIFICATION,
    INSTRUCTIONS_MAX,
    Project,
    ProjectClass,
    clean_text,
    require_type,
)
from continuous_learning.web.api.deps import (
    ClassesDep,
    FamiliesDep,
    ImagesDep,
    ProjectsDep,
    SchedulerDep,
    TemplatesDep,
)
from continuous_learning.web.errors import request_language

router = APIRouter(prefix="/api")

TYPE_PATH = "/projects/{project_id}/types/{annotation_type}"


class Strict(BaseModel):
    """Base of the JSON request bodies: an unknown field or a value of the wrong type is refused.

    The answer is 422 ``invalid_request``: ``true`` or ``"5"`` is not a number, ``1`` or ``"yes"`` is not a
    yes or no, a number is not a text.
    """

    model_config = ConfigDict(extra="forbid", strict=True)


class HealthOut(BaseModel):
    """Answer of ``GET /api/health``: ``log_file`` is the log of the server, null before it writes one.

    ``workspace`` is the key of the data folder the server works on, so a command can tell whether it is its
    own without the path being shown.
    """

    status: str
    version: str
    log_file: str | None = None
    workspace: str | None = None


class ClassOut(BaseModel):
    """A class of an annotation type of a project."""

    id: str
    name: str
    color: str
    type: str
    reserved: bool = False
    description: str = ""


class ClassListOut(BaseModel):
    """Answer of ``GET .../types/{type}/classes``: the classes in display order."""

    classes: list[ClassOut]


class ProjectOut(BaseModel):
    """A project with its annotation type ids (``GET /api/projects/{id}/types`` gives their classes)."""

    id: str
    name: str
    description: str
    types: list[str]
    created: str
    updated: str
    instructions: str = ""
    multi_label: bool = False


class DamagedOut(BaseModel):
    """A folder of the workspace that is not a readable project, and the file that cannot be read."""

    id: str
    code: str
    file: str


class ProjectListOut(BaseModel):
    """Answer of ``GET /api/projects``: the good projects and, apart, the damaged folders."""

    projects: list[ProjectOut]
    damaged: list[DamagedOut]


class ProjectCreate(Strict):
    """Body of ``POST /api/projects``: ``types`` lists the annotation types (none: classification).

    ``template`` (a saved template id) or ``classes_from`` (a project id) start the project with their types
    and classes instead; ``template`` also brings the type settings. ``multi_label`` lets an image of the
    classification type have several classes (with ``types`` only).
    """

    name: str
    description: str = ""
    types: list[str] | None = None
    multi_label: bool = False
    template: str | None = None
    classes_from: str | None = None

    @model_validator(mode="after")
    def one_source(self) -> "ProjectCreate":
        """Refuse a body that names a template and another project at once, or a template with ``types``.

        Returns:
            The body.

        Raises:
            ValueError: if more than one way to choose the types and the classes is given, or ``multi_label``
                comes with a template or a project.
        """
        if sum(item is not None for item in (self.template, self.classes_from, self.types)) > 1:
            raise ValueError("types, template and classes_from exclude one another")
        if self.multi_label and (self.template is not None or self.classes_from is not None):
            raise ValueError("multi_label goes with types: a template or a project brings its own")
        return self

    def chosen_types(self) -> list[str]:
        """Give the annotation types asked for.

        Returns:
            ``types``, or ``["classification"]`` when the body names none.
        """
        return [CLASSIFICATION] if self.types is None else self.types


class ProjectPatch(Strict):
    """Body of ``PATCH /api/projects/{id}``: omitted fields stay."""

    name: str | None = None
    description: str | None = None
    instructions: str | None = None


class ClassCreate(Strict):
    """Body of ``POST /api/projects/{id}/types/{type}/classes``; no colour takes the next palette colour."""

    name: str
    color: str | None = None


class ClassPatch(Strict):
    """Body of ``PATCH /api/projects/{id}/types/{type}/classes/{class_id}``: omitted fields stay."""

    name: str | None = None
    color: str | None = None
    description: str | None = None


class ClassOrder(Strict):
    """Body of ``PUT /api/projects/{id}/types/{type}/classes/order``: every class id once, in order."""

    order: list[str]


class ClassNames(Strict):
    """Body of ``PUT /api/projects/{id}/types/{type}/classes/names``: the new name of each class by id."""

    names: dict[str, str]


def class_out(item: ProjectClass) -> ClassOut:
    """Turn a class of the domain into its JSON shape.

    Args:
        item: the class.

    Returns:
        The response model.
    """
    return ClassOut(
        id=item.id,
        name=item.name,
        color=item.color,
        type=item.annotation_type,
        reserved=item.reserved,
        description=item.description,
    )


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
        created=project.created,
        updated=project.updated,
        instructions=project.instructions,
        multi_label=project.multi_label,
    )


@router.get("/health")
def health(request: Request) -> HealthOut:
    """Tell that the server is up, and where its log is.

    Args:
        request: the request.

    Returns:
        The status, the version, the log file (null when there is none yet) and the key of the data folder.
    """
    workspace = request.app.state.settings.workspace
    path = log_file(workspace)
    return HealthOut(
        status="ok",
        version=__version__,
        log_file=str(path) if path.is_file() else None,
        workspace=workspace_key(workspace),
    )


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
        damaged=[DamagedOut(id=item.id, code=item.code, file=item.file) for item in listing.damaged],
    )


def defect_name_for(request: Request) -> str:
    """Give the name of the first defect class of an anomaly type in the language of the request.

    Args:
        request: the request; its ``Accept-Language`` picks the language.

    Returns:
        ``Defect`` in English, ``Defeito`` in Portuguese (``ui.class.default_defect``).
    """
    return texts(request_language(request))["ui.class.default_defect"]


@router.post("/projects", status_code=status.HTTP_201_CREATED)
def create_project(
    body: ProjectCreate, projects: ProjectsDep, templates: TemplatesDep, request: Request
) -> ProjectOut:
    """Create a project, empty or from a template or the classes of another project.

    Args:
        body: name, description and the annotation types (or the template or the project to start from).
        projects: the project store.
        templates: the template store.
        request: the request (its language names the first defect class of an anomaly type).

    Returns:
        The new project; 404 ``template_not_found`` or ``project_not_found`` for a source that is gone,
        422 ``multi_label_needs_classification`` for ``multi_label`` without the classification type.
    """
    source = source_of(templates, projects, body.template, body.classes_from)
    if source is not None:
        return project_out(create_from(projects, source, body.name, body.description))
    created = projects.create(
        body.name,
        body.description,
        types=body.chosen_types(),
        defect_name=defect_name_for(request),
        multi_label=body.multi_label,
    )
    return project_out(created)


@router.get("/projects/{project_id}")
def get_project(project_id: str, projects: ProjectsDep) -> ProjectOut:
    """Read a project.

    Args:
        project_id: the project id.
        projects: the project store.

    Returns:
        The project.
    """
    return project_out(projects.with_data_changes(projects.get(project_id)))


@router.patch("/projects/{project_id}")
def patch_project(project_id: str, body: ProjectPatch, projects: ProjectsDep) -> ProjectOut:
    """Change the name, the description and/or the labeling instructions of a project.

    Args:
        project_id: the project id.
        body: the new values.
        projects: the project store.

    Returns:
        The updated project; 422 ``text_too_long`` for instructions over ``INSTRUCTIONS_MAX`` characters,
        ``hidden_character`` for a hidden character in them.
    """
    if body.instructions is not None:
        clean_text(body.instructions, INSTRUCTIONS_MAX)  # refused before the name or description is written
    project = projects.edit(project_id, body.name, body.description)
    if body.instructions is not None:
        project = projects.instruct(project_id, body.instructions)
    return project_out(project)


@router.delete("/projects/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: str,
    request: Request,
    scheduler: SchedulerDep,
    images: ImagesDep,
    families: FamiliesDep,
    purge_caches: Annotated[bool, Query(alias="purge")] = False,
) -> Response:
    """Delete a project: its folder goes to the workspace trash, or is removed for good with ``?purge=true``.

    A purge also clears the embeddings and the thumbnails of the project and the weights no remaining version
    uses (``ml/core/purge.py``); it is refused while a job runs.

    Args:
        project_id: the project id.
        request: the request.
        scheduler: the job queue.
        images: the image store.
        families: the family catalogue.
        purge_caches: remove the project for good, with its caches and the weights nothing uses.

    Returns:
        An empty 204 response; 404 ``project_not_found``, 409 ``project_busy``, ``cache_busy`` or
        ``write_failed`` (another program keeps a file of the project open).
    """
    root: Path = request.app.state.workspace.root
    purge.delete_project(scheduler, root, images, families, project_id, purge_caches)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get(TYPE_PATH + "/classes")
def list_type_classes(project_id: str, annotation_type: str, projects: ProjectsDep) -> ClassListOut:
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
    return ClassListOut(classes=[class_out(item) for item in project.classes_of(annotation_type)])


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


@router.put(TYPE_PATH + "/classes/names")
def rename_type_classes(
    project_id: str, annotation_type: str, body: ClassNames, classes: ClassesDep
) -> list[ClassOut]:
    """Rename several classes of an annotation type in one write (names may be swapped).

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        body: the new name of each class to rename, by class id.
        classes: the class store.

    Returns:
        The classes of the annotation type after the change; 409 ``name_taken`` when two would share a name.
    """
    return [
        class_out(item)
        for item in classes.rename_many(project_id, body.names, annotation_type=annotation_type)
    ]


@router.patch(TYPE_PATH + "/classes/{class_id}")
def patch_type_class(
    project_id: str, annotation_type: str, class_id: str, body: ClassPatch, classes: ClassesDep
) -> ClassOut:
    """Change the name, the colour and/or the description of a class of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type id.
        class_id: the class id.
        body: the new values.
        classes: the class store.

    Returns:
        The updated class; 422 ``text_too_long`` for a description over ``CLASS_DESCRIPTION_MAX`` characters,
        ``hidden_character`` for a hidden character in it.
    """
    if body.description is not None:
        clean_text(body.description, CLASS_DESCRIPTION_MAX)  # refused before the name or colour is written
    item = classes.edit(project_id, class_id, body.name, body.color, annotation_type=annotation_type)
    if body.description is not None:
        item = classes.describe(project_id, class_id, body.description, annotation_type=annotation_type)
    return class_out(item)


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
