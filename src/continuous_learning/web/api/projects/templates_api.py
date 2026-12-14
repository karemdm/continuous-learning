"""Routes of the project templates: list, save from a project, delete, and the draft of a project.

``GET /api/templates`` lists the saved templates with their classes. ``POST /api/templates`` saves the
classes, the annotation types and the type settings of a project (never its images or labels). ``DELETE
/api/templates/{id}`` removes the file; projects made from it stay as they are. ``GET
/api/projects/{id}/template-draft`` shows what saving that project would keep (it is also what "Another
project's classes" previews). A project is made from a template or from another project's classes with
``template`` or ``classes_from`` in ``POST /api/projects``.
"""

from fastapi import APIRouter, Response, status
from pydantic import BaseModel

from continuous_learning.core.storage import JsonObject
from continuous_learning.projects.templates import Template, TemplateClass, draft_of
from continuous_learning.web.api.deps import ProjectsDep, TemplatesDep
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.projects.template_support import settings_of

router = APIRouter(prefix="/api")


class TemplateClassOut(BaseModel):
    """A class of a template."""

    name: str
    color: str
    type: str


class TemplateOut(BaseModel):
    """A template (a draft has an empty ``id``)."""

    id: str
    name: str
    description: str
    types: list[str]
    classes: list[TemplateClassOut]
    settings: JsonObject
    created: str


class TemplateListOut(BaseModel):
    """Answer of ``GET /api/templates``."""

    templates: list[TemplateOut]


class TemplateCreate(Strict):
    """Body of ``POST /api/templates``: the project to take it from and the name of the template."""

    project_id: str
    name: str
    description: str = ""


def class_out(item: TemplateClass) -> TemplateClassOut:
    """Turn a class of a template into its JSON shape.

    Args:
        item: the class.

    Returns:
        The response model.
    """
    return TemplateClassOut(name=item.name, color=item.color, type=item.annotation_type)


def template_out(template: Template) -> TemplateOut:
    """Turn a template into its JSON shape.

    Args:
        template: the template.

    Returns:
        The response model.
    """
    return TemplateOut(
        id=template.id,
        name=template.name,
        description=template.description,
        types=list(template.types),
        classes=[class_out(item) for item in template.classes],
        settings=template.settings,
        created=template.created,
    )


@router.get("/templates")
def list_templates(templates: TemplatesDep) -> TemplateListOut:
    """List the saved templates.

    Args:
        templates: the template store.

    Returns:
        The templates by name.
    """
    return TemplateListOut(templates=[template_out(item) for item in templates.list_templates()])


@router.post("/templates", status_code=status.HTTP_201_CREATED)
def create_template(body: TemplateCreate, templates: TemplatesDep, projects: ProjectsDep) -> TemplateOut:
    """Save a project as a template.

    Args:
        body: the project, the name and an optional description.
        templates: the template store.
        projects: the project store.

    Returns:
        The new template (201); 404 ``project_not_found``, 409 ``template_name_taken``.
    """
    project = projects.get(body.project_id)
    settings = settings_of(projects.path_of(project.id), project)
    return template_out(templates.save(body.name, body.description, project, settings))


@router.delete("/templates/{template_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_template(template_id: str, templates: TemplatesDep) -> Response:
    """Delete a template.

    Args:
        template_id: the template id.
        templates: the template store.

    Returns:
        An empty 204 response; 404 ``template_not_found``.
    """
    templates.delete(template_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/projects/{project_id}/template-draft")
def get_template_draft(project_id: str, projects: ProjectsDep) -> TemplateOut:
    """Show what a template taken from a project would keep.

    Args:
        project_id: the project id.
        projects: the project store.

    Returns:
        The draft (no id, the name of the project).
    """
    project = projects.get(project_id)
    return template_out(draft_of(project, settings_of(projects.path_of(project.id), project)))
