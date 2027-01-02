"""Routes of the views: filters of the Data page saved with a name, listed, renamed and deleted.

A view only helps to find images again; it never changes what a model learns or measures, so these routes are
allowed while a job uses the project. See ``data/media/saved_views.py``.
"""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel, Field

from continuous_learning.data.media.saved_views import View, add_view, list_views, remove_view, rename_view
from continuous_learning.web.api.deps import ProjectsDep
from continuous_learning.web.api.schemas import Strict

router = APIRouter(prefix="/api")

TEXT_MAX = 200  # what a body may carry; the name itself is checked by ``view_name`` (60 characters)
CLASSES_MAX = 200
TAGS_MAX = 20  # as many as the tag filter of the images list takes

Kind = Literal["all", "unlabeled", "labeled", "class", "reference", "level", "to_label", "review", "status"]
Level = Literal["likely", "uncertain", "dont_know", "check"]


class ViewMarks(Strict):
    """The marks a view filters by.

    Only the flagged images, the checked (true) or not checked (false) ones, and only the images with a
    geometry issue or an open note.
    """

    flagged: bool = False
    checked: bool | None = None
    issues: bool = False
    notes: bool = False


class ViewFilter(Strict):
    """What a view filters the list of images by, as the Data page keeps it (no marks in an older view)."""

    kind: Kind = "all"
    class_ids: list[str] = Field(default_factory=list, max_length=CLASSES_MAX)
    level: Level | None = None
    include_reference: bool = False
    tags: list[str] = Field(default_factory=list, max_length=TAGS_MAX)
    tag_mode: Literal["any", "all"] = "any"
    search: str = Field(default="", max_length=TEXT_MAX)
    marks: ViewMarks = Field(default_factory=ViewMarks)


class ViewOut(BaseModel):
    """A view."""

    id: str
    name: str
    filter: ViewFilter


class ViewsOut(BaseModel):
    """The views of a project, in the order they were saved."""

    views: list[ViewOut]


class ViewIn(Strict):
    """Body of ``POST .../views``: the name and the filter."""

    name: str = Field(max_length=TEXT_MAX)
    filter: ViewFilter


class ViewRenameIn(Strict):
    """Body of ``PATCH .../views/{id}``: a new name, new filters, or both (what is not given stays)."""

    name: str | None = Field(None, max_length=TEXT_MAX)
    filter: ViewFilter | None = None


def view_out(view: View) -> ViewOut:
    """Give a view as the routes answer it; a filter saved in an older shape keeps what still fits.

    Args:
        view: the view.

    Returns:
        The view.
    """
    known = {key: value for key, value in view.filter.items() if key in ViewFilter.model_fields}
    try:
        found = ViewFilter.model_validate(known)
    except ValueError:
        found = ViewFilter()
    return ViewOut(id=view.id, name=view.name, filter=found)


@router.get("/projects/{project_id}/views")
def get_views(project_id: str, projects: ProjectsDep) -> ViewsOut:
    """List the views of a project.

    Args:
        project_id: the project id.
        projects: the projects of the workspace.

    Returns:
        The views; 404 ``project_not_found``.
    """
    return ViewsOut(views=[view_out(view) for view in list_views(projects, project_id)])


@router.post("/projects/{project_id}/views", status_code=201)
def save_view(project_id: str, body: ViewIn, projects: ProjectsDep) -> ViewOut:
    """Save a filter as a view.

    Args:
        project_id: the project id.
        body: the name and the filter.
        projects: the projects of the workspace.

    Returns:
        The view; 409 ``view_name_taken``; 422 ``view_name_empty``, ``view_name_too_long`` or
        ``hidden_character``.
    """
    return view_out(add_view(projects, project_id, body.name, body.filter.model_dump()))


@router.patch("/projects/{project_id}/views/{view_id}")
def rename(project_id: str, view_id: str, body: ViewRenameIn, projects: ProjectsDep) -> ViewOut:
    """Rename a view, or give it new filters (the values that no longer exist left it).

    Args:
        project_id: the project id.
        view_id: the view.
        body: the new name, the new filters, or both.
        projects: the projects of the workspace.

    Returns:
        The view; 404 ``view_not_found``; 409 ``view_name_taken``; 422 ``view_name_empty``,
        ``view_name_too_long`` or ``hidden_character``.
    """
    kept = body.filter.model_dump() if body.filter is not None else None
    return view_out(rename_view(projects, project_id, view_id, body.name, kept))


@router.delete("/projects/{project_id}/views/{view_id}")
def delete_view(project_id: str, view_id: str, projects: ProjectsDep) -> ViewOut:
    """Delete a view (images and tags are never touched).

    Args:
        project_id: the project id.
        view_id: the view.
        projects: the projects of the workspace.

    Returns:
        The view deleted; 404 ``view_not_found``.
    """
    return view_out(remove_view(projects, project_id, view_id))
