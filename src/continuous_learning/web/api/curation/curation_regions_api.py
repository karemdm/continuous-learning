"""Routes of the regions of the similarity map: save, list, change, delete and put back.

A region is a named selection that remembers its images and where it was drawn (``ml/curation/regions.py``).
``GET .../curation/regions`` gives each region with the images it still holds (an image deleted for good is
left out), how many of them are active, and whether it was drawn on the layout of the map now (``fresh``).
``POST`` saves one from ids or a cluster of the map, with an outline drawn in the browser (or none, for a hull
made later); ``PATCH`` renames, recolours or reshapes it (a new outline comes with the images it holds now);
``DELETE`` removes only the region and gives it back so the screen can offer to undo; ``POST .../restore``
puts it back with its id. ``PUT .../regions/selection`` keeps a selection opened in the Images tab that is too
long for the address, in place of the one before; the list gives it apart (``selection``), and ``PATCH`` and
``DELETE`` do not reach it (404). No route touches an image or a tag. Each change of the regions file holds
the project lock, so requests made at the same time keep each other's regions and ids.
"""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel, ConfigDict, Field

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.curation.map_store import current_layout
from continuous_learning.ml.curation.regions import (
    SELECTION_ID,
    change_region,
    keep_selection,
    new_region,
    put_back,
    read_regions,
    remove_region,
)
from continuous_learning.ml.curation.selection import selected_ids
from continuous_learning.projects.project_models import default_type
from continuous_learning.web.api.deps import ImagesDep, TasksDep
from continuous_learning.web.api.projects.projects_api import Strict

router = APIRouter(prefix="/api")


class RegionIn(Strict):
    """Body of ``POST .../curation/regions``: what it holds (ids or a cluster), its outline and its look.

    A region keeps its images whole, so ``ids`` has no count limit of its own (the body limit holds it).
    """

    ids: list[str] | None = None
    cluster: int | None = Field(default=None, ge=0)
    task: int | None = Field(default=None, ge=1)
    name: str | None = None
    color: str | None = None
    shape: dict[str, Any] | None = None
    layout: str | None = None
    annotation_type: str | None = Field(default=None, alias="type")


class KeptSelectionIn(Strict):
    """Body of ``PUT .../curation/regions/selection``: the images, in the ``task`` scope."""

    ids: list[str]
    task: int | None = Field(default=None, ge=1)
    annotation_type: str | None = Field(default=None, alias="type")


class RegionPatch(Strict):
    """Body of ``PATCH .../curation/regions/{id}``: any of the fields; ``ids`` comes with a new ``shape``."""

    name: str | None = None
    color: str | None = None
    shape: dict[str, Any] | None = None
    ids: list[str] | None = None
    layout: str | None = None
    tag: str | None = None


class RegionOut(BaseModel):
    """A region as the screens read it.

    The keys of the saved region (``name``, ``color``, ``scope``, ``shape``, ``layout``, ``created``,
    ``updated``) are kept as they are in its file, which a person may have edited: only the keys worked out
    here are fixed.
    """

    model_config = ConfigDict(extra="allow")

    id: str
    ids: list[str]
    count: int
    excluded: list[str]
    tag: str | None
    fresh: bool


class MapRegionsOut(BaseModel):
    """Answer of ``GET .../curation/regions``: the layout of the map now, the next number and the regions.

    ``selection`` is the selection kept for the Images tab, or None.
    """

    layout: str | None
    next: int
    regions: list[RegionOut]
    selection: RegionOut | None


class DeletedRegionOut(BaseModel):
    """Answer of ``DELETE .../curation/regions/{id}``: the region as it was kept (``tag`` only once set)."""

    model_config = ConfigDict(extra="allow")

    id: str


def region_out(region: JsonObject, images: ImagesDep, project_id: str, layout: str | None) -> RegionOut:
    """Describe a region as the screen reads it.

    Args:
        region: the saved region.
        images: the image store.
        project_id: the project.
        layout: the layout of the map now.

    Returns:
        The region with only the ``ids`` the project still has (a deleted image drops out), ``count`` (those
        not excluded), ``excluded`` (the ids it holds that are excluded, still listed with their state),
        ``tag`` (the tag made from it, or None) and ``fresh`` (it was drawn on the layout of now).
    """
    listed = images.load(project_id)
    hidden = images.exclusions.excluded_ids(project_id)
    kept = [item for item in region["ids"] if item in listed]
    shown = {
        **region,
        "ids": kept,
        "count": sum(1 for item in kept if item not in hidden),
        "excluded": [item for item in kept if item in hidden],
        "tag": region.get("tag"),
        "fresh": layout is not None and region.get("layout") == layout,
    }
    return RegionOut.model_validate(shown)


@router.get("/projects/{project_id}/curation/regions")
def list_regions(project_id: str, images: ImagesDep) -> MapRegionsOut:
    """Give the regions of a project and the layout of the map now.

    Args:
        project_id: the project id.
        images: the image store.

    Returns:
        ``layout`` (the name of the layout now, or None before the first embed), ``next`` (the number
        the next region takes, for its default name), ``regions`` and ``selection``.
    """
    images.projects.get(project_id)
    layout = current_layout(images, project_id)
    following, saved = read_regions(images.projects.path_of(project_id))
    shown = [region_out(item, images, project_id, layout) for item in saved if item["id"] != SELECTION_ID]
    kept = next((item for item in saved if item["id"] == SELECTION_ID), None)
    selection = None if kept is None else region_out(kept, images, project_id, layout)
    return MapRegionsOut(layout=layout, next=following, regions=shown, selection=selection)


@router.post("/projects/{project_id}/curation/regions", status_code=201)
def save_region(project_id: str, body: RegionIn, images: ImagesDep, tasks: TasksDep) -> RegionOut:
    """Save a region.

    Args:
        project_id: the project id.
        body: the images (``ids`` or a ``cluster``, in the ``task`` scope), the outline and the look.
        images: the image store.
        tasks: the task store.

    Returns:
        The region (201); 422 ``invalid_request`` for a field that is not valid or when ``ids`` and
        ``cluster`` are both or neither given, ``hidden_character`` for a name with a hidden character.
    """
    kind = body.annotation_type or default_type(images.projects.get(project_id))
    ids = selected_ids(images, tasks, project_id, kind, body.ids, body.cluster, body.task)
    folder = images.projects.path_of(project_id)
    with images.projects.lock(project_id):
        region = new_region(folder, body.name, body.color, body.task, body.shape, body.layout, ids)
    return region_out(region, images, project_id, current_layout(images, project_id))


@router.put("/projects/{project_id}/curation/regions/selection")
def keep_opened_selection(
    project_id: str, body: KeptSelectionIn, images: ImagesDep, tasks: TasksDep
) -> RegionOut:
    """Keep a selection to open in Images (``GET .../images?region=selection``), replacing the last one.

    Args:
        project_id: the project id.
        body: the images, in the ``task`` scope.
        images: the image store.
        tasks: the task store.

    Returns:
        The kept selection; 422 ``invalid_request`` for a field that is not valid.
    """
    kind = body.annotation_type or default_type(images.projects.get(project_id))
    ids = selected_ids(images, tasks, project_id, kind, body.ids, None, body.task)
    with images.projects.lock(project_id):
        kept = keep_selection(images.projects.path_of(project_id), body.task, ids)
    return region_out(kept, images, project_id, current_layout(images, project_id))


@router.patch("/projects/{project_id}/curation/regions/{region_id}")
def edit_region(project_id: str, region_id: str, body: RegionPatch, images: ImagesDep) -> RegionOut:
    """Rename, recolour or reshape a region, or keep the name of the tag made from it.

    Args:
        project_id: the project id.
        region_id: the region.
        body: the fields to change.
        images: the image store.

    Returns:
        The region, with only the ``ids`` the project has; 404 ``region_not_found``, 422 ``invalid_request``
        or ``hidden_character``.
    """
    images.projects.get(project_id)
    changes = body.model_dump(exclude_unset=True)
    if changes.get("ids") is not None:
        wanted = set(changes["ids"])
        changes["ids"] = [item for item in images.active(project_id) if item in wanted]
    with images.projects.lock(project_id):
        region = change_region(images.projects.path_of(project_id), region_id, changes)
    return region_out(region, images, project_id, current_layout(images, project_id))


@router.delete("/projects/{project_id}/curation/regions/{region_id}")
def delete_region(project_id: str, region_id: str, images: ImagesDep) -> DeletedRegionOut:
    """Delete a region (an image and a tag are never touched).

    Args:
        project_id: the project id.
        region_id: the region.
        images: the image store.

    Returns:
        The region that was deleted, to put it back with ``.../restore``; 404 ``region_not_found``.
    """
    images.projects.get(project_id)
    with images.projects.lock(project_id):
        removed = remove_region(images.projects.path_of(project_id), region_id)
    return DeletedRegionOut.model_validate(removed)


@router.post("/projects/{project_id}/curation/regions/restore", status_code=201)
def restore_region(project_id: str, body: dict[str, Any], images: ImagesDep) -> RegionOut:
    """Put a deleted region back with the id it had.

    Args:
        project_id: the project id.
        body: the region as ``DELETE`` gave it.
        images: the image store.

    Returns:
        The region (201), with only the ``ids`` the project has; 422 ``invalid_request`` when a field is not
        valid or the id is in use.
    """
    images.projects.get(project_id)
    held = body.get("ids")
    if isinstance(held, list):
        listed = images.load(project_id)
        body = {**body, "ids": [item for item in held if isinstance(item, str) and item in listed]}
    with images.projects.lock(project_id):
        region = put_back(images.projects.path_of(project_id), body)
    return region_out(region, images, project_id, current_layout(images, project_id))
