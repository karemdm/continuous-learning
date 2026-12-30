"""Routes of the trash of the images of a project: move images to it, list them, restore them, empty it.

A trashed image leaves the project (grid, counts, tasks, model) and keeps its labels, suggestions and files.
Every route that changes the trash is refused with 409 ``project_busy`` while a job uses the project.
``DELETE /api/projects/{id}/images`` (with ``?purge=true`` to free the files) removes images for good at once.
"""

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from continuous_learning.projects.image_records import IMAGE_TRASHED
from continuous_learning.web.api.deps import ImageTrashDep, OffsetQuery
from continuous_learning.web.api.images.images_schemas import REMOVE_MAX, ImageIds
from continuous_learning.web.api.projects.projects_api import Strict

router = APIRouter(prefix="/api")


class TrashedOut(BaseModel):
    """An image in the trash."""

    id: str
    name: str
    width: int
    height: int
    deleted: str
    image_state: str = IMAGE_TRASHED


class TrashListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/images/trash``: a page of the trash, newest first."""

    total: int
    items: list[TrashedOut]


class IdsOut(BaseModel):
    """The ids a trash route changed."""

    ids: list[str]


class TrashIds(Strict):
    """Body of the trash ``restore`` and ``empty`` routes: the ids, or none for the whole trash."""

    ids: list[str] | None = Field(default=None, max_length=REMOVE_MAX)


@router.post("/projects/{project_id}/images/trash")
def move_to_trash(project_id: str, body: ImageIds, trash: ImageTrashDep) -> IdsOut:
    """Move images to the trash of the project.

    Args:
        project_id: the project id.
        body: the ids; ids the project does not list are ignored.
        trash: the image trash.

    Returns:
        The ids that were moved; 409 ``project_busy`` while a job uses the project.
    """
    return IdsOut(ids=trash.move(project_id, body.ids))


@router.get("/projects/{project_id}/images/trash")
def list_trash(
    project_id: str,
    trash: ImageTrashDep,
    offset: OffsetQuery = 0,
    limit: int = Query(200, ge=1, le=500),
) -> TrashListOut:
    """List the images in the trash of the project, the most recently deleted first.

    Args:
        project_id: the project id.
        trash: the image trash.
        offset: how many to skip.
        limit: the most to return.

    Returns:
        The total and one page.
    """
    entries = trash.entries(project_id)
    items = [
        TrashedOut(
            id=item.record.id,
            name=item.record.name,
            width=item.record.width,
            height=item.record.height,
            deleted=item.deleted,
        )
        for item in entries[offset : offset + limit]
    ]
    return TrashListOut(total=len(entries), items=items)


@router.post("/projects/{project_id}/images/trash/restore")
def restore_from_trash(project_id: str, body: TrashIds, trash: ImageTrashDep) -> IdsOut:
    """Bring images back from the trash into the project (all of them when no ids are given).

    Args:
        project_id: the project id.
        body: the ids (ids not in the trash are ignored), or none for the whole trash.
        trash: the image trash.

    Returns:
        The ids that are back; 409 ``project_busy`` while a job uses the project.
    """
    return IdsOut(ids=trash.restore(project_id, body.ids))


@router.post("/projects/{project_id}/images/trash/empty")
def empty_trash(project_id: str, body: TrashIds, trash: ImageTrashDep) -> IdsOut:
    """Delete trashed images for good (all of them when no ids are given).

    Args:
        project_id: the project id.
        body: the ids, or none for the whole trash.
        trash: the image trash.

    Returns:
        The ids that were deleted; 409 ``project_busy`` while a job uses the project.
    """
    return IdsOut(ids=trash.empty(project_id, body.ids))
