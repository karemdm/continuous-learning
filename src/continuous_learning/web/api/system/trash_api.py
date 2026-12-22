"""Routes of the trash of deleted projects (``ml/core/project_trash.py``).

``GET /api/trash`` lists the deleted projects with their name and the date they were deleted (no size);
``POST /api/trash/{copy_id}/restore`` puts one back in the list; ``DELETE /api/trash/{copy_id}`` deletes one
for good, with the store files no project lists any more. Emptying the whole trash is the ``trash`` kind of
``POST /api/storage/{kind}/clear``.
"""

from fastapi import APIRouter, Request, Response, status

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.core import project_trash
from continuous_learning.web.api.deps import ImagesDep, SchedulerDep, workspace_root
from continuous_learning.web.api.projects.projects_api import Strict

router = APIRouter(prefix="/api/trash")


class RestoreIn(Strict):
    """The optional body of a restore."""

    name: str | None = None


@router.get("")
def list_trash(request: Request) -> JsonObject:
    """List the deleted projects, the last deleted first.

    Args:
        request: the request.

    Returns:
        ``{"projects": [{"id", "project_id", "name", "deleted_at"}]}``.
    """
    return {"projects": [item.to_json() for item in project_trash.list_trash(workspace_root(request))]}


@router.post("/{copy_id}/restore")
def restore(copy_id: str, request: Request, images: ImagesDep, body: RestoreIn | None = None) -> JsonObject:
    """Put a deleted project back in the list, under its own id and, by default, its own name.

    Args:
        copy_id: the copy in the trash.
        request: the request.
        images: the image store.
        body: ``name``, the name to restore it under (for when another project took its name).

    Returns:
        ``{"id", "name"}`` of the project; 404 ``trash_copy_not_found``, 409 ``project_in_list`` or
        ``name_taken``; 422 ``name_empty`` or ``name_too_long``.
    """
    name = None if body is None else body.name
    return project_trash.restore(workspace_root(request), images, copy_id, name)


@router.delete("/{copy_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_copy(copy_id: str, request: Request, scheduler: SchedulerDep, images: ImagesDep) -> Response:
    """Delete a copy for good, with the store files no project lists any more.

    Args:
        copy_id: the copy in the trash.
        request: the request.
        scheduler: the job queue.
        images: the image store.

    Returns:
        An empty 204 response; 404 ``trash_copy_not_found``, 409 ``cache_busy`` or ``write_failed`` (another
        program keeps a file of the copy open; the copy stays in the trash).
    """
    project_trash.delete_copy(scheduler, workspace_root(request), images, copy_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
