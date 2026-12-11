"""Delete a project for good, with what only it needed: the trash copy, its caches and unused weights.

A plain delete moves the project folder to the workspace ``trash`` (``Projects.delete``), leaving the caches.
A *purge* goes further, and only after the queue is idle (``CacheBusy``):

- the project folder is removed for good, so no trash copy stays;
- the embeddings of its images are cleared (``cleanup.drop_everywhere``);
- the thumbnails of its images that no other project lists are removed (an image two projects hold keeps its
  thumbnail);
- the downloaded weights that no version of the remaining projects uses are cleared, by the rule of
  ``ml/core/cleanup.py``.

"""

import shutil
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import CacheBusy
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import cleanup
from continuous_learning.ml.embeddings.embeddings import drop_everywhere


def image_ids(images: Images, project_id: str) -> list[str]:
    """List the image ids of a project, or none when its index cannot be read.

    Args:
        images: the image store.
        project_id: the project id.

    Returns:
        The ids in import order.
    """
    try:
        return list(images.load(project_id))
    except AppError:
        return []


def own_thumbs(images: Images, project_id: str) -> list[Path]:
    """List the thumbnails of the images that only this project holds.

    Args:
        images: the image store.
        project_id: the project id.

    Returns:
        The thumbnail files that exist. Empty when the index of another project cannot be read, because
        then it is not known which images it holds.
    """
    elsewhere: set[str] = set()
    for other in images.projects.list_projects():
        if other.id == project_id:
            continue
        try:
            elsewhere.update(images.load(other.id))
        except AppError:
            return []
    paths = [images.thumb_path(key) for key in image_ids(images, project_id) if key not in elsewhere]
    return [path for path in paths if path.is_file()]


def delete_project(
    scheduler: Scheduler,
    workspace_root: Path,
    images: Images,
    families: Families,
    project_id: str,
    purge: bool,
) -> None:
    """Delete a project: to the trash, or for good with its caches and the weights nothing uses.

    Args:
        scheduler: the job queue.
        workspace_root: the workspace.
        images: the image store.
        families: the family catalogue.
        project_id: the project id.
        purge: whether to remove the project folder for good and clear what it needed.

    Raises:
        ProjectNotFound: if there is no such project.
        ProjectBusy: if the project is marked busy.
        CacheBusy: if ``purge`` is set and a job is queued or running (nothing is deleted then).
    """
    if not purge:
        images.projects.delete(project_id)
        return
    cleanup.ensure_idle(scheduler)
    ids = image_ids(images, project_id)
    thumbs = own_thumbs(images, project_id)
    shutil.rmtree(images.projects.delete(project_id), ignore_errors=True)
    drop_everywhere(workspace_root, ids)
    for path in thumbs:
        try:
            path.unlink(missing_ok=True)
        except OSError:  # open by another program: it stays
            continue
    try:
        cleanup.clear_weights(scheduler, workspace_root, images, families)
    except CacheBusy:  # a job started meanwhile: the weights stay and can be cleared later
        return
