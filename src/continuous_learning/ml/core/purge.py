"""Delete a project for good, with what only it needed: the trash copy, its caches and unused weights.

A plain delete moves the project folder to the workspace ``trash`` (``Projects.delete``), leaving the caches.
A *purge* goes further, and only after the queue is idle (``CacheBusy``):

- the project folder is removed for good, so no trash copy stays;
- the files of its images that no other project lists are deleted (the originals, the masks and the
  thumbnails; an image two projects hold stays for the other one);
- the embeddings and the patch grids of its images are cleared (``drop_everywhere``, ``drop_patches``);
- the downloaded weights that no version of the remaining projects uses are cleared, by the rule of
  ``ml/core/cleanup.py``.

What a purge leaves, because it cannot be told apart by project: the model library caches (``cache/hf`` and
``cache/torch``), the install cache (``cache/pip``), the examples cache and the upload staging folder
(``tmp``). Components and caches clears the first three by hand; the upload staging folder holds only
spooled files of a run that stopped, removed by ``Images.clear_uploads``.
"""

import shutil
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_projects import CacheBusy, WriteFailed
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.data.media.image_trash_file import read_trash
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import cleanup
from continuous_learning.ml.core.patch_cache import drop_patches
from continuous_learning.ml.embeddings.embeddings import drop_everywhere
from continuous_learning.projects.image_records import ImageRecord


def image_records(images: Images, project_id: str) -> list[ImageRecord]:
    """List the images of a project, those in its image trash too, or none when an index cannot be read.

    Args:
        images: the image store.
        project_id: the project id.

    Returns:
        The records in import order.
    """
    folder = images.projects.path_of(project_id)
    try:
        return [*images.load(project_id).values(), *(item.record for item in read_trash(folder).values())]
    except AppError:
        return []


def remove_for_good(folder: Path) -> None:
    """Remove a folder for good, or say that another program keeps it.

    Args:
        folder: the folder.

    Raises:
        WriteFailed: if the folder is still there (a file held open by another program).
    """
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        raise WriteFailed(folder)


def free_store(workspace_root: Path, images: Images) -> list[str]:
    """Delete the originals, masks and thumbnails no project lists, with their embeddings and patch grids.

    Call it only while the queue is idle (an import copies a file before its index lists it).

    Args:
        workspace_root: the workspace.
        images: the image store.

    Returns:
        The ids of the images whose files went.
    """
    ids = images.free_orphans()
    drop_everywhere(workspace_root, ids)
    drop_patches(workspace_root, ids)
    return ids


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
        WriteFailed: if another program keeps a file of the project open; the project stays in the trash
            and the files of its images stay.
    """
    if not purge:
        images.projects.delete(project_id)
        return
    with cleanup.idle(scheduler):
        records = image_records(images, project_id)
        ids = [record.id for record in records]
        remove_for_good(images.projects.delete(project_id))
        images.free_unlisted(records)
        drop_everywhere(workspace_root, ids)
        drop_patches(workspace_root, ids)
        try:
            cleanup.clear_weights(scheduler, workspace_root, images, families)
        except CacheBusy:  # a job was queued meanwhile: the weights stay and can be cleared later
            return
