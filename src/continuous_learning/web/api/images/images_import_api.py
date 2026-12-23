"""Importing images: from a folder, or uploaded from the browser."""

from typing import Annotated

from fastapi import APIRouter, File, Form, UploadFile

from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.system_folders import ensure_confirmed, ensure_outside_workspace
from continuous_learning.data.importing.jobs import (
    ensure_no_import,
    submit_import_folder,
    submit_import_uploads,
)
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.images import Images
from continuous_learning.projects.task_models import parse_job_size
from continuous_learning.projects.tasks import ImportTarget
from continuous_learning.web.api.deps import ACCEPTED, ImagesDep, ProjectsDep, SchedulerDep, TasksDep
from continuous_learning.web.api.images.images_schemas import FolderImport
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


@router.post("/projects/{project_id}/images/import-folder", status_code=ACCEPTED)
def import_folder(
    project_id: str,
    body: FolderImport,
    projects: ProjectsDep,
    images: ImagesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> JobOut:
    """Queue the import of every image of a folder, subfolders included.

    The new images make one new task (closed): ``task_name`` names it and ``job_size`` splits it in jobs.

    Args:
        project_id: the project id.
        body: the path of the folder and ``detect_masks`` (default true: segmentation masks next to their
            images are kept with the images instead of being imported as images) and ``confirmed`` (True after
            the person was warned that the folder is a system folder or the root of a drive), ``task_name``
            (the name of the new task, default ``Task <n>``) and ``job_size`` (images per job, 1 to 100000;
            none is one job with every image).
        projects: the project store.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The queued ``import_images`` job (202); its result has the counts, the refused files and ``task``
        (the task that got the new images, or null when it added none).

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        ExportFolderInsideWorkspace: (422) if the folder is the data folder of the app or is inside it.
        FolderIsSystem: (409) for a system folder that was not confirmed.
        FolderIsDriveRoot: (409) for the root of a drive that was not confirmed.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
    """
    projects.get(project_id)
    folder = check_folder(body.path)
    ensure_outside_workspace(folder, images.projects.workspace.root, body.path)
    ensure_confirmed(str(folder), body.confirmed)
    target = tasks.target(project_id, body.task_name, body.job_size)
    return job_out(submit_import_folder(scheduler, images, project_id, folder, body.detect_masks, target))


@router.post("/projects/{project_id}/images/upload", status_code=ACCEPTED)
def upload_images(
    project_id: str,
    images: ImagesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
    files: Annotated[list[UploadFile], File()],
    detect_masks: Annotated[bool, Form()] = True,
    paths: Annotated[list[str] | None, Form()] = None,
    task_name: Annotated[str | None, Form()] = None,
    job_size: Annotated[str | None, Form()] = None,
    task: Annotated[int | None, Form()] = None,
    keep_open: Annotated[bool, Form(alias="open")] = False,
) -> JobOut:
    """Queue the import of images sent by the browser (``multipart/form-data``, one ``files`` part each).

    The files are copied to a temporary folder before the answer, because the request body ends with it; the
    job imports them and removes the folder. The new images make a new task, or join an open one: a big upload
    sent in batches sends the first with ``open=true``, the next ones with ``task`` (the id in the ``task`` of
    the result of the first) and the last without ``open``, which closes the task.

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store.
        files: the uploaded files.
        detect_masks: as for a folder; a mask is only paired with an image of the same request.
        paths: one ``paths`` part per file, in the same order: its relative path in the chosen or dropped
            folder. Masks are paired by it, as in a folder (``masks/a.png`` with ``images/a.jpg``).
        task_name: the name of the new task (default ``Task <n>``); ignored with ``task``.
        job_size: images per job of the new task (1 to 100000; empty is one job with every image).
        task: the id of an open task to append to, instead of creating one.
        keep_open: the form field ``open``: leave the task open for a next batch (default: close it).

    Returns:
        The queued ``import_images`` job (202), as for a folder.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        TaskNameTaken: (409) if another task has the name.
        TaskNotFound: (404) if ``task`` is not a task of the project.
        TaskClosed: (409) if ``task`` is closed.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
    """
    return queue_upload(
        project_id,
        images,
        scheduler,
        files,
        detect_masks,
        paths or [],
        tasks.target(project_id, task_name, parse_job_size(job_size), task, keep_open),
    )


def queue_upload(
    project_id: str,
    images: Images,
    scheduler: Scheduler,
    files: list[UploadFile],
    detect_masks: bool,
    paths: list[str],
    target: ImportTarget,
) -> JobOut:
    """Copy the files of an upload and queue their import into a task.

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        files: the uploaded files.
        detect_masks: keep masks with their photos.
        paths: the relative path of each file, in the same order (may be shorter).
        target: where the new images go, checked by ``Tasks.target``.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
    """
    ensure_no_import(scheduler, images, project_id)  # before copying the files
    uploads = [(item.filename or "", item.file) for item in files]
    spooled = images.spool_uploads(project_id, uploads, paths)
    return job_out(submit_import_uploads(scheduler, images, project_id, spooled, detect_masks, target))
