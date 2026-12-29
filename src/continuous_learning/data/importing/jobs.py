"""The kinds of job the queue runs: ``import_images`` (a folder, or files a browser uploaded).

A kind is a function that takes the context of the job last (``functools.partial`` fixes the rest) and returns
the JSON result stored in the job. The result of an import is the numbers and the refused files, not the list
of every image added: the index of the project has those, and ``queue.json`` stays small.
"""

import shutil
import threading
from dataclasses import replace
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import Params
from continuous_learning.core.errors_projects import ImportInProgress
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import Cleanup, JobContext, Run
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.import_resume import (
    Earlier,
    earlier_file,
    keep_earlier,
    merged,
    read_earlier,
)
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.images import Images
from continuous_learning.projects.image_records import Candidate, ImportReport, Spooled
from continuous_learning.projects.tasks import ImportTarget, Tasks

IMPORT_IMAGES = "import_images"
RESUME_FOLDER = "images.import_folder"  # how ``resume_import_folder`` is named in the ``Resume`` of its job
REFUSED_KEPT = 200  # refused files listed in the result; the counts always cover all of them
_SUBMIT = threading.Lock()  # makes "no import queued or running" and "queue this one" one step


def ensure_no_import(scheduler: Scheduler, images: Images, project_id: str) -> None:
    """Refuse a second import into a project while one is queued or running (the interface says the same).

    Args:
        scheduler: the job queue.
        images: the image store (it knows the name of the project).
        project_id: the project to import into.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if an ``import_images`` job of the project is queued or running.
    """
    project = images.projects.get(project_id)
    if scheduler.find_active(IMPORT_IMAGES, project_id, {}) is not None:  # never the job being made again
        raise ImportInProgress(project.name, project_id)


def submit_import(
    scheduler: Scheduler,
    images: Images,
    project_id: str,
    run: Run,
    params: Params,
    cleanup: Cleanup | None = None,
    resume: Resume | None = None,
) -> Job:
    """Queue an ``import_images`` job unless the project already has one queued or running.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        run: the function of the job.
        params: what the interface shows about the job.
        cleanup: called when the job is over (or cancelled before it started).
        resume: how to queue it again when it is still waiting at a restart, or None.

    Returns:
        The queued job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running.
    """
    with _SUBMIT:
        ensure_no_import(scheduler, images, project_id)
        return scheduler.submit(IMPORT_IMAGES, run, project_id, params, cleanup=cleanup, resume=resume)


def target_params(target: ImportTarget | None) -> Params:
    """Say where an import puts its images, for what the interface shows about the job.

    Args:
        target: the target of the import, or None.

    Returns:
        ``task`` (the id) when it appends to a task, else ``task_name`` and ``job_size`` when they were given;
        ``task_open`` is 1 when the task stays open for a next batch.
    """
    if target is None:
        return {}
    params: Params = {"task_open": 1} if target.keep_open else {}
    if target.task_id is not None:
        params["task"] = target.task_id
        return params
    if target.name is not None:
        params["task_name"] = target.name
    if target.job_size is not None:
        params["job_size"] = target.job_size
    return params


def report_result(report: ImportReport) -> JsonObject:
    """Summarise an import report as the result of a job.

    Args:
        report: what the import did.

    Returns:
        ``counts`` (added, duplicates, refused, ignored, total, masks, masks_unsure), ``refused`` (up to
        ``REFUSED_KEPT`` files with the code and params of the reason), ``refused_omitted``,
        ``duplicates`` (up to ``REFUSED_KEPT`` files with their name, their path inside the import and whether
        the name was kept as an alias of the image), ``duplicates_omitted``, ``ignored`` (up to
        ``IGNORED_KEPT`` names),
        ``ignored_omitted``, ``cancelled`` and
        ``task`` (the task that got the added images: ``id``, ``name``, ``images``, ``open``; null when the
        import added none and no task was asked for).
        ``total`` counts images only; ``masks`` are the segmentation masks kept with their images and
        ``masks_unsure`` the files that looked like masks but were imported as images.
    """
    refused = [
        {"name": item.name, "code": item.code, "params": item.params}
        for item in report.refused[:REFUSED_KEPT]
    ]
    duplicates = [
        {"name": item.name, "path": item.path or item.name, "alias": item.alias}
        for item in report.duplicates[:REFUSED_KEPT]
    ]
    return {
        "counts": {
            "added": len(report.added),
            "duplicates": len(report.duplicates),
            "refused": len(report.refused),
            "ignored": report.ignored,
            "total": len(report.added) + len(report.duplicates) + len(report.refused),
            "masks": report.masks,
            "masks_unsure": report.masks_unsure,
        },
        "refused": refused,
        "refused_omitted": len(report.refused) - len(refused),
        "duplicates": duplicates,
        "duplicates_omitted": len(report.duplicates) - len(duplicates),
        "ignored": list(report.ignored_names),
        "ignored_omitted": report.ignored - len(report.ignored_names),
        "cancelled": report.cancelled,
        "task": report.task,
    }


def place_in_task(project_id: str, target: ImportTarget | None, report: ImportReport) -> None:
    """Put the images an import added into its task (a duplicate never enters a task).

    The import calls it as ``finished``, while the project is still marked busy, and the task that got the
    images is recorded in ``report.task``.

    Args:
        project_id: the project the import ran in.
        target: where the images go; None leaves them without a task (the next read of the tasks puts them in
            a new one).
        report: what the import did.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    if target is None:
        return
    task = target.tasks.register(project_id, target, [item.id for item in report.added])
    if task is not None:
        report.task = {"id": task.id, "name": task.name, "images": len(report.added), "open": task.open}


def run_import_folder(
    images: Images,
    project_id: str,
    folder: Path,
    context: JobContext,
    detect_masks: bool = True,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Walk a folder and import its images.

    An attempt that goes on after a stop leaves out the files the earlier ones finished and counts them as
    done and kept (``import_resume.py``).

    Args:
        images: the image store.
        project_id: the project to import into.
        folder: the folder (already checked).
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images.

    Returns:
        The result of the job, see ``report_result``.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    found = collect([folder])
    keeping = earlier_file(images.projects.workspace.root, context.job_id)
    earlier = read_earlier(keeping) or Earlier()
    candidates = [item for item in found.candidates if str(item.path) not in earlier.paths]
    task = earlier.report.task
    if target is not None and task is not None:
        target = replace(target, task_id=int(task["id"]))  # the images that follow go to the same task
    report = images.ingest(
        project_id,
        candidates,
        partial(progress_after, context, earlier.images),
        context.cancelled,
        found.ignored,
        detect_masks,
        partial(place_until_done, project_id, target, context),
    )
    whole = merged(earlier, report)
    if report.cancelled and context.keeps_files():
        keep_earlier(keeping, earlier, candidates, whole)
    whole.ignored_names = found.ignored_names
    return report_result(whole)


def progress_after(context: JobContext, kept: int, done: int, total: int) -> None:
    """Report the progress of an import, the images earlier attempts finished counted as done and kept.

    Args:
        context: the context of the job.
        kept: the images the earlier attempts finished.
        done: the images this attempt did.
        total: the images this attempt has to do.
    """
    if kept > 0:
        context.progress(done + kept, total + kept, kept=kept)
    else:
        context.progress(done, total)


def place_until_done(
    project_id: str, target: ImportTarget | None, context: JobContext, report: ImportReport
) -> None:
    """Put the images an import added into its task, left open when the import stops and will go on.

    Args:
        project_id: the project the import ran in.
        target: where the images go, or None.
        context: the context of the job.
        report: what the import did.
    """
    if target is not None and report.cancelled and context.keeps_files():
        target = replace(target, keep_open=True)  # the next attempt adds the rest of the images to it
    place_in_task(project_id, target, report)


def run_import_files(
    images: Images,
    project_id: str,
    candidates: list[Candidate],
    context: JobContext,
    detect_masks: bool = True,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Import files that are already on disk (the spooled uploads of a browser).

    Args:
        images: the image store.
        project_id: the project to import into.
        candidates: the files.
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images.

    Returns:
        The result of the job, see ``report_result``.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    report = images.ingest(
        project_id,
        candidates,
        context.progress,
        context.cancelled,
        detect_masks=detect_masks,
        finished=partial(place_in_task, project_id, target),
    )
    return report_result(report)


def submit_import_folder(
    scheduler: Scheduler,
    images: Images,
    project_id: str,
    folder: Path,
    detect_masks: bool = True,
    target: ImportTarget | None = None,
) -> Job:
    """Queue the import of a folder.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        folder: the folder, as returned by ``check_folder``.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images, as checked by ``Tasks.target``.

    Returns:
        The queued job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running.
    """
    run = partial(run_import_folder, images, project_id, folder, detect_masks=detect_masks, target=target)
    params: Params = {"source": "folder", "path": str(folder), "detect_masks": detect_masks}
    params.update(target_params(target))
    asked = {"project_id": project_id, "folder": str(folder), "detect_masks": detect_masks}
    if target is not None:
        place = {"name": target.name, "job_size": target.job_size, "task_id": target.task_id}
        asked["target"] = {**place, "keep_open": target.keep_open}
    resume = Resume(RESUME_FOLDER, asked)  # it goes on after the files it finished (``import_resume.py``)
    return submit_import(scheduler, images, project_id, run, params, resume=resume)


def resume_import_folder(
    scheduler: Scheduler,
    images: Images,
    tasks: Tasks,
    project_id: str,
    folder: str,
    detect_masks: bool,
    target: JsonObject | None = None,
) -> Job:
    """Queue the import of a folder again from the arguments of its ``Resume`` (``submit_import_folder``).

    Args:
        scheduler: the job queue.
        images: the image store.
        tasks: the task store.
        project_id: the project to import into.
        folder: the folder.
        detect_masks: keep segmentation masks with their images.
        target: ``name``, ``job_size``, ``task_id`` and ``keep_open`` of the task that gets the new images,
            or None.

    Returns:
        The job.
    """
    place = None
    if target is not None:
        name, size, task = target.get("name"), target.get("job_size"), target.get("task_id")
        place = ImportTarget(
            tasks,
            name if isinstance(name, str) else None,
            size if isinstance(size, int) else None,
            task if isinstance(task, int) else None,
            target.get("keep_open") is True,
        )
    return submit_import_folder(scheduler, images, project_id, Path(folder), detect_masks, place)


def submit_import_uploads(
    scheduler: Scheduler,
    images: Images,
    project_id: str,
    spooled: Spooled,
    detect_masks: bool = True,
    target: ImportTarget | None = None,
) -> Job:
    """Queue the import of uploaded files; their temporary folder is removed when the job is over.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        spooled: the files copied by ``Images.spool_uploads``.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images, as checked by ``Tasks.target``.

    Returns:
        The queued job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running.
    """
    run = partial(
        run_import_files, images, project_id, spooled.candidates, detect_masks=detect_masks, target=target
    )
    cleanup = partial(shutil.rmtree, spooled.folder, ignore_errors=True)
    params: Params = {"source": "upload", "files": len(spooled.candidates), "detect_masks": detect_masks}
    params.update(target_params(target))
    try:
        return submit_import(scheduler, images, project_id, run, params, cleanup)
    except BaseException:
        shutil.rmtree(spooled.folder, ignore_errors=True)  # refused: nothing will remove the copy
        raise
