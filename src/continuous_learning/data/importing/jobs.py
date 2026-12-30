"""The kinds of job the queue runs: ``import_images`` (a folder, or files a browser uploaded).

A kind is a function that takes the context of the job last (``functools.partial`` fixes the rest) and returns
the JSON result stored in the job. The result of an import is the numbers and the refused files, not the list
of every image added: the index of the project has those, and ``queue.json`` stays small.
"""

import shutil
import threading
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import Params
from continuous_learning.core.errors_projects import ImportInProgress
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext, Run
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.import_resume import (
    Earlier,
    earlier_file,
    keep_earlier,
    list_uploads,
    merged,
    read_earlier,
    read_uploads,
    settle_uploads,
    uploads_folder,
)
from continuous_learning.data.media.image_collect import collect
from continuous_learning.data.media.images import Images
from continuous_learning.projects.image_records import (
    IGNORED_KEPT,
    Candidate,
    Collected,
    ImportReport,
    Spooled,
)
from continuous_learning.projects.tasks import ImportTarget, Tasks

IMPORT_IMAGES = "import_images"
LISTING = "listing"  # the phase of an import while its folder is listed
RESUME_FOLDER = "images.import_folder"  # how ``resume_import_folder`` is named in the ``Resume`` of its job
RESUME_UPLOADS = (
    "images.import_uploads"  # how ``resume_import_uploads`` is named in the ``Resume`` of its job
)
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
    resume: Resume | None = None,
) -> Job:
    """Queue an ``import_images`` job unless the project already has one queued or running.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        run: the function of the job.
        params: what the interface shows about the job.
        resume: how to queue it again when it is still waiting at a restart, or None.

    Returns:
        The queued job.

    Raises:
        ProjectNotFound: if there is no such project.
        ImportInProgress: if the project already has an import queued or running.
    """
    with _SUBMIT:
        ensure_no_import(scheduler, images, project_id)
        return scheduler.submit(IMPORT_IMAGES, run, project_id, params, resume=resume)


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
        ``counts`` (added, duplicates, restored, refused, ignored, unreadable, total, masks, masks_unsure),
        ``refused`` (up to ``REFUSED_KEPT`` files with the code and params of the reason),
        ``refused_omitted``,
        ``duplicates`` (up to ``REFUSED_KEPT`` files with their name, their path inside the import and whether
        the name was kept as an alias of the image), ``duplicates_omitted``, ``ignored`` (up to
        ``IGNORED_KEPT`` names),
        ``ignored_omitted``, ``unreadable`` (up to ``IGNORED_KEPT`` subfolders that could not be listed, by
        their path inside the folder; ``counts.unreadable`` counts them all), ``unreadable_omitted``,
        ``data_folders`` (the data folders of the app found inside the folder and left out),
        ``cancelled`` and
        ``task`` (the task that got the added images: ``id``, ``name``, ``images``, ``open``; null when the
        import added none and no task was asked for).
        ``total`` counts images only; ``restored`` are the images the project listed without their file, whose
        file is back in the store; ``masks`` are the segmentation masks kept with their images and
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
            "restored": len(report.restored),
            "refused": len(report.refused),
            "ignored": report.ignored,
            "unreadable": len(report.unreadable),
            "total": len(report.added) + len(report.duplicates) + len(report.restored) + len(report.refused),
            "masks": report.masks,
            "masks_unsure": report.masks_unsure,
        },
        "refused": refused,
        "refused_omitted": len(report.refused) - len(refused),
        "duplicates": duplicates,
        "duplicates_omitted": len(report.duplicates) - len(duplicates),
        "ignored": list(report.ignored_names),
        "ignored_omitted": report.ignored - len(report.ignored_names),
        "unreadable": list(report.unreadable[:IGNORED_KEPT]),
        "unreadable_omitted": max(len(report.unreadable) - IGNORED_KEPT, 0),
        "data_folders": list(report.data_folders),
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
    """Walk a folder and import its images (``import_going_on``).

    Args:
        images: the image store.
        project_id: the project to import into.
        folder: the folder (already checked).
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images.

    Returns:
        The result of the job, see ``report_result``.
    """
    found = collect([folder], context.cancelled, partial(listing_progress, context))
    return import_going_on(images, project_id, found, context, detect_masks, target)


def listing_progress(context: JobContext, found: int) -> None:
    """Report how many images the listing of the folder found so far (the total is not known yet).

    Args:
        context: the context of the job.
        found: the images found so far.
    """
    context.progress(found, 0, phase=LISTING)


def run_import_uploads(
    images: Images,
    project_id: str,
    spooled: Path | None,
    context: JobContext,
    detect_masks: bool = True,
    target: ImportTarget | None = None,
) -> JsonObject:
    """Import the files a browser uploaded, kept in the run folder of the job (``import_going_on``).

    Args:
        images: the image store.
        project_id: the project to import into.
        spooled: the temporary folder of the uploads when they may not be in the run folder yet, or None.
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images.

    Returns:
        The result of the job, see ``report_result``.
    """
    folder = uploads_folder(images.projects.workspace.root, context.job_id)
    if spooled is not None:
        settle_uploads(spooled, folder)
    found = Collected(read_uploads(folder), 0)
    return import_going_on(images, project_id, found, context, detect_masks, target)


def import_going_on(
    images: Images,
    project_id: str,
    found: Collected,
    context: JobContext,
    detect_masks: bool,
    target: ImportTarget | None,
) -> JsonObject:
    """Import files, going on after the files the earlier attempts of the job finished.

    An attempt that goes on after a stop leaves out the files the earlier ones finished and counts them as
    done and kept (``import_resume.py``).

    Args:
        images: the image store.
        project_id: the project to import into.
        found: the files of the whole import.
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.
        target: the task that gets the new images.

    Returns:
        The result of the job, see ``report_result``.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    keeping = earlier_file(images.projects.workspace.root, context.job_id)
    earlier = read_earlier(keeping) or Earlier()
    if found.cancelled:  # stopped while the folder was listed: nothing more was imported
        stopped = ImportReport(ignored=found.ignored, unreadable=found.unreadable, cancelled=True)
        return report_result(merged(earlier, stopped))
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
        partial(keep_in_step, keeping, earlier, candidates),
    )
    whole = merged(earlier, report)
    if report.cancelled and context.keeps_files():
        keep_earlier(keeping, earlier, candidates, whole)
    else:
        keeping.unlink(missing_ok=True)  # nothing will go on: what was kept in step is of no use
    whole.ignored_names = found.ignored_names
    whole.unreadable = found.unreadable
    whole.data_folders = found.data_folders
    return report_result(whole)


def keep_in_step(
    keeping: Path, earlier: Earlier, candidates: Sequence[Candidate], report: ImportReport
) -> None:
    """Write what the import finished each time the index is written, so a stop without warning loses nothing.

    When the app is killed, the next attempt reads this file and counts the images already in the index as
    added by the job, not as duplicates of the folder.

    Args:
        keeping: the file (``earlier_file``).
        earlier: what the attempts before this one finished.
        candidates: the files this attempt was given.
        report: the report of this attempt so far.
    """
    keep_earlier(keeping, earlier, candidates, merged(earlier, report))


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
    asked.update(target_args(target))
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
    place = target_of(tasks, target)
    return submit_import_folder(scheduler, images, project_id, Path(folder), detect_masks, place)


def target_args(target: ImportTarget | None) -> JsonObject:
    """Give the task an import puts its images in as arguments of its ``Resume`` (``target_of``).

    Args:
        target: the task, or None.

    Returns:
        ``{"target": {name, job_size, task_id, keep_open}}``, or nothing without a task.
    """
    if target is None:
        return {}
    place = {"name": target.name, "job_size": target.job_size, "task_id": target.task_id}
    return {"target": {**place, "keep_open": target.keep_open}}


def target_of(tasks: Tasks, target: JsonObject | None) -> ImportTarget | None:
    """Read back the task of ``target_args``.

    Args:
        tasks: the task store.
        target: ``name``, ``job_size``, ``task_id`` and ``keep_open``, or None.

    Returns:
        The task, or None.
    """
    if target is None:
        return None
    name, size, task = target.get("name"), target.get("job_size"), target.get("task_id")
    return ImportTarget(
        tasks,
        name if isinstance(name, str) else None,
        size if isinstance(size, int) else None,
        task if isinstance(task, int) else None,
        target.get("keep_open") is True,
    )


def submit_import_uploads(
    scheduler: Scheduler,
    images: Images,
    project_id: str,
    spooled: Spooled,
    detect_masks: bool = True,
    target: ImportTarget | None = None,
) -> Job:
    """Queue the import of uploaded files; they move into the run folder of the job (``import_resume.py``).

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
    try:
        list_uploads(spooled)
        files = len(spooled.candidates)
        job = queue_uploads(scheduler, images, project_id, spooled.folder, files, detect_masks, target)
    except BaseException:
        shutil.rmtree(spooled.folder, ignore_errors=True)  # refused: nothing will remove the copy
        raise
    settle_uploads(spooled.folder, uploads_folder(images.projects.workspace.root, job.id))
    return job


def resume_import_uploads(
    scheduler: Scheduler,
    images: Images,
    tasks: Tasks,
    project_id: str,
    files: int,
    detect_masks: bool,
    target: JsonObject | None = None,
) -> Job:
    """Queue an upload import again from the arguments of its ``Resume``; its files are in its run folder.

    Args:
        scheduler: the job queue.
        images: the image store.
        tasks: the task store.
        project_id: the project to import into.
        files: the files uploaded.
        detect_masks: keep segmentation masks with their images.
        target: the task that gets the new images (``target_args``), or None.

    Returns:
        The job.
    """
    place = target_of(tasks, target)
    return queue_uploads(scheduler, images, project_id, None, files, detect_masks, place)


def queue_uploads(
    scheduler: Scheduler,
    images: Images,
    project_id: str,
    spooled: Path | None,
    files: int,
    detect_masks: bool,
    target: ImportTarget | None,
) -> Job:
    """Queue an ``import_images`` job of uploaded files that goes on after the files it finished.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        spooled: the temporary folder of the files when they are not in the run folder yet, or None.
        files: the files uploaded.
        detect_masks: keep segmentation masks with their images.
        target: the task that gets the new images, or None.

    Returns:
        The job.
    """
    run = partial(run_import_uploads, images, project_id, spooled, detect_masks=detect_masks, target=target)
    params: Params = {"source": "upload", "files": files, "detect_masks": detect_masks}
    params.update(target_params(target))
    asked: JsonObject = {"project_id": project_id, "files": files, "detect_masks": detect_masks}
    asked.update(target_args(target))
    return submit_import(scheduler, images, project_id, run, params, resume=Resume(RESUME_UPLOADS, asked))
