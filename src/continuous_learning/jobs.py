"""The kinds of job the queue runs. For now: ``import_images`` (a folder, or files a browser uploaded).

A kind is a function that takes the context of the job last (``functools.partial`` fixes the rest) and returns
the JSON result stored in the job. The result of an import is the numbers and the refused files, not the list
of every image added: the index of the project has those, and ``queue.json`` stays small.
"""

import shutil
from functools import partial
from pathlib import Path

from continuous_learning.errors import Params
from continuous_learning.images import Candidate, Images, ImportReport, Spooled, collect
from continuous_learning.scheduler import Job, JobContext, Scheduler
from continuous_learning.storage import JsonObject

IMPORT_IMAGES = "import_images"
REFUSED_KEPT = 200  # refused files listed in the result; the counts always cover all of them


def report_result(report: ImportReport) -> JsonObject:
    """Summarise an import report as the result of a job.

    Args:
        report: what the import did.

    Returns:
        ``counts`` (added, duplicates, refused, ignored, total, masks, masks_unsure), ``refused`` (up to
        ``REFUSED_KEPT`` files with the code and params of the reason), ``refused_omitted`` and ``cancelled``.
        ``total`` counts images only; ``masks`` are the segmentation masks kept with their images and
        ``masks_unsure`` the files that looked like masks but were imported as images.
    """
    refused = [
        {"name": item.name, "code": item.code, "params": item.params}
        for item in report.refused[:REFUSED_KEPT]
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
        "cancelled": report.cancelled,
    }


def run_import_folder(
    images: Images, project_id: str, folder: Path, context: JobContext, detect_masks: bool = True
) -> JsonObject:
    """Walk a folder and import its images.

    Args:
        images: the image store.
        project_id: the project to import into.
        folder: the folder (already checked).
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.

    Returns:
        The result of the job, see ``report_result``.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    found = collect([folder])
    report = images.ingest(
        project_id, found.candidates, context.progress, context.cancelled, found.ignored, detect_masks
    )
    return report_result(report)


def run_import_files(
    images: Images,
    project_id: str,
    candidates: list[Candidate],
    context: JobContext,
    detect_masks: bool = True,
) -> JsonObject:
    """Import files that are already on disk (the spooled uploads of a browser).

    Args:
        images: the image store.
        project_id: the project to import into.
        candidates: the files.
        context: the context of the job.
        detect_masks: keep segmentation masks with their images instead of importing them as images.

    Returns:
        The result of the job, see ``report_result``.

    Raises:
        ProjectNotFound: if the project is gone by now.
        DiskFull: if the disk has no space left.
    """
    report = images.ingest(
        project_id, candidates, context.progress, context.cancelled, detect_masks=detect_masks
    )
    return report_result(report)


def submit_import_folder(
    scheduler: Scheduler, images: Images, project_id: str, folder: Path, detect_masks: bool = True
) -> Job:
    """Queue the import of a folder.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        folder: the folder, as returned by ``check_folder``.
        detect_masks: keep segmentation masks with their images instead of importing them as images.

    Returns:
        The queued job.
    """
    run = partial(run_import_folder, images, project_id, folder, detect_masks=detect_masks)
    params: Params = {"source": "folder", "path": str(folder), "detect_masks": detect_masks}
    return scheduler.submit(IMPORT_IMAGES, run, project_id, params)


def submit_import_uploads(
    scheduler: Scheduler, images: Images, project_id: str, spooled: Spooled, detect_masks: bool = True
) -> Job:
    """Queue the import of uploaded files; their temporary folder is removed when the job is over.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project to import into.
        spooled: the files copied by ``Images.spool_uploads``.
        detect_masks: keep segmentation masks with their images instead of importing them as images.

    Returns:
        The queued job.
    """
    run = partial(run_import_files, images, project_id, spooled.candidates, detect_masks=detect_masks)
    cleanup = partial(shutil.rmtree, spooled.folder, ignore_errors=True)
    params: Params = {"source": "upload", "files": len(spooled.candidates), "detect_masks": detect_masks}
    return scheduler.submit(IMPORT_IMAGES, run, project_id, params, cleanup=cleanup)
