"""The jobs of the project archive: ``export_project`` and ``import_project``, both with Cancel.

The requests check what they can at once (the project, the file, the manifest) so a wrong choice is refused
before anything is queued; the jobs then do the long work and report their progress by file. A cancelled
export leaves no file and a cancelled import leaves no project (``writer.py``, ``importer.py``). The
parameters of an export carry the file name and its folder, so two exports of one project to different
folders are different work. Both go on after a restart or when a person
resumes them (their ``Resume``, ``core/restart.py``): the archive is written again from the start, and an
import checks the archive again but finds the images it had put in the store.
"""

from functools import partial
from pathlib import Path

from continuous_learning.archive.importer import import_archive
from continuous_learning.archive.reader import read_manifest
from continuous_learning.archive.writer import ArchiveOptions, write_archive
from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.errors_archive import ArchiveExists, ArchiveFolderNotFound
from continuous_learning.core.job import UNIT_ITEMS, Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.families import Families
from continuous_learning.projects.projects import Projects

EXPORT_PROJECT = "export_project"
IMPORT_PROJECT = "import_project"
RESUME_EXPORT = "archive.export"  # how ``resume_export`` is named in the ``Resume`` of its job
RESUME_IMPORT = "archive.import"  # how ``resume_import`` is named in the ``Resume`` of its job


def run_export(
    projects: Projects,
    project_id: str,
    target: Path,
    options: ArchiveOptions,
    families: Families | None,
    context: JobContext,
) -> JsonObject:
    """Run an ``export_project`` job.

    Args:
        projects: the projects of the workspace.
        project_id: the project to export.
        target: the ``.zip`` to write.
        options: what the archive carries besides the labels.
        families: the catalogue of families, for licences.
        context: the context of the job.

    Returns:
        The report of the export (empty when it was cancelled).
    """
    report = write_archive(
        projects,
        project_id,
        target,
        options,
        progress=partial(export_progress, context),
        cancelled=context.cancelled,
        families=families,
    )
    return {} if report is None else {"file": target.name, **report.to_json()}


def export_progress(context: JobContext, done: int, total: int, phase: str) -> None:
    """Report the progress of an export with its phase.

    Args:
        context: the context of the job.
        done: files done so far.
        total: files of the whole export.
        phase: ``project_files``, ``labels`` or ``images``.
    """
    context.progress(done, total, UNIT_ITEMS, phase)


def submit_export(
    scheduler: Scheduler,
    projects: Projects,
    project_id: str,
    target: Path,
    options: ArchiveOptions | None = None,
    families: Families | None = None,
) -> Job:
    """Queue the export of a project into one archive.

    Args:
        scheduler: the job queue.
        projects: the projects of the workspace.
        project_id: the project to export.
        target: the ``.zip`` to write; its folder must exist and the file must not.
        options: what the archive carries besides the labels; labels only when None.
        families: the catalogue of families, for licences; the in-tree one when None.

    Returns:
        The queued job.

    Raises:
        DiskSpaceLow: if the drive it writes to has too little free space.
        ProjectNotFound: if there is no such project.
        ArchiveFolderNotFound: if the folder of the target does not exist.
        ArchiveExists: if the target already exists.
    """
    projects.get(project_id)
    chosen = options or ArchiveOptions()
    if not target.parent.is_dir():
        raise ArchiveFolderNotFound(str(target.parent))
    if target.exists():
        raise ArchiveExists(str(target))
    require_free_space(target)
    run = partial(run_export, projects, project_id, target, chosen, families)
    kept = chosen.content()
    params = {"file": target.name, "folder": str(target.parent), **kept}
    asked = {"project_id": project_id, "target": str(target), **kept}
    resume = Resume(RESUME_EXPORT, asked)
    return scheduler.submit(EXPORT_PROJECT, run, project_id, params, resume=resume)


def resume_export(
    scheduler: Scheduler,
    projects: Projects,
    families: Families,
    project_id: str,
    target: str,
    images: bool,
    weights: bool,
    videos: bool = False,
) -> Job:
    """Queue an export again from the arguments of its ``Resume`` (``submit_export``).

    Args:
        scheduler: the job queue.
        projects: the projects of the workspace.
        families: the catalogue of families, for licences.
        project_id: the project to export.
        target: the ``.zip`` to write.
        images: the archive carries the images.
        weights: the archive carries the weights.
        videos: the archive carries the original videos (False for an export queued before it could).

    Returns:
        The job.
    """
    options = ArchiveOptions(images=images, weights=weights, videos=videos)
    return submit_export(scheduler, projects, project_id, Path(target), options, families)


def import_progress(context: JobContext, done: int, total: int, phase: str) -> None:
    """Report the progress of an import with its phase.

    Args:
        context: the context of the job.
        done: files done in the phase.
        total: files of the phase.
        phase: ``check``, ``project`` or ``images``.
    """
    context.progress(done, total, UNIT_ITEMS, phase)


def run_import(projects: Projects, path: Path, context: JobContext) -> JsonObject:
    """Run an ``import_project`` job.

    Args:
        projects: the projects of the workspace.
        path: the archive.
        context: the context of the job.

    Returns:
        The report of the import (empty when it was cancelled).
    """
    progress = partial(import_progress, context)
    report = import_archive(projects, path, progress, context.cancelled, context.keeps_files)
    return {} if report is None else report.to_json()


def submit_import(scheduler: Scheduler, projects: Projects, path: Path) -> Job:
    """Queue the import of an archive as a new project, after a first look at its manifest.

    Args:
        scheduler: the job queue.
        projects: the projects of the workspace.
        path: the ``.zip``.

    Returns:
        The queued job; its result names the new project.

    Raises:
        FileNotFound: if there is no such file.
        ArchiveInvalid: if it is not a project archive.
        ArchiveNewerFormat: if it was written in a newer format.
    """
    manifest = read_manifest(path)
    params = {
        "file": path.name,
        "name": str(manifest.project.get("name") or ""),
        "images": manifest.has_images,
    }
    resume = Resume(RESUME_IMPORT, {"path": str(path)})
    return scheduler.submit(IMPORT_PROJECT, partial(run_import, projects, path), None, params, resume=resume)


def resume_import(scheduler: Scheduler, projects: Projects, path: str) -> Job:
    """Queue an import again from the arguments of its ``Resume`` (``submit_import``).

    Args:
        scheduler: the job queue.
        projects: the projects of the workspace.
        path: the ``.zip``.

    Returns:
        The job.
    """
    return submit_import(scheduler, projects, Path(path))
