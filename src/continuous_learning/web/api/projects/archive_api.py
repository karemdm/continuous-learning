"""Routes of the project archive: export a whole project into one ``.zip`` and import one as a new project.

The export writes into a folder that exists, outside the workspace, under a free name made from the name of
the project (nothing is ever overwritten); the weights of the versions go in only when asked, and the dialog
reads their licences first. The import reads the manifest at once, so a file that is not an archive, or one
of a newer format, is refused before anything is queued. Both answer 202 with the job; the interface polls
``/api/jobs/{id}`` and can cancel it. Nothing leaves the app.
"""

from pathlib import Path

from fastapi import APIRouter, status
from pydantic import Field

from continuous_learning.core.errors_archive import ArchiveFolderNotFound
from continuous_learning.core.errors_data import ExportFolderInsideWorkspace, FileNotFound
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.system_folders import ensure_confirmed
from continuous_learning.data.archive.jobs import submit_export, submit_import
from continuous_learning.data.archive.preview import free_target, weights_preview
from continuous_learning.data.archive.writer import ExportOptions
from continuous_learning.web.api.deps import FamiliesDep, ProjectsDep, SchedulerDep
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


class ArchiveExportBody(Strict):
    """Body of ``POST /api/projects/{id}/archive``."""

    folder: str = Field(min_length=1)
    images: bool = False
    weights: bool = False
    confirmed: bool = False


class ArchiveImportBody(Strict):
    """Body of ``POST /api/archives/import``."""

    path: str = Field(min_length=1)


def archive_folder(typed: str, workspace_root: Path) -> Path:
    """Check the folder chosen for an archive: it exists and is outside the workspace.

    Args:
        typed: the folder as typed (``~`` is expanded).
        workspace_root: the folder of the workspace.

    Returns:
        The absolute folder.

    Raises:
        ExportFolderInsideWorkspace: if it is the workspace or inside it.
        ArchiveFolderNotFound: if it is not an absolute path of a folder that exists.
    """
    folder = Path(typed).expanduser()
    if not folder.is_absolute() or not folder.is_dir():
        raise ArchiveFolderNotFound(typed)
    folder = folder.resolve()
    root = workspace_root.resolve()
    if folder == root or root in folder.parents:
        raise ExportFolderInsideWorkspace(typed)
    return folder


@router.get("/projects/{project_id}/archive/weights")
def archive_weights(project_id: str, projects: ProjectsDep, families: FamiliesDep) -> JsonObject:
    """List the weights an export of the project would add, with their licences.

    Args:
        project_id: the project id.
        projects: the project store.
        families: the catalogue, for a version whose card names no licences.

    Returns:
        ``{"versions": [...]}`` (``preview.weights_preview``). 404 ``project_not_found``.
    """
    projects.get(project_id)
    return weights_preview(projects.path_of(project_id), families)


@router.post("/projects/{project_id}/archive", status_code=status.HTTP_202_ACCEPTED)
def export_archive(
    project_id: str,
    body: ArchiveExportBody,
    projects: ProjectsDep,
    scheduler: SchedulerDep,
    families: FamiliesDep,
) -> JobOut:
    """Queue the export of a whole project into one ``.zip``.

    Args:
        project_id: the project id.
        body: ``folder`` (a folder that exists, outside the workspace; the file is named after the project and
            never replaces one), ``images`` (also the original images and their masks), ``weights`` (also the
            weights of the versions, their licences listed in the manifest) and ``confirmed`` (True after the
            warning about a system folder or the root of a drive).
        projects: the project store.
        scheduler: the job queue.
        families: the catalogue, for licences.

    Returns:
        The queued ``export_project`` job (202); its result has the ``file``, the ``counts`` and the
        ``skipped``. 422 ``archive_folder_not_found`` or ``export_folder_inside_workspace``; 409
        ``folder_is_system``, ``folder_is_drive_root`` or ``archive_exists``; 404 ``project_not_found``.
    """
    project = projects.get(project_id)
    ensure_confirmed(body.folder, body.confirmed)
    folder = archive_folder(body.folder, projects.workspace.root)
    target = free_target(folder, project.name)
    options = ExportOptions(images=body.images, weights=body.weights)
    return job_out(submit_export(scheduler, projects, project_id, target, options, families))


@router.post("/archives/import", status_code=status.HTTP_202_ACCEPTED)
def import_archive(body: ArchiveImportBody, projects: ProjectsDep, scheduler: SchedulerDep) -> JobOut:
    """Queue the import of an archive as a new project (an existing project is never changed).

    Args:
        body: ``path``, the absolute path of the ``.zip``.
        projects: the project store.
        scheduler: the job queue.

    Returns:
        The queued ``import_project`` job (202, no project yet); its result has the new ``project``, its
        ``name``, what was ``restored`` and what was ``skipped``. 422 ``file_not_found``, ``archive_invalid``
        or ``archive_newer_format``; the job fails with ``archive_damaged`` when a file does not match.
    """
    path = Path(body.path).expanduser()
    if not path.is_absolute():
        raise FileNotFound(body.path)
    return job_out(submit_import(scheduler, projects, path))
