"""Route of the export of the model's answers: queue a job that writes them to a folder.

The route checks the folder (new or empty, outside the workspace), picks the images (all, a task, a tag or
the selection) and queues an ``export_dataset`` job with the layout ``results`` (``data/export/results.py``);
the interface polls ``/api/jobs/{id}`` and can cancel it. Nothing is sent anywhere.
"""

from typing import Literal

from fastapi import APIRouter, status
from pydantic import Field

from continuous_learning.core.system_folders import ensure_confirmed
from continuous_learning.data.export.files import check_export_folder
from continuous_learning.data.export.results import ResultOptions, submit_results
from continuous_learning.projects.project_models import default_type
from continuous_learning.web.api.deps import (
    ImagesDep,
    LabelsDep,
    ProjectsDep,
    SchedulerDep,
    TagsDep,
    TasksDep,
)
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut, job_out
from continuous_learning.web.api.typed_path import TypedPath

router = APIRouter(prefix="/api")

IDS_MAX = 100_000
TAG_MAX = 200


class ResultsBody(Strict):
    """Body of ``POST /api/projects/{id}/export/results``."""

    folder: TypedPath
    scope: Literal["all", "selected"] = "all"
    ids: list[str] = Field(default_factory=list, max_length=IDS_MAX)
    type: str | None = None
    task: int | None = Field(default=None, ge=1)
    tag: str | None = Field(default=None, min_length=1, max_length=TAG_MAX)
    confirmed: bool = False


@router.post("/projects/{project_id}/export/results", status_code=status.HTTP_202_ACCEPTED)
def export_results(
    project_id: str,
    body: ResultsBody,
    projects: ProjectsDep,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
    tags: TagsDep,
) -> JobOut:
    """Queue the export of the answers of the model: one row per image with its answer, level and score.

    Args:
        project_id: the project id.
        body: ``folder`` (new or empty, outside the workspace; nothing is ever overwritten), ``scope``
            (``all`` or ``selected`` with the image ``ids``), ``type`` (whose answers; the first type of the
            project when not given), ``task`` and ``tag`` (only the images of this task, with this tag) and
            ``confirmed`` (True after the person was warned that the folder is a system folder or the root of
            a drive).
        projects: the project store.
        images: the image store.
        labels: the label store.
        scheduler: the job queue.
        tasks: the task store.
        tags: the tag store.

    Returns:
        The queued ``export_dataset`` job (202, ``layout`` ``results``); its result has the folder and the
        counts. 422 ``no_results_to_export`` (no chosen image has an answer),
        ``export_folder_inside_workspace`` or ``folder_not_found``; 409 ``export_folder_not_empty``; 404
        ``type_not_found``, ``task_not_found``.
    """
    project = projects.get(project_id)
    annotation_type = body.type or default_type(project)
    ensure_confirmed(body.folder, body.confirmed)
    folder = check_export_folder(body.folder, projects.workspace.root)
    options = ResultOptions(annotation_type, body.scope, tuple(body.ids), body.task, body.tag)
    return job_out(submit_results(scheduler, images, labels, project_id, folder, options, tasks, tags))
