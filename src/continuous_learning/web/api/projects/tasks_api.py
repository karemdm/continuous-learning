"""Routes of the tasks of a project and their jobs (a task is a package of images, a job a chunk of it).

``GET/POST /api/projects/{id}/tasks``, ``GET/PATCH/DELETE /api/projects/{id}/tasks/{tid}``,
``GET /api/projects/{id}/tasks/{tid}/jobs``, ``DELETE /api/projects/{id}/tasks/{tid}/jobs/{n}`` and the
``.../impact`` routes that count what a delete would take (a task, a job or the whole project). The changes to
existing tasks (the state of a job) are in ``task_edits_api.py``.

A task is made by an import, so ``POST .../tasks`` is an upload that names the task (the same as
``POST .../images/upload``); the other imports name it with ``task_name`` and ``job_size``. The progress of a
task and of its jobs is the number of images with a label in one annotation type (``?type=``; when not given,
the type other routes take, ``default_type``), counted in the label index. The jobs of the queue are
``/api/jobs``, a different thing.
"""

from collections.abc import Collection, Mapping
from typing import Annotated

from fastapi import APIRouter, Depends, File, Form, Query, UploadFile, status
from pydantic import BaseModel

from continuous_learning.data.media.image_trash_file import read_trash
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.project_models import default_type
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_models import (
    STALE_UPLOAD_SECONDS,
    JobState,
    Task,
    job_counts,
    jobs_of,
    parse_job_size,
)
from continuous_learning.web.api.deps import (
    ImagesDep,
    ImageTrashDep,
    LabelsDep,
    NotesDep,
    ProjectsDep,
    SchedulerDep,
    TasksDep,
)
from continuous_learning.web.api.images.images_import_api import queue_upload
from continuous_learning.web.api.projects.projects_api import Strict
from continuous_learning.web.api.system.jobs_api import JobOut

router = APIRouter(prefix="/api")

TypeQuery = Annotated[str | None, Query(alias="type")]


def annotation_type_of(project_id: str, projects: ProjectsDep, annotation_type: TypeQuery = None) -> str:
    """Give the annotation type a task route counts in: the one asked for, else the default of the project.

    Args:
        project_id: the project id.
        projects: the project store.
        annotation_type: the query parameter ``type``, or None.

    Returns:
        ``type`` when given, else ``classification`` when the project has it, else its first type.

    Raises:
        ProjectNotFound: (404) if ``type`` is not given and there is no such project.
    """
    return annotation_type or default_type(projects.get(project_id))


ProjectTypeDep = Annotated[str, Depends(annotation_type_of)]


class TaskOut(BaseModel):
    """A task with its counts: ``labeled`` and ``references`` are in the annotation type asked for.

    ``references`` counts the images that keep a hidden reference label: they measure the model and are not
    work to be done, so a progress bar counts ``labeled`` against ``images - references``.
    """

    id: int
    name: str
    created: str
    job_size: int | None
    open: bool
    incomplete: bool
    images: int
    jobs: int
    labeled: int
    references: int = 0
    notes: int = 0


class TaskListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/tasks``: the tasks in creation order."""

    tasks: list[TaskOut]


class JobCountOut(BaseModel):
    """A job of a task.

    ``first`` and ``last`` are positions in the task, from 1; ``notes`` counts open notes; ``state`` is what
    the person marked (``new``, ``in_progress`` or ``done``).
    """

    n: int
    first: int
    last: int
    images: int
    labeled: int
    references: int = 0
    notes: int = 0
    state: JobState = "new"


class JobListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/tasks/{tid}/jobs``: the jobs of a task with their progress."""

    task: int
    job_size: int | None
    type: str
    jobs: list[JobCountOut]


class TaskPatch(Strict):
    """Body of ``PATCH /api/projects/{id}/tasks/{tid}``: only the fields given change."""

    name: str | None = None
    open: bool | None = None


class DeletedOut(BaseModel):
    """Answer of ``DELETE /api/projects/{id}/tasks/{tid}``: how many images went with the task."""

    deleted: int


class ImpactOut(BaseModel):
    """What deleting something takes with it, for the confirmation.

    ``images`` and, over every annotation type, the ``labels`` (a class or objects), ``references`` (kept to
    measure) and ``suggestions`` of those images. ``busy`` says why the project cannot lose images now (the
    kinds of its running jobs, ``import``, ``export``, joined by a comma) or is None, so the interface can
    refuse before asking for a confirmation. For the whole project ``images`` also counts the images of its
    image trash (a delete for good frees their files too), ``trashed`` says how many of them are there, and
    ``kept`` counts the images whose files stay because another project or a trash lists them.
    """

    images: int
    labels: int
    references: int
    suggestions: int
    busy: str | None = None
    kept: int = 0
    trashed: int = 0


def impact_out(project_id: str, image_ids: Collection[str], labels: Labels, projects: Projects) -> ImpactOut:
    """Count what the removal of some images takes, and say whether the project is busy.

    Args:
        project_id: the project id.
        image_ids: the images.
        labels: the label store.
        projects: the project store (it knows what keeps the project busy).

    Returns:
        The counts and the reason the project is busy, if any.
    """
    counts = labels.count_for(project_id, image_ids)
    return ImpactOut(
        images=len(image_ids),
        labels=counts.labels,
        references=counts.references,
        suggestions=counts.suggestions,
        busy=projects.busy_reason(project_id),
    )


def task_out(
    task: Task,
    labeled: Collection[str],
    references: Collection[str] | None = None,
    notes: Mapping[str, int] | None = None,
) -> TaskOut:
    """Turn a task of the domain into its JSON shape.

    Args:
        task: the task.
        labeled: the ids of the images that have a label in the annotation type.
        references: the ids of the images that keep a hidden reference label (none when not given).
        notes: how many open notes each image has in the annotation type (none when not given).

    Returns:
        The response model.
    """
    return TaskOut(
        id=task.id,
        name=task.name,
        created=task.created,
        job_size=task.job_size,
        open=task.open,
        incomplete=task.incomplete,
        images=len(task.images),
        jobs=len(jobs_of(task)),
        labeled=sum(1 for item in task.images if item in labeled),
        references=sum(1 for item in task.images if item in (references or ())),
        notes=sum((notes or {}).get(item, 0) for item in task.images),
    )


@router.get("/projects/{project_id}/tasks")
def list_tasks(
    project_id: str,
    tasks: TasksDep,
    labels: LabelsDep,
    notes: NotesDep,
    annotation_type: ProjectTypeDep,
) -> TaskListOut:
    """List the tasks of a project; the first read of a project made before tasks existed makes ``Task 1``.

    Open tasks that got no batch for 30 minutes were cut off: they are closed and marked ``incomplete``.

    Args:
        project_id: the project id.
        tasks: the task store.
        labels: the label store.
        notes: the note store.
        annotation_type: the query parameter ``type``: whose labels give ``labeled`` and whose open notes
            give ``notes`` (the default type of the project when not given).

    Returns:
        The tasks in creation order, each with its image, job, labelled and open note counts.
    """
    tasks.close_stale(project_id, STALE_UPLOAD_SECONDS)
    labeled = labels.labeled_ids(project_id, annotation_type)
    references = labels.reference_ids(project_id, annotation_type)
    found = notes.open_images(project_id, annotation_type)
    return TaskListOut(tasks=[task_out(task, labeled, references, found) for task in tasks.load(project_id)])


@router.post("/projects/{project_id}/tasks", status_code=status.HTTP_202_ACCEPTED)
def create_task(
    project_id: str,
    images: ImagesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
    files: Annotated[list[UploadFile], File()],
    name: Annotated[str | None, Form()] = None,
    job_size: Annotated[str | None, Form()] = None,
    detect_masks: Annotated[bool, Form()] = True,
    paths: Annotated[list[str] | None, Form()] = None,
    keep_open: Annotated[bool, Form(alias="open")] = False,
) -> JobOut:
    """Create a task from images sent by the browser (the same upload as ``POST .../images/upload``).

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store.
        files: the uploaded files.
        name: the name of the task (default ``Task <n>``).
        job_size: images per job (1 to 100000; empty is one job with every image).
        detect_masks: a mask is only paired with an image of the same request.
        paths: one relative path per file, in the same order.
        keep_open: the form field ``open``: leave the task open for the next batch of the upload.

    Returns:
        The queued ``import_images`` job (202); its result has ``task``, the new task.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
    """
    target = tasks.target(project_id, name, parse_job_size(job_size), None, keep_open)
    return queue_upload(project_id, images, scheduler, files, detect_masks, paths or [], target)


@router.get("/projects/{project_id}/tasks/{task_id}")
def get_task(
    project_id: str,
    task_id: int,
    tasks: TasksDep,
    labels: LabelsDep,
    annotation_type: ProjectTypeDep,
) -> TaskOut:
    """Read one task.

    Args:
        project_id: the project id.
        task_id: the task id.
        tasks: the task store.
        labels: the label store.
        annotation_type: the query parameter ``type``: whose labels give ``labeled``.

    Returns:
        The task; 404 ``task_not_found``.
    """
    task = tasks.get(project_id, task_id)
    return task_out(
        task,
        labels.labeled_ids(project_id, annotation_type),
        labels.reference_ids(project_id, annotation_type),
    )


@router.patch("/projects/{project_id}/tasks/{task_id}")
def patch_task(
    project_id: str,
    task_id: int,
    body: TaskPatch,
    tasks: TasksDep,
    labels: LabelsDep,
    annotation_type: ProjectTypeDep,
) -> TaskOut:
    """Rename a task, or close it (``open: false``, which ends a batched upload).

    Args:
        project_id: the project id.
        task_id: the task id.
        body: ``name`` (the new name) and ``open`` (``false`` closes the task; ``true`` is only accepted for a
            task that is still open, since the images of a closed task are fixed).
        tasks: the task store.
        labels: the label store.
        annotation_type: the query parameter ``type``: whose labels give ``labeled``.

    Returns:
        The task after the change.

    Raises:
        TaskNotFound: (404) if the project has no such task.
        TaskNameTaken: (409) if another task has the new name.
        TaskClosed: (409) for ``open: true`` on a closed task.
    """
    if body.open:
        tasks.ensure_open(project_id, task_id)
    if body.name is not None:
        tasks.rename(project_id, task_id, body.name)
    if body.open is False:
        tasks.close(project_id, task_id)
    return task_out(
        tasks.get(project_id, task_id),
        labels.labeled_ids(project_id, annotation_type),
        labels.reference_ids(project_id, annotation_type),
    )


@router.delete("/projects/{project_id}/tasks/{task_id}")
def delete_task(
    project_id: str,
    task_id: int,
    tasks: TasksDep,
    trash: ImageTrashDep,
    confirm: Annotated[int | None, Query(ge=0)] = None,
) -> DeletedOut:
    """Delete a task and move its images to the trash of the project (they can be restored there).

    Args:
        project_id: the project id.
        task_id: the task id.
        tasks: the task store.
        trash: the image trash.
        confirm: the number of images of the task (the person saw it in the confirmation).

    Returns:
        How many images went to the trash.

    Raises:
        TaskNotFound: (404) if the project has no such task.
        TaskNotEmptyConfirm: (409) if ``confirm`` is missing or is not the number of images the task has now
            (``params.images`` has it).
        ProjectBusy: (409) if a job is using the project.
    """
    return DeletedOut(deleted=tasks.delete(project_id, task_id, confirm, trash.move))


@router.get("/projects/{project_id}/impact")
def project_impact(project_id: str, images: ImagesDep, labels: LabelsDep, projects: ProjectsDep) -> ImpactOut:
    """Count what deleting the whole project would take (images, labels, references and suggestions).

    The images of the project's image trash count too (``trashed`` of them): a delete for good frees their
    files as well. The images whose files another project or a trash lists are counted apart (``kept``):
    their files stay.

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        projects: the project store.

    Returns:
        The counts; 404 ``project_not_found``.
    """
    active = list(images.load(project_id))
    listed = set(active)
    trashed = [item for item in read_trash(projects.path_of(project_id)) if item not in listed]
    ids = [*active, *trashed]
    found = impact_out(project_id, ids, labels, projects)
    return found.model_copy(update={"kept": images.kept_by_others(project_id, ids), "trashed": len(trashed)})


@router.get("/projects/{project_id}/tasks/{task_id}/impact")
def task_impact(
    project_id: str,
    task_id: int,
    tasks: TasksDep,
    labels: LabelsDep,
    projects: ProjectsDep,
    job: Annotated[int | None, Query(ge=1)] = None,
) -> ImpactOut:
    """Count what deleting a task, or one of its jobs (``?job=``), would take.

    Args:
        project_id: the project id.
        task_id: the task id.
        tasks: the task store.
        labels: the label store.
        projects: the project store.
        job: the job number from 1; the whole task when not given.

    Returns:
        The counts; 404 ``task_not_found`` or ``task_job_not_found``.
    """
    return impact_out(project_id, tasks.image_ids(project_id, task_id, job), labels, projects)


@router.delete("/projects/{project_id}/tasks/{task_id}/jobs/{number}")
def delete_task_job(
    project_id: str,
    task_id: int,
    number: int,
    tasks: TasksDep,
    trash: ImageTrashDep,
    confirm: Annotated[int | None, Query(ge=0)] = None,
) -> DeletedOut:
    """Move the images of one job of a task to the trash (the later jobs move up by one number).

    Args:
        project_id: the project id.
        task_id: the task id.
        number: the job number from 1.
        tasks: the task store.
        trash: the image trash.
        confirm: the number of images of the job (the person saw it in the confirmation).

    Returns:
        How many images went to the trash.

    Raises:
        TaskNotFound: (404) if the project has no such task.
        TaskJobNotFound: (404) if the task has no such job.
        JobNotEmptyConfirm: (409) if ``confirm`` is missing or is not the number of images the job has now.
        ProjectBusy: (409) if a job of the queue is using the project.
    """
    return DeletedOut(deleted=tasks.delete_job(project_id, task_id, number, confirm, trash.move))


@router.get("/projects/{project_id}/tasks/{task_id}/jobs")
def list_task_jobs(
    project_id: str,
    task_id: int,
    tasks: TasksDep,
    labels: LabelsDep,
    projects: ProjectsDep,
    notes: NotesDep,
    annotation_type: ProjectTypeDep,
) -> JobListOut:
    """List the jobs of a task with their progress in an annotation type (from the label index).

    Args:
        project_id: the project id.
        task_id: the task id.
        tasks: the task store.
        labels: the label store.
        projects: the project store.
        notes: the note store.
        annotation_type: the query parameter ``type``: whose labels give ``labeled`` and whose open notes
            give ``notes``.

    Returns:
        The jobs in order: their positions in the task, images, labelled images, open notes and state.
    """
    projects.get(project_id)
    task = tasks.get(project_id, task_id)
    counts = job_counts(
        task,
        labels.labeled_ids(project_id, annotation_type),
        labels.reference_ids(project_id, annotation_type),
    )
    found = notes.open_images(project_id, annotation_type)
    per_job = [sum(found.get(image, 0) for image in job.images) for job in jobs_of(task)]
    return JobListOut(
        task=task.id,
        job_size=task.job_size,
        type=annotation_type,
        jobs=[
            JobCountOut(
                n=item.n,
                first=item.first,
                last=item.last,
                images=item.images,
                labeled=item.labeled,
                references=item.references,
                notes=open_notes,
                state=item.state,
            )
            for item, open_notes in zip(counts, per_job, strict=True)
        ],
    )
