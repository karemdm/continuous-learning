"""The ``import_tracks`` job: the apply of the import of a track file (MOT, CVAT for video).

The route (or the command) checks the file, finds its video and creates the classes at once
(``track_import.prepare_tracks``), so a refused import changes nothing; the job then sets the boxes of the
frames a chunk at a time (``track_import.apply_tracks``), tells the frames done and stops between two chunks
when it is cancelled, keeping what it wrote. It adds no image, so it is not an ``import_images`` job.

The job is made again like the other jobs (``core/restart.py``): from the same file, with the class each name
went to (the classes made the first time are not made again), so a second pass sets the same boxes.
"""

from collections.abc import Mapping, Sequence
from functools import partial

from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.importing.classification.labeled_plan import ClassChoice
from continuous_learning.data.importing.detection.track_import import (
    TrackPlan,
    apply_tracks,
    plan_tracks,
    prepare_tracks,
)
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.classes import Classes, find
from continuous_learning.projects.project_models import DETECTION, require_type

IMPORT_TRACKS = "import_tracks"
RESUME_TRACKS = "data.import_tracks"  # how ``resume_import_tracks`` is named in the ``Resume`` of its job


def run_import_tracks(labels: Labels, plan: TrackPlan, context: JobContext) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        labels: the label store.
        plan: what to write.
        context: the job context.

    Returns:
        The result of ``track_import.apply_tracks``.
    """
    return apply_tracks(labels, plan, context.progress, context.cancelled)


def queue_tracks(scheduler: Scheduler, labels: Labels, plan: TrackPlan, path: str, complete: bool) -> Job:
    """Queue the job that writes a plan.

    Args:
        scheduler: the job queue.
        labels: the label store.
        plan: what to write.
        path: the file or folder, as typed (what the job is made again from).
        complete: True when the file lists every object of its frames.

    Returns:
        The queued job.
    """
    params: dict[str, str | int] = {
        "type": plan.annotation_type,
        "format": plan.format,
        "path": path,
        "video": plan.target.video,
        "video_name": plan.target.name,
        "frames": len(plan.wanted),
    }
    resume = Resume(
        RESUME_TRACKS,
        {
            "project_id": plan.project_id,
            "path": path,
            "annotation_type": plan.annotation_type,
            "by_name": dict(plan.by_name),
            "created": list(plan.created),
            "complete": complete,
        },
    )
    run = partial(run_import_tracks, labels, plan)
    return scheduler.submit(IMPORT_TRACKS, run, plan.project_id, params, resume=resume)


def submit_import_tracks(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    classes: Classes,
    project_id: str,
    path: str,
    choices: Sequence[ClassChoice],
    *,
    complete: bool = True,
    annotation_type: str = DETECTION,
) -> Job:
    """Check a track file, create its new classes and queue the job that sets its boxes.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        classes: the classes of the workspace.
        project_id: the project id.
        path: the file or folder, as typed (see ``track_import.read_track_file``).
        choices: what to do with each class name of the file (a name without a choice is ignored).
        complete: True when the file lists every object of the frames it gives boxes.
        annotation_type: the annotation type of boxes the boxes go to.

    Returns:
        The queued job.

    Raises:
        The errors of ``track_import.prepare_tracks``.
    """
    plan = prepare_tracks(
        images, classes, project_id, path, choices, complete=complete, annotation_type=annotation_type
    )
    return queue_tracks(scheduler, labels, plan, path, complete)


def resume_import_tracks(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    *,
    project_id: str,
    path: str,
    annotation_type: str,
    by_name: Mapping[str, str | None],
    created: Sequence[str],
    complete: bool,
) -> Job:
    """Make the import of a track file again after a restart or a cancel.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project.
        path: the file or folder, as typed.
        annotation_type: the annotation type of boxes.
        by_name: the class each normalized name went to (None for an ignored one).
        created: the names of the classes the first pass made.
        complete: True when the file lists every object of its frames.

    Returns:
        The job, made again with its id (``Scheduler.remakes``).

    Raises:
        ClassNotFound: if a class of ``by_name`` was deleted meanwhile (nothing is queued).
        The errors of ``track_import.plan_tracks``.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    ensure_box_type(annotation_type)
    for class_id in {value for value in by_name.values() if value}:  # not an ignored name
        find(project, class_id, annotation_type)
    plan = plan_tracks(
        images,
        project_id,
        path,
        dict(by_name),
        created=created,
        complete=complete,
        annotation_type=annotation_type,
    )
    return queue_tracks(scheduler, labels, plan, path, complete)
