"""The health job: measure the images of a project that have no health measures yet (one decode each).

It runs in the scan lane of the queue, beside the light lane, so the scan the app starts by itself when Curation
opens never holds up an import or another job a person asked for. It saves its progress every ``SAVE_EVERY``
images, or every twentieth of the run when that is more (each save writes the measures of the whole project, so
a save every 50 images of a big set would cost more than the measuring; a cancelled or interrupted run keeps what
it measured up to the last save) and skips every image that already has measures by the current rule, so a rerun
only reads the new ones (and, once, the ones measured by an older rule).
"""

from functools import partial

from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import SCAN, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.ml.curation.health import is_current, measure_image, read_health, write_health

HEALTH_JOB = "curation_health"
RESUME_HEALTH = "curation.health"  # how ``submit_health`` is named in the ``Resume`` of its job
SAVE_EVERY = 50  # the fewest images between two saves
SAVES = 20  # about how many saves a run of many images makes


def run_health(images: Images, project_id: str, context: JobContext) -> JsonObject:
    """Measure the images that have no measures yet, or measures by an older rule.

    Args:
        images: the image store.
        project_id: the project.
        context: the job context (progress over every image of the project, those measured already as
            ``kept``, and cancellation).

    Returns:
        ``measured`` (this run), ``total`` (images of the project) and ``cancelled``.
    """
    folder = images.projects.path_of(project_id)
    measures = dict(read_health(folder))  # the read is shared: this run adds to a copy
    records = images.load(project_id)
    todo = [item for item in records if item not in measures or not is_current(measures[item])]
    before = len(records) - len(todo)  # measured already: by an earlier run, or before a stop or a cancel
    save_every = max(SAVE_EVERY, len(todo) // SAVES)
    done = saved = 0
    cancelled = False
    for number, image_id in enumerate(todo, start=1):
        if context.cancelled():
            cancelled = True
            break
        record = records[image_id]
        measures[image_id] = measure_image(images.original_path(image_id, record.extension), image_id)
        done = number
        context.progress(before + number, len(records), "images", kept=before)
        if number % save_every == 0:
            write_health(folder, measures)
            saved = number
    if done > saved:
        write_health(folder, measures)
    return {"measured": done, "total": len(records), "cancelled": cancelled}


def submit_health(scheduler: Scheduler, images: Images, project_id: str, by_app: bool = False) -> Job:
    """Queue the health job, or follow the one that is already waiting or running.

    Args:
        scheduler: the job queue.
        images: the image store.
        project_id: the project.
        by_app: True when the app queues it by itself for images it never measured, not a person
            (``by_app`` in its params, which Activity shows); a waiting or running job is followed either way.

    Returns:
        The job.

    Raises:
        ProjectNotFound: if there is no such project.
    """
    images.projects.get(project_id)
    return scheduler.submit_once(
        HEALTH_JOB,
        partial(run_health, images, project_id),
        project_id,
        {"by_app": 1} if by_app else {},
        lane=SCAN,
        same={},
        resume=Resume(RESUME_HEALTH, {"project_id": project_id, "by_app": by_app}),
    )
