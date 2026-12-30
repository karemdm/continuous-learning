"""The health job: measure the images of a project that have no health measures yet (one decode each).

It runs in the scan lane of the queue, beside the light lane, so the scan the app starts by itself when
Curation opens never holds up an import or another job a person asked for. It saves its progress every
``SAVE_EVERY`` images, or every twentieth of the run when that is more (each save writes the measures of the
whole project, so a save every 50 images of a big set would cost more than the measuring; a cancelled or
interrupted run keeps what it measured up to the last save) and skips every image that already has measures by
the current rule, so a rerun only reads the new ones (and, once, the ones measured by an older rule).

The images are measured by a small pool of threads (the work is hashing and decoding, which release the GIL),
and the results are taken in order, so the progress, the saves and the cancel are those of one thread. While a
heavy job runs (training, a fit, a prediction) the pool is used by one image at a time: the scan never takes
cores from it.
"""

from collections import deque
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import closing
from functools import partial

from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import SCAN, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.image_parallel import worker_count
from continuous_learning.data.media.images import Images
from continuous_learning.ml.curation.health import is_current, measure_image, read_health, write_health
from continuous_learning.projects.image_records import ImageRecord

HEALTH_JOB = "curation_health"
RESUME_HEALTH = "curation.health"  # how ``submit_health`` is named in the ``Resume`` of its job
SAVE_EVERY = 50  # the fewest images between two saves
SAVES = 20  # about how many saves a run of many images makes


def measured_in_order(
    images: Images, records: Mapping[str, ImageRecord], todo: Sequence[str], context: JobContext
) -> Generator[tuple[str, JsonObject]]:
    """Measure the images with a few threads and give each one's measures in the order of ``todo``.

    At most ``worker_count()`` images are being measured at once, and only one while a heavy job runs (checked
    before each image is handed out); the images handed out and not taken yet are dropped on a stop.

    Args:
        images: the image store.
        records: the records of the project.
        todo: the ids to measure, in order.
        context: the job context (it tells whether a heavy job runs).

    Yields:
        The id and the measures of each image, in order.
    """
    workers = worker_count()
    upcoming = iter(todo)
    pending: deque[tuple[str, Future[JsonObject]]] = deque()
    with ThreadPoolExecutor(workers, thread_name_prefix="health") as pool:
        try:
            while True:
                window = 1 if context.device_busy() else workers
                while len(pending) < window and (image_id := next(upcoming, None)) is not None:
                    path = images.original_path(image_id, records[image_id].extension)
                    pending.append((image_id, pool.submit(measure_image, path, image_id)))
                if not pending:
                    return
                image_id, future = pending.popleft()
                yield image_id, future.result()
        finally:
            for _, future in pending:
                future.cancel()  # not started; the running ones end before the pool closes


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
    with closing(measured_in_order(images, records, todo, context)) as measuring:
        for number, (image_id, measured) in enumerate(measuring, start=1):
            if context.cancelled():
                cancelled = True
                break
            measures[image_id] = measured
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
