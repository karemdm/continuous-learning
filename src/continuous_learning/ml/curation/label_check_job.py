"""The label check job: check the labels of a large type in the light lane and store the result.

A type with up to ``INLINE_MAX`` labelled images is checked within the request that asks (a few seconds at
most). Above that the request answers with the stored check, if any, and queues this job, which writes the
new one (``label_check_store.py``); Curation follows the job and reads the check again when it ends. A
cancelled job writes nothing.
"""

from functools import partial

from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import LIGHT, Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.curation.label_check_store import check_inputs, run_check

LABEL_CHECK_JOB = "curation_label_check"
RESUME_LABEL_CHECK = "curation.label_check"  # how ``submit_label_check`` is named in its ``Resume``
INLINE_MAX = 5000  # labelled images checked within a request


class CheckCancelled(Exception):
    """Raised by the progress of a label check to stop it when the job is cancelled."""


def report_progress(context: JobContext, done: int, total: int) -> None:
    """Report how far the check is, and stop it when the job is cancelled.

    Args:
        context: the job context.
        done: the images voted so far.
        total: the images to vote.

    Raises:
        CheckCancelled: if the job was asked to stop.
    """
    if context.cancelled():
        raise CheckCancelled
    context.progress(done, total, "images")


def run_label_check(
    images: Images, labels: Labels, project_id: str, annotation_type: str, context: JobContext
) -> JsonObject:
    """Check the labels of a type and store the result.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        context: the job context (progress and cancellation).

    Returns:
        ``checked`` and ``suspects`` (how many), and ``cancelled``.
    """
    inputs = check_inputs(images, labels, project_id, annotation_type)
    if inputs is None:
        return {"checked": 0, "suspects": 0, "cancelled": False}
    try:
        stored = run_check(images, project_id, annotation_type, inputs, partial(report_progress, context))
    except CheckCancelled:
        return {"checked": 0, "suspects": 0, "cancelled": True}
    return {"checked": stored.check.checked, "suspects": len(stored.check.suspects), "cancelled": False}


def submit_label_check(
    scheduler: Scheduler, images: Images, labels: Labels, project_id: str, annotation_type: str
) -> Job:
    """Queue the label check of a type, or follow the one that is already waiting or running.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The job.
    """
    params = {"type": annotation_type}
    run = partial(run_label_check, images, labels, project_id, annotation_type)
    resume = Resume(RESUME_LABEL_CHECK, {"project_id": project_id, "annotation_type": annotation_type})
    return scheduler.submit_once(LABEL_CHECK_JOB, run, project_id, params, lane=LIGHT, resume=resume)
