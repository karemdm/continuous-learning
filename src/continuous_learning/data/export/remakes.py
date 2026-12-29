"""Queue a dataset export again after a restart, from the arguments of its ``Resume`` (``core/restart.py``).

An export still waiting when the app stops waits again at the next start; one that had started goes on by
being written again from the start, since a stopped export takes back what it wrote (``files.roll_back``).
"""

from pathlib import Path

from continuous_learning.core.job import Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.dataset_export import submit_export
from continuous_learning.data.export.plan import ExportOptions, options_of
from continuous_learning.data.export.results import ResultOptions, submit_results
from continuous_learning.data.export.split import SplitOptions
from continuous_learning.data.export.training_set import submit_training_export
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.tasks import Tasks


def resume_dataset(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    tasks: Tasks,
    project_id: str,
    folder: str,
    options: JsonObject,
) -> Job:
    """Queue an export of the labels again (``dataset_export.submit_export``).

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project id.
        folder: the export folder.
        options: the ``ExportOptions``, as ``export_args`` gave them.

    Returns:
        The job.
    """
    chosen = options_of(ExportOptions, options)
    return submit_export(scheduler, images, labels, project_id, Path(folder), chosen, tasks, images.tags)


def resume_results(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    tasks: Tasks,
    project_id: str,
    folder: str,
    options: JsonObject,
) -> Job:
    """Queue an export of the answers again (``results.submit_results``).

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        tasks: the task store.
        project_id: the project id.
        folder: the export folder.
        options: the ``ResultOptions``, as ``export_args`` gave them.

    Returns:
        The job.
    """
    chosen = options_of(ResultOptions, options)
    return submit_results(scheduler, images, labels, project_id, Path(folder), chosen, tasks, images.tags)


def resume_training(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    folder: str,
    options: JsonObject,
    annotation_type: str,
    export_format: str,
    output: str,
) -> Job:
    """Queue an export of a training set again (``training_set.submit_training_export``).

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        folder: the export folder.
        options: the ``SplitOptions``, as ``export_args`` gave them.
        annotation_type: the annotation type exported.
        export_format: the format of boxes or masks, or empty.
        output: for polygons and masks, ``semantic`` or ``instance``.

    Returns:
        The job.
    """
    split = options_of(SplitOptions, options)
    return submit_training_export(
        scheduler, images, labels, project_id, Path(folder), annotation_type, split, export_format, output
    )
