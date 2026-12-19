"""Clear the weights no version needs when a learning ends, if the person turned that setting on.

The scheduler calls ``clear_after_learning`` for every job that ends. It acts only for a learning job that
finished well (a memory learning, a training or an anomaly learning), only when the setting
``clear_weights_after_learning`` is on, and only while the queue is idle: when another job is queued or
running nothing is cleared (the next learning tries again). The rule of what is in use is the one of
``ml/core/cleanup.py``.
"""

from pathlib import Path

from continuous_learning.core.app_settings import AppSettings
from continuous_learning.core.errors_projects import CacheBusy
from continuous_learning.core.job import DONE, Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.data.media.images import Images
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core import cleanup
from continuous_learning.ml.core.train_run import TRAIN
from continuous_learning.ml.learning.learn import LEARN

LEARNING_KINDS = frozenset({LEARN, TRAIN})


def clear_after_learning(
    settings: AppSettings,
    scheduler: Scheduler,
    workspace_root: Path,
    images: Images,
    families: Families,
    job: Job,
) -> None:
    """Clear the weights no version needs after a learning, when the setting is on.

    Args:
        settings: the settings of the workspace.
        scheduler: the job queue.
        workspace_root: the workspace.
        images: the image store.
        families: the family catalogue.
        job: the job that just ended.
    """
    if job.state != DONE or job.kind not in LEARNING_KINDS or not settings.clear_weights_after_learning():
        return
    try:
        cleanup.clear_weights(scheduler, workspace_root, images, families)
    except CacheBusy:  # another job is active: a later learning clears them
        return
