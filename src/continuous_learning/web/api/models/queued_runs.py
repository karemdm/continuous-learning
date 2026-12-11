"""The learnings of a type still waiting in the queue, as rows of the Runs list.

A learning writes its run log only when it starts, so a queued one has no run yet. The Runs list shows it on
top with the state ``queued`` (no number: the number is given when it starts), so it can be removed from the
queue there; removing it leaves the labels and the suggestions as they are.
"""

from typing import Any

from continuous_learning.core.scheduler import QUEUED, Job
from continuous_learning.ml.core.train_run import TRAIN
from continuous_learning.ml.learning.learn import LEARN
from continuous_learning.ml.versions.versions import FINETUNE_RUN, MEMORY_RUN, TRAIN_ORIGIN

# the jobs that write a run, and the kind of that run
RUN_KINDS: dict[str, str] = {TRAIN: FINETUNE_RUN, LEARN: MEMORY_RUN}


def queued_row(job: Job, place: int) -> dict[str, Any]:
    """Describe a queued learning the way the Runs list reads a run.

    Args:
        job: the queued job.
        place: its place in the line of its lane (1 starts next).

    Returns:
        ``job``, ``seq`` (None), ``kind``, ``type``, ``family``, ``variant``, ``origin``, ``state``
        (``queued``), ``place``, ``queued`` (the time it was submitted), ``history`` (empty) and ``resumed``.
    """
    params = job.params
    return {
        "job": job.id,
        "seq": None,
        "kind": RUN_KINDS[job.kind],
        "type": params.get("type"),
        "family": params.get("family"),
        "variant": params.get("variant"),
        "origin": params.get("origin", TRAIN_ORIGIN),
        "state": QUEUED,
        "place": place,
        "queued": job.created,
        "history": [],
        "resumed": job.resumed,
    }


def place_in_line(job: Job, line: list[Job]) -> int:
    """Tell the place of a queued job in the line of its lane: 1 plus the queued jobs submitted before it.

    Args:
        job: the queued job.
        line: every job of the queue, of every project, newest first.

    Returns:
        The place, 1 for the job that starts next in its lane.
    """
    ids = [other.id for other in line]
    ahead = line[ids.index(job.id) + 1 :] if job.id in ids else []
    return 1 + sum(1 for other in ahead if other.state == QUEUED and other.lane == job.lane)


def queued_rows(
    jobs: list[Job], annotation_type: str, logged: set[str], line: list[Job]
) -> list[dict[str, Any]]:
    """Give the learnings of a type that wait in the queue and have no run log yet, newest first.

    Args:
        jobs: the jobs of the project, newest first.
        annotation_type: the annotation type.
        logged: the jobs that already have a run log.
        line: every job of the queue, of every project, newest first (the place of each learning).

    Returns:
        One row per queued learning (see ``queued_row``).
    """
    return [
        queued_row(job, place_in_line(job, line))
        for job in jobs
        if job.state == QUEUED
        and job.kind in RUN_KINDS
        and job.params.get("type") == annotation_type
        and job.id not in logged
    ]
