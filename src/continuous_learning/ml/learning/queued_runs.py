"""The learnings of a type still waiting in the queue, as rows of the Runs list.

A learning writes its run log only when it starts, so a queued one has no run yet. The Runs list shows it on
top with the state ``queued`` (no number: the number is given when it starts), so it can be removed from the
queue there; removing it leaves the labels and the suggestions as they are.
"""

from typing import Any

from continuous_learning.core.job import QUEUED, RUNNING, Job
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


def old_attempts(jobs: list[Job], runs: list[dict[str, Any]]) -> set[str]:
    """Give the jobs whose run log is still the one of an attempt before a restart.

    A job found running when the app started again goes back to the queue and starts from the beginning, but
    its run log is only rewritten when the new attempt starts its work: until then the log still shows the
    epochs of the attempt that ended. The job tells: it was queued again, or it began after the log did.

    Args:
        jobs: the jobs of the project.
        runs: the run logs of the type.

    Returns:
        The ids of the jobs that were restarted and whose log is older than their current attempt.
    """
    started = {str(run.get("job")): str(run.get("started") or "") for run in runs}
    return {
        job.id
        for job in jobs
        if job.resumed > 0
        and job.id in started
        and (job.state == QUEUED or (job.state == RUNNING and started[job.id] < (job.started or "")))
    }


def forget_attempt(row: dict[str, Any]) -> dict[str, Any]:
    """Empty what a run row says of an attempt that ended with a restart (epochs, history, step).

    Args:
        row: a run row, or a run with its history.

    Returns:
        The row as the new attempt starts it: no epoch done, none counted, no step reached.
    """
    return {**row, "history": [], "epochs": 0, "step": None}


def embedding_starts(jobs: list[Job]) -> dict[str, str]:
    """Give when the embedding that came before each learning began.

    A learning by example waits for the images to be embedded, in a job of its own that queues the learning
    when it ends; the run log starts only at the learning, so its time would leave the embedding out.

    Args:
        jobs: the jobs of the project.

    Returns:
        By job id of a learning, the start of the job that queued it (the embedding).
    """
    return {
        str((job.result or {}).get("next_job")): job.started
        for job in jobs
        if job.started and (job.result or {}).get("next_job")
    }


def live_progress(jobs: list[Job]) -> dict[str, dict[str, Any]]:
    """Give how far each running learning is, as the Runs list reads it next to the run.

    A run by example has no epoch: the count of the job (images read, matched or predicted) and its time left
    are what its card can show while it runs.

    Args:
        jobs: the jobs of the project.

    Returns:
        By job id of a running job, ``progress`` (``{done, total, unit, phase, kept}``), ``eta_seconds`` (or
        None) and ``cancel_requested`` (a cancel was asked and the job has not stopped yet).
    """
    return {
        job.id: {
            "progress": {
                "done": job.done,
                "total": job.total,
                "unit": job.unit,
                "phase": job.phase,
                "kept": job.kept,
            },
            "eta_seconds": job.eta_seconds,
            "cancel_requested": job.cancel_requested,
        }
        for job in jobs
        if job.state == RUNNING
    }
