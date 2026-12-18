"""Follow a job of the queue from the terminal: the same progress and errors the interface shows."""

import sys
import time
from typing import Any

from continuous_learning.cli_api.transport import Transport
from continuous_learning.core.errors import message, texts

POLL_SECONDS = 0.5
FINISHED = ("done", "failed", "cancelled")
STATE_WORDS = {"queued": "waiting", "done": "done", "failed": "failed", "cancelled": "cancelled"}


def kind_name(kind: str) -> str:
    """Name a kind of job as the activity of the app does.

    Args:
        kind: the kind of the job, for example ``import_images``.

    Returns:
        The name of the activity, for example ``Importing images``; the kind in words when the app has
        no name.
    """
    return texts("en").get(f"ui.activity.kind.{kind}") or kind.replace("_", " ").capitalize()


# The units a reader cannot tell from the step, so the line names them.
NAMED_UNITS = ("batches", "steps")


def progress_line(job: dict[str, Any]) -> str:
    """Write the progress of a job in one line.

    Args:
        job: a job as ``GET /api/jobs/{id}`` gives it.

    Returns:
        The name of the activity, then the state when it waits or ended, else the step and ``done of total``
        when the job counts: ``Importing images: 12 of 16`` (``Learning: 3 of 40 batches`` when the unit is
        not told by the step).
    """
    name = kind_name(job["kind"])
    if job["state"] in STATE_WORDS:
        return f"{name}: {STATE_WORDS[job['state']]}"
    progress = job["progress"]
    parts = []
    if progress.get("phase"):
        phase = str(progress["phase"])
        parts.append(texts("en").get(f"ui.activity.phase.{phase}") or phase.replace("_", " "))
    if progress.get("total"):
        unit = f" {progress['unit']}" if progress.get("unit") in NAMED_UNITS else ""
        parts.append(f"{progress['done']} of {progress['total']}{unit}")
    return f"{name}: {', '.join(parts)}" if parts else name


def wait_for_job(transport: Transport, job: dict[str, Any]) -> dict[str, Any]:
    """Poll a job until it ends, writing each change of its progress to stderr.

    A job that queues a next one when it ends (the embedding before a learning) is followed too.

    Args:
        transport: the connection to the API.
        job: the queued job, as the route answered.

    Returns:
        The last job that ran: the one that failed or was cancelled, else the last one of the chain.
    """
    shown = ""
    while True:
        job = transport.call("GET", f"/api/jobs/{job['id']}")
        line = progress_line(job)
        if line != shown:
            print(line, file=sys.stderr)
            shown = line
        if job["state"] in FINISHED:
            break
        time.sleep(POLL_SECONDS)
    following = (job.get("result") or {}).get("next_job")
    if job["state"] == "done" and following:
        return wait_for_job(transport, {"id": following})
    return job


def job_failed(job: object) -> bool:
    """Tell whether a result is a job that did not end well.

    Args:
        job: what a command got (a job, or any other answer).

    Returns:
        True for a job that failed or was cancelled.
    """
    return isinstance(job, dict) and job.get("state") in ("failed", "cancelled")


def job_text(job: object) -> str:
    """Write the end of a job for the plain output.

    Args:
        job: the job that ended.

    Returns:
        The name of the activity, its state and the id of the job, then the text of the error when there
        is one.
    """
    assert isinstance(job, dict)
    line = f"{kind_name(job['kind'])}: {STATE_WORDS.get(job['state'], job['state'])} (job {job['id']})"
    if not job.get("error_code"):
        return line
    return f"{line}\n{message(job['error_code'], job.get('error_params') or {}, 'en')}"
