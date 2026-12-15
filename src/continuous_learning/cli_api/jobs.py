"""Follow a job of the queue from the terminal: the same progress and errors the interface shows."""

import sys
import time
from typing import Any

from continuous_learning.cli_api.transport import Transport

POLL_SECONDS = 0.5
FINISHED = ("done", "failed", "cancelled")


def progress_line(job: dict[str, Any]) -> str:
    """Write the progress of a job in one line.

    Args:
        job: a job as ``GET /api/jobs/{id}`` gives it.

    Returns:
        The kind, the state, the phase and ``done/total unit`` when the job counts.
    """
    progress = job["progress"]
    parts = [job["kind"], job["state"]]
    if progress.get("phase"):
        parts.append(str(progress["phase"]))
    if progress.get("total"):
        parts.append(f"{progress['done']}/{progress['total']} {progress.get('unit') or ''}".strip())
    return " ".join(parts)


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
        The id, the state and the error code when there is one.
    """
    assert isinstance(job, dict)
    line = f"{job['id']} {job['kind']} {job['state']}"
    return f"{line} ({job['error_code']})" if job.get("error_code") else line
