"""``continuous-learning export --results``: the model's answers, and ``--run-on`` a folder of new images.

``--run-on`` imports the folder into a new task, has the current version answer the new images and exports the
answers of that task, in one command. A version that answers new images (fine-tuned, boxes, shapes) runs on
them; a version of the memory family, and the anomaly type, answer through a learn round from the same
examples: it adds a version and makes it current, so its answers become the suggestions that are exported.
"""

import argparse
import sys
from typing import Any

from continuous_learning.cli_api.jobs import job_failed, wait_for_job
from continuous_learning.cli_api.transport import ApiError, Transport

ANOMALY = "anomaly"
LEARN_INSTEAD = "model_not_predictable"  # a version of the memory family: learn again instead


def results_body(args: argparse.Namespace, task: int | None) -> dict[str, object]:
    """Build the body of the export of the answers.

    Args:
        args: the parsed options.
        task: the task to export, or None for all the images.

    Returns:
        ``folder``, ``type`` and, when given, ``task`` and ``tag``.
    """
    body: dict[str, object] = {"folder": str(args.folder.resolve()), "type": args.type}
    if task is not None:
        body["task"] = task
    if args.tag is not None:
        body["tag"] = args.tag
    return body


def import_task(transport: Transport, args: argparse.Namespace) -> dict[str, Any]:
    """Import the folder of ``--run-on`` into a new task and wait for it.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The import job when it ended (its result has the ``task``).
    """
    body = {"path": str(args.run_on.resolve()), "task_name": args.run_on.name or "Run"}
    job = transport.call("POST", f"/api/projects/{args.project}/images/import-folder", body)
    assert isinstance(job, dict)
    return wait_for_job(transport, job)


def answer_new_images(transport: Transport, args: argparse.Namespace) -> dict[str, Any]:
    """Have the current version answer the images nobody labelled, or learn again when it cannot.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job that wrote the answers, when it ended.
    """
    base = f"/api/projects/{args.project}/types/{args.type}"
    if args.type != ANOMALY:
        try:
            job = transport.call("POST", f"{base}/predict", {})
            assert isinstance(job, dict)
            return wait_for_job(transport, job)
        except ApiError as error:
            if error.code != LEARN_INSTEAD:
                raise
    print("This version answers new images through a learn round; learning again.", file=sys.stderr)
    job = transport.call("POST", f"{base}/learn", {"again": True})
    assert isinstance(job, dict)
    learned = wait_for_job(transport, job)
    number = (learned.get("result") or {}).get("model")
    if job_failed(learned) or number is None:
        return learned
    print(f"Version {number} learned from the same examples; it is now current.", file=sys.stderr)
    applied = transport.call("POST", f"{base}/models/{number}/current", {})
    assert isinstance(applied, dict)
    return learned if applied.get("job") is None else wait_for_job(transport, applied["job"])


def export_results(transport: Transport, args: argparse.Namespace) -> object:
    """Queue the export of the answers, after running the version on ``--run-on`` when given.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The export job when it ended (as queued with ``--no-wait``), or the import or answering job that
        did not end well.
    """
    task = args.task
    if args.run_on is not None:
        imported = import_task(transport, args)
        if job_failed(imported):
            return imported
        task = int(imported["result"]["task"]["id"])
        answered = answer_new_images(transport, args)
        if job_failed(answered):
            return answered
    job = transport.call("POST", f"/api/projects/{args.project}/export/results", results_body(args, task))
    assert isinstance(job, dict)
    return job if args.no_wait else wait_for_job(transport, job)


def results_text(job: dict[str, Any]) -> str:
    """Write the counts of an export of answers.

    Args:
        job: the export job that ended.

    Returns:
        A line with the images whose answer was written and, when there are, those without one and those kept
        to measure that were left out; empty for another job.
    """
    result = job.get("result")
    if not isinstance(result, dict) or result.get("layout") != "results":
        return ""
    counts = result.get("counts", {})
    parts = [f"{counts.get('images', 0)} answers written"]
    if counts.get("without_answer"):
        parts.append(f"{counts['without_answer']} without an answer")
    if counts.get("kept_to_measure_left_out"):
        parts.append(f"{counts['kept_to_measure_left_out']} kept to measure left out")
    return ", ".join(parts) + "."
