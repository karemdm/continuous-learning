"""``continuous-learning export --results``: the model's answers, and ``--run-on`` a folder of new images.

``--run-on`` imports the folder into a new task, has the current version answer the new images and exports the
answers of that task, in one command. A version that answers new images (fine-tuned, boxes, shapes) runs on
them; a version of the memory family, and the anomaly type, answer through a learn round from the same
examples. The learned version stays in the history and the current version stays the same: when a version is
current, the learned one writes its answers as suggestions for the export, and the current one is made
current again once the export ended (its answers come back on the images it answered; the new images keep
the answers of the learned version). With ``--no-wait`` the command then still waits for the export.
"""

import argparse
import sys
from typing import Any

from continuous_learning.cli_api.jobs import job_failed, wait_for_job
from continuous_learning.cli_api.runner import id_segment
from continuous_learning.cli_api.transport import ApiError, Transport

ANOMALY = "anomaly"
LEARN_INSTEAD = "model_not_predictable"  # a version that cannot answer by itself: learn again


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
    job = transport.call("POST", f"/api/projects/{id_segment(args.project)}/images/import-folder", body)
    assert isinstance(job, dict)
    return wait_for_job(transport, job)


def current_version(transport: Transport, base: str) -> int | None:
    """Read the current version of a type.

    Args:
        transport: the connection to the API.
        base: the path of the type in the API.

    Returns:
        The current version, None while no version was made current.
    """
    found = transport.call("GET", f"{base}/models/current")
    number = found.get("current") if isinstance(found, dict) else None
    return number if isinstance(number, int) else None


def make_current(transport: Transport, base: str, number: int) -> dict[str, Any] | None:
    """Make a version current and wait for the job that writes its answers as suggestions.

    Args:
        transport: the connection to the API.
        base: the path of the type in the API.
        number: the version.

    Returns:
        The job when it ended, None when the version writes nothing.
    """
    applied = transport.call("POST", f"{base}/models/{number}/current", {})
    assert isinstance(applied, dict)
    return None if applied.get("job") is None else wait_for_job(transport, applied["job"])


def learn_again(transport: Transport, base: str) -> tuple[dict[str, Any], int | None]:
    """Answer the new images through a learn round, keeping the current version.

    Args:
        transport: the connection to the API.
        base: the path of the type in the API.

    Returns:
        The job that wrote the answers when it ended, and the version to make current again after the
        export (None when nothing has to be put back).
    """
    print("This version answers new images through a learn round; learning again.", file=sys.stderr)
    previous = current_version(transport, base)
    job = transport.call("POST", f"{base}/learn", {"again": True})
    assert isinstance(job, dict)
    learned = wait_for_job(transport, job)
    number = (learned.get("result") or {}).get("model")
    if job_failed(learned) or number is None or previous is None or previous == number:
        return learned, None
    print(
        f"Version {number} learned from the same examples; version {previous} stays current.", file=sys.stderr
    )
    applied = make_current(transport, base, number)
    return learned if applied is None else applied, previous


def answer_new_images(transport: Transport, args: argparse.Namespace) -> tuple[dict[str, Any], int | None]:
    """Have the current version answer the images nobody labelled, or learn again when it cannot.

    Args:
        transport: the connection to the API.
        args: the parsed options.

    Returns:
        The job that wrote the answers when it ended, and the version to make current again after the
        export (None when nothing has to be put back).
    """
    base = type_path(args)
    if args.type != ANOMALY:
        try:
            job = transport.call("POST", f"{base}/predict", {})
            assert isinstance(job, dict)
            return wait_for_job(transport, job), None
        except ApiError as error:
            if error.code != LEARN_INSTEAD:
                raise
    return learn_again(transport, base)


def type_path(args: argparse.Namespace) -> str:
    """Give the path of the type in the API.

    Args:
        args: the parsed options.

    Returns:
        ``/api/projects/{project}/types/{type}``.
    """
    return f"/api/projects/{id_segment(args.project)}/types/{id_segment(args.type)}"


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
    restore = None
    if args.run_on is not None:
        imported = import_task(transport, args)
        if job_failed(imported):
            return imported
        task = int(imported["result"]["task"]["id"])
        answered, restore = answer_new_images(transport, args)
        if job_failed(answered):
            return answered if restore is None else put_back(transport, args, restore, answered)
    try:
        job = transport.call(
            "POST", f"/api/projects/{id_segment(args.project)}/export/results", results_body(args, task)
        )
        assert isinstance(job, dict)
        return job if args.no_wait and restore is None else wait_for_job(transport, job)
    finally:
        if restore is not None:
            make_current(transport, type_path(args), restore)


def put_back(
    transport: Transport, args: argparse.Namespace, number: int, job: dict[str, Any]
) -> dict[str, Any]:
    """Make the previous version current again and give back the job that did not end well.

    Args:
        transport: the connection to the API.
        args: the parsed options.
        number: the version that was current before the run.
        job: the job that did not end well.

    Returns:
        ``job``.
    """
    make_current(transport, type_path(args), number)
    return job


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
