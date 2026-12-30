"""``continuous-learning jobs``: list the jobs, pause, resume or wait for one, clear the finished."""

import argparse
from typing import Any
from urllib.parse import urlencode

from continuous_learning.cli_api.jobs import job_text, kind_name, progress_line, state_word, wait_for_job
from continuous_learning.cli_api.runner import (
    add_no_wait_option,
    columns_text,
    common_options,
    id_segment,
    local_time,
    run_command,
)
from continuous_learning.cli_api.transport import InProcessTransport, Transport
from continuous_learning.core.errors import texts
from continuous_learning.core.errors_projects import JobNeedsServer

STATES = ("waiting", "running", "done", "failed", "canceled", "paused", "interrupted")  # the words printed
API_STATES = {"waiting": "queued", "canceled": "cancelled", "paused": "cancelled", "interrupted": "failed"}
SHARED_STATES = ({"paused", "canceled"}, {"interrupted", "failed"})  # two words of one state of the API
OLD_WORDS = {"queued": "waiting", "cancelled": "canceled"}  # the API names, still taken
HEADER = ("ID", "Project", "State", "Created", "Activity")
DEFAULT_LIMIT = 20
MAX_LIMIT = 500  # the most the API gives in one answer (``LIMIT_MAX`` of ``web/api/system/jobs_api.py``)
ACTIVITY = "ui.activity.kind."  # the texts that name each kind of job (``<kind>``, ``<kind>.ended``)
SHOWN_ONLY = {"learn_by_example"}  # a name the activity gives some ``ml_train`` jobs, not a kind
NAMED = {key.removeprefix(ACTIVITY).partition(".")[0] for key in texts("en") if key.startswith(ACTIVITY)}
KINDS = tuple(sorted(NAMED - SHOWN_ONLY))
EPOCH_UNITS = {"batches", "epochs"}  # the progress of a training, which keeps only its complete epochs
PAUSE_HELP = (
    "pause a job (also: cancel): it stops and keeps what it did, and jobs resume goes on from there (a"
    " training keeps its complete epochs: the epoch under way starts again); a job that cannot go on from"
    " the middle starts again from the beginning"
)


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``jobs``: ``list`` (the default), ``pause`` (alias ``cancel``), ``resume``, ``wait``, ``clear``.

    Args:
        commands: the sub-parsers of the program.
    """
    jobs = commands.add_parser(
        "jobs", parents=[common_options()], help="list, pause, resume or wait for the jobs of the queue"
    )
    actions = jobs.add_subparsers(dest="action", metavar="action")
    jobs.set_defaults(action="list", project=None, state=None, kind=None, limit=DEFAULT_LIMIT)
    listing = actions.add_parser(
        "list",
        parents=[common_options(True)],
        help="list the jobs",
        description="List the jobs, newest first.",
    )
    listing.add_argument("--project", default=None, metavar="ID", help="only the jobs of this project")
    listing.add_argument(
        "--state",
        action="append",
        type=state_argument,
        choices=STATES,
        default=None,
        help="repeat for several (paused, interrupted: a canceled job, or one the app stopped, that Resume"
        " can go on with)",
    )
    listing.add_argument(
        "--kind",
        action="append",
        choices=KINDS,
        default=None,
        metavar="KIND",
        help=f"repeat for several: {', '.join(KINDS)}",
    )
    listing.add_argument(
        "--limit",
        type=limit_argument,
        metavar="N",
        default=DEFAULT_LIMIT,
        help=f"at most this many, from 1 to {MAX_LIMIT} (default: {DEFAULT_LIMIT})",
    )
    for name, text, aliases in (
        ("pause", PAUSE_HELP, ["cancel"]),
        ("resume", "resume a paused or interrupted job from what it kept, showing its progress", []),
        ("wait", "wait until a job ends, showing its progress", []),
    ):
        action = actions.add_parser(
            name,
            aliases=aliases,
            parents=[common_options(True)],
            help=text,
            description=f"{text[0].upper()}{text[1:]}.",
        )
        action.add_argument("job", metavar="JOB", help="the job id, for example j0012")
        if name == "resume":
            add_no_wait_option(action)
    clear = actions.add_parser(
        "clear",
        parents=[common_options(True)],
        help="clear the finished jobs from the history",
        description="Clear the finished jobs (done, failed, canceled) from the history; waiting, running,"
        " paused and interrupted jobs stay.",
    )
    clear.add_argument("--project", default=None, metavar="ID", help="only the jobs of this project")


def limit_argument(value: str) -> int:
    """Validate ``--limit``.

    Args:
        value: the text of the number.

    Returns:
        The number.

    Raises:
        argparse.ArgumentTypeError: if it is not a whole number from 1 to ``MAX_LIMIT``.
    """
    if not value.isdigit() or not 1 <= int(value) <= MAX_LIMIT:
        raise argparse.ArgumentTypeError(f"a whole number from 1 to {MAX_LIMIT}")
    return int(value)


def check_project(transport: Transport, args: argparse.Namespace) -> None:
    """Make sure the project of ``--project`` exists, as the other commands do.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, None when it was not given).

    Raises:
        ApiError: ``project_not_found`` when the API does not know the project.
    """
    if args.project:
        transport.call("GET", f"/api/projects/{id_segment(args.project)}")


def state_argument(value: str) -> str:
    """Read a ``--state`` word, taking the API names ``queued`` and ``cancelled`` too.

    Args:
        value: the word typed.

    Returns:
        The word the list prints for that state.
    """
    return OLD_WORDS.get(value, value)


def list_jobs(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the jobs, in the states chosen by the words the list prints.

    ``paused`` and ``canceled`` are both ``cancelled`` for the API, ``interrupted`` and ``failed`` both
    ``failed``: when only one word of such a pair is chosen, the command asks for the most the API gives and
    keeps the jobs whose word matches.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``state``, ``kind``, ``limit``).

    Returns:
        The answer of ``GET /api/jobs``, with only the jobs of the chosen words.
    """
    words = set(args.state or [])
    split = any(len(words & pair) == 1 for pair in SHARED_STATES)
    query: list[tuple[str, str]] = [("limit", str(MAX_LIMIT if split else args.limit))]
    check_project(transport, args)
    if args.project:
        query.append(("project", args.project))
    query += [
        ("state", state) for state in dict.fromkeys(API_STATES.get(word, word) for word in args.state or [])
    ]
    query += [("kind", kind) for kind in args.kind or []]
    answer = transport.call("GET", f"/api/jobs?{urlencode(query)}")
    if not split:
        return answer
    found = [job for job in answer["jobs"] if state_word(job) in words]
    uncounted = answer["total"] - len(answer["jobs"])  # past the most the API gives: their words are unknown
    return {"jobs": found[: args.limit], "total": len(found) + uncounted}


def pause_job(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to pause a job (``POST .../cancel``).

    Args:
        transport: the connection to the API.
        args: the parsed options (``job``).

    Returns:
        ``{"job": ...}``: the job after the request (wrapped, so a job paused on request is not a failure of
        the command).
    """
    return {"job": transport.call("POST", f"/api/jobs/{id_segment(args.job)}/cancel")}


def resume_job(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to put a paused or interrupted job back in the queue, and follow it.

    Args:
        transport: the connection to the API.
        args: the parsed options (``job``, ``no_wait``).

    Returns:
        The job when it ended, or as queued again with ``--no-wait``.
    """
    job = transport.call("POST", f"/api/jobs/{id_segment(args.job)}/resume")
    return job if args.no_wait else wait_for_job(transport, job)


def wait_job(transport: Transport, args: argparse.Namespace) -> object:
    """Follow a job until it ends.

    Without a server the command runs the app inside itself, which starts only the jobs it queues: a job
    that already waits in the queue is left to the server, so waiting for it would never end.

    Args:
        transport: the connection to the API.
        args: the parsed options (``job``).

    Returns:
        The job as it ended.

    Raises:
        JobNeedsServer: if no server runs and the job waits in the queue.
    """
    job = transport.call("GET", f"/api/jobs/{id_segment(args.job)}")
    assert isinstance(job, dict)
    if isinstance(transport, InProcessTransport) and job["state"] == "queued":
        raise JobNeedsServer(job["id"])
    return wait_for_job(transport, job)


def clear_jobs(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to clear the finished jobs.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``).

    Returns:
        The answer of ``DELETE /api/jobs``: the ids taken out.
    """
    check_project(transport, args)
    suffix = f"?{urlencode({'project': args.project})}" if args.project else ""
    return transport.call("DELETE", f"/api/jobs{suffix}")


def job_cells(job: dict[str, Any]) -> tuple[str, ...]:
    """Split a job into the cells of its line.

    Args:
        job: a job as the API gives it.

    Returns:
        The id, the project (the one an archive import made, once done; ``-`` for none), the state, the
        created time and the activity with its progress.
    """
    state = state_word(job)
    activity = progress_line(job) if job["state"] == "running" else kind_name(job["kind"], job.get("params"))
    project = job.get("project") or (job.get("result") or {}).get("project") or "-"
    return job["id"], project, state, local_time(job["created"]), activity


def list_text(result: object) -> str:
    """Write the list of jobs.

    Args:
        result: the answer of ``GET /api/jobs``.

    Returns:
        A header and one line per job in columns, then how many more match when the list was cut; ``No jobs.``
        when there is none.
    """
    assert isinstance(result, dict)
    rows = [job_cells(job) for job in result["jobs"]]
    if not rows:
        return "No jobs."
    lines = [columns_text([HEADER, *rows])]
    hidden = result.get("total", len(rows)) - len(rows)
    if hidden > 0:
        lines.append(f"... and {hidden} more (use --limit)")
    return "\n".join(lines)


def pause_text(result: object) -> str:
    """Write the job after a pause.

    Args:
        result: what ``pause_job`` gave.

    Returns:
        The line of the job; a running job says it stops at its next check, a training says it keeps only
        its complete epochs, and a job that cannot go on from the middle says it starts again from the
        beginning.
    """
    assert isinstance(result, dict)
    job = result["job"]
    lines = [job_text(job)]
    if job["state"] == "running":
        lines.append("It stops at its next check.")
    if not job.get("pausable"):
        lines.append("It cannot go on from where it stopped: running it again starts from the beginning.")
    elif (job.get("progress") or {}).get("unit") in EPOCH_UNITS:
        lines.append(
            f"jobs resume {job['id']} goes on from the last complete epoch: the epoch under way starts again."
        )
    else:
        lines.append(f"jobs resume {job['id']} goes on from what it kept.")
    return "\n".join(lines)


def clear_text(result: object) -> str:
    """Write how many jobs were cleared.

    Args:
        result: the answer of ``DELETE /api/jobs``.

    Returns:
        ``Cleared N finished jobs.``
    """
    assert isinstance(result, dict)
    count = len(result["removed"])
    return f"Cleared {count} finished job{'' if count == 1 else 's'}."


def run(args: argparse.Namespace) -> int:
    """Run ``jobs list``, ``jobs pause``, ``jobs resume``, ``jobs wait`` or ``jobs clear``.

    Args:
        args: the parsed options.

    Returns:
        The exit code (1 when ``wait`` or ``resume`` saw the job fail or be paused).
    """
    if args.action in ("pause", "cancel"):
        return run_command(args, pause_job, pause_text)
    if args.action == "resume":
        return run_command(args, resume_job, job_text)
    if args.action == "wait":
        return run_command(args, wait_job, job_text)
    if args.action == "clear":
        return run_command(args, clear_jobs, clear_text)
    return run_command(args, list_jobs, list_text)
