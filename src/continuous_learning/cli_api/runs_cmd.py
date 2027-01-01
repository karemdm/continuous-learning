"""``continuous-learning runs``: list the learnings of a type, delete a paused, canceled or failed one."""

import argparse
from typing import Any

from continuous_learning.cli_api.jobs import state_word
from continuous_learning.cli_api.runner import (
    add_type_option,
    columns_text,
    id_segment,
    local_time,
    project_options,
    resolve_type,
    run_command,
    typed_id,
)
from continuous_learning.cli_api.transport import Transport

HEADER = ("Run", "Job", "State", "Version", "Started", "Files")
PAGE = 200  # the most runs the API gives in one answer
UNITS = ("bytes", "KB", "MB", "GB", "TB")


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``runs``.

    Args:
        commands: the sub-parsers of the program.
    """
    runs = commands.add_parser(
        "runs",
        parents=project_options(),
        help="list the learnings of a type; delete a paused, canceled or failed one",
        description=(
            "List the learnings of a type, newest first. --delete JOB deletes a paused, canceled or failed"
            " one with what it owns (its row in the jobs list, working files, checkpoint and log);"
            " --delete-stopped deletes all of them. Downloaded weights, embeddings, thumbnails and versions"
            " stay. A run read from an archive gets a job id the jobs list does not have."
        ),
    )
    add_type_option(runs)
    remove = runs.add_mutually_exclusive_group()
    remove.add_argument(
        "--delete",
        default=None,
        type=typed_id,
        metavar="JOB",
        help="delete this paused, canceled or failed run",
    )
    remove.add_argument(
        "--delete-stopped",
        action="store_true",
        help="delete every paused, canceled or failed run of the type",
    )


def size_text(count: int) -> str:
    """Write a number of bytes in the largest unit that keeps it at 1 or more.

    Args:
        count: the bytes.

    Returns:
        For example ``12.5 MB`` or ``300 bytes``.
    """
    value, unit = float(count), 0
    while value >= 1024 and unit < len(UNITS) - 1:
        value, unit = value / 1024, unit + 1
    return f"{count} bytes" if unit == 0 else f"{value:.1f} {UNITS[unit]}"


def base_path(transport: Transport, args: argparse.Namespace) -> str:
    """Give the path of the type in the API.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``).

    Returns:
        ``/api/projects/<id>/types/<type>``.
    """
    return f"/api/projects/{id_segment(args.project)}/types/{id_segment(resolve_type(transport, args))}"


def list_runs(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the runs of a type.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``).

    Returns:
        The answer of ``GET .../runs``.
    """
    return transport.call("GET", f"{base_path(transport, args)}/runs?limit={PAGE}")


def delete_runs(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to delete one paused, canceled or failed run, or all of them.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``, ``delete``, ``delete_stopped``).

    Returns:
        The answer of ``DELETE .../runs/{job}`` or ``DELETE .../runs/stopped``.
    """
    target = "stopped" if args.delete_stopped else id_segment(args.delete)
    return transport.call("DELETE", f"{base_path(transport, args)}/runs/{target}")


def run_cells(run: dict[str, Any]) -> tuple[str, ...]:
    """Split a run into the cells of its line.

    Args:
        run: a run as the API gives it.

    Returns:
        Its number, job, state, version, start and the files deleting it frees (``-`` for none).
    """
    started = run.get("started") or run.get("queued")
    return (
        f"#{run['seq']}" if run.get("seq") else "-",
        str(run.get("job")),
        state_word(run),
        f"m{run['model']}" if run.get("model") else "-",
        local_time(started) if started else "-",
        size_text(run["kept_bytes"]) if "kept_bytes" in run else "-",
    )


def list_text(result: object) -> str:
    """Write the runs of a type.

    Args:
        result: the answer of ``GET .../runs``.

    Returns:
        A header and one line per run in columns; ``No runs.`` when there is none.
    """
    assert isinstance(result, dict)
    rows = [run_cells(run) for run in result["runs"]]
    if not rows:
        return "No runs."
    hidden = result.get("total", len(rows)) - len(rows)
    return columns_text([HEADER, *rows]) + (f"\n... and {hidden} older" if hidden > 0 else "")


def deleted_text(result: object) -> str:
    """Write how many runs were deleted and what that freed.

    Args:
        result: the answer of the delete.

    Returns:
        For example ``Deleted 2 runs, 40.0 MB freed.``
    """
    assert isinstance(result, dict)
    count = result["removed"]
    return f"Deleted {count} run{'' if count == 1 else 's'}, {size_text(result['freed'])} freed."


def run(args: argparse.Namespace) -> int:
    """Run ``runs``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    if args.delete or args.delete_stopped:
        return run_command(args, delete_runs, deleted_text)
    return run_command(args, list_runs, list_text)
