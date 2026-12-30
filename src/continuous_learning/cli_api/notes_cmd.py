"""``continuous-learning notes list``: list the annotator notes of a type of a project."""

import argparse
import sys
from typing import Any
from urllib.parse import urlencode

from continuous_learning.cli_api.runner import (
    add_type_option,
    columns_text,
    common_options,
    id_segment,
    project_options,
    resolve_type,
    run_command,
)
from continuous_learning.cli_api.transport import Transport

STATES = ("open", "resolved", "all")
HEADER = ("ID", "Image", "State", "Text")


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``notes`` with its ``list`` command.

    Args:
        commands: the sub-parsers of the program.
    """
    notes = commands.add_parser(
        "notes", parents=[common_options()], help="list the notes annotators left on images"
    )
    actions = notes.add_subparsers(dest="action", metavar="action")
    notes.set_defaults(action="list", project=None, type=None, state="open", task=None, job=None)
    listing = actions.add_parser(
        "list",
        parents=project_options(True),
        help="list the notes of a type",
        description="List the notes of a type in the order they were written (open ones by default).",
    )
    add_type_option(listing)
    listing.add_argument("--state", choices=STATES, default="open", help="which notes (default: open)")
    listing.add_argument(
        "--task", type=int, default=None, metavar="N", help="only the images of this task (its id)"
    )
    listing.add_argument(
        "--job", type=int, default=None, metavar="N", help="with --task, only the images of this job"
    )


def list_notes(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the notes of a type.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``, ``state``, ``task``, ``job``).

    Returns:
        The answer of ``GET /api/projects/{id}/types/{type}/notes``.
    """
    query: dict[str, str | int] = {"state": args.state}
    if args.task is not None:
        query["task"] = args.task
    if args.job is not None:
        query["job"] = args.job
    base = f"/api/projects/{id_segment(args.project)}/types/{id_segment(resolve_type(transport, args))}"
    return transport.call("GET", f"{base}/notes?{urlencode(query)}")


def note_cells(note: dict[str, Any]) -> tuple[str, ...]:
    """Split a note into the cells of its line.

    Args:
        note: the note, as the API gives it.

    Returns:
        ``#<id>``, the image file name (with the shape, if any), ``open`` or ``resolved``, and the text.
    """
    where = str(note.get("name") or note.get("image"))
    if note.get("shape"):
        where += f" [{note['shape']}]"
    state = "open" if note.get("resolved") is None else "resolved"
    return f"#{note.get('id')}", where, state, str(note.get("text"))


def notes_text(result: object) -> str:
    """Write the notes of a type.

    Args:
        result: the answer of the notes route.

    Returns:
        A header and one line per note in columns; ``No notes.`` when there is none.
    """
    assert isinstance(result, dict)
    rows = [note_cells(note) for note in result["notes"]]
    return columns_text([HEADER, *rows]) if rows else "No notes."


def run(args: argparse.Namespace) -> int:
    """Run ``notes list``.

    Args:
        args: the parsed options.

    Returns:
        The exit code; 2, as for a wrong option, for no ``--project`` or for ``--job`` without ``--task``.
    """
    if args.project is None:  # no action lists, and the list needs its project
        message = "continuous-learning notes list: error: the following arguments are required: --project"
        print(message, file=sys.stderr)
        return 2
    if args.job is not None and args.task is None:
        print("continuous-learning notes list: error: --job needs --task", file=sys.stderr)
        return 2
    return run_command(args, list_notes, notes_text)
