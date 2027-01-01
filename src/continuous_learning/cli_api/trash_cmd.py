"""``continuous-learning trash``: list the deleted projects, restore one, or delete one or all for good."""

import argparse

from continuous_learning.cli_api.runner import (
    columns_text,
    common_options,
    id_segment,
    local_time,
    run_command,
    typed_id,
)
from continuous_learning.cli_api.transport import ApiError, Transport
from continuous_learning.core.config import load_settings

HEADER = ("ID", "Project", "Name", "Deleted")
COPY_HELP = (
    "the ID column of 'trash list', or the project id (its Project column) when only one copy is there"
)
NAME_TAKEN_HINT = {
    "en": "To restore it under another name, run again with --name.",
    "pt": "Para restaurá-lo com outro nome, rode de novo com --name.",
}


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``trash`` with its ``list``, ``restore`` and ``purge`` commands.

    Args:
        commands: the sub-parsers of the program.
    """
    trash = commands.add_parser(
        "trash", parents=[common_options()], help="list, restore or delete for good the deleted projects"
    )
    actions = trash.add_subparsers(dest="action", metavar="action")
    trash.set_defaults(action="list")  # no action lists, as jobs does
    actions.add_parser(
        "list",
        parents=[common_options(True)],
        help="list the deleted projects",
        description="List the deleted projects, the last deleted first.",
    )
    restore = actions.add_parser(
        "restore",
        parents=[common_options(True)],
        help="put a deleted project back in the list",
        description="Put a deleted project back in the list, under its own id and name. When another project"
        " has the name now, restore it under another one with --name.",
    )
    restore.add_argument("copy", type=typed_id, metavar="ID", help=COPY_HELP)
    restore.add_argument("--name", help="restore the project under this name instead of its own")
    purge = actions.add_parser(
        "purge",
        parents=[common_options(True)],
        help="delete a deleted project for good, or empty the trash",
        description="Delete a deleted project for good, or all with --all, with the image files no project"
        " lists any more. Refused while a job is queued or running.",
    )
    which = purge.add_mutually_exclusive_group(required=True)
    which.add_argument("copy", type=typed_id, metavar="ID", nargs="?", help=COPY_HELP)
    which.add_argument("--all", action="store_true", help="empty the whole trash")


def list_trash(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the deleted projects.

    Args:
        transport: the connection to the API.
        args: the parsed options (unused).

    Returns:
        The answer of ``GET /api/trash``.
    """
    return transport.call("GET", "/api/trash")


def restore_copy(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to restore a deleted project.

    Args:
        transport: the connection to the API.
        args: the parsed options (``copy``, ``name``).

    Returns:
        The answer of ``POST /api/trash/{copy}/restore``.

    Raises:
        ApiError: if the API refuses; a name already in use also says how to restore under another one.
    """
    body = {} if args.name is None else {"name": args.name}
    try:
        return transport.call("POST", f"/api/trash/{id_segment(args.copy)}/restore", body)
    except ApiError as error:
        if error.code != "name_taken" or args.name is not None:
            raise
        hint = NAME_TAKEN_HINT.get(load_settings().language, NAME_TAKEN_HINT["en"])
        raise ApiError(error.status, error.code, f"{error.detail}\n{hint}", error.params) from error


def purge_copy(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to delete one copy, or the whole trash, for good.

    Args:
        transport: the connection to the API.
        args: the parsed options (``copy``, ``all``).

    Returns:
        The answer of the API for the whole trash; ``{"id": ..., "purged": true}`` for one copy, whose
        route answers no body.
    """
    if args.all:
        return transport.call("POST", "/api/storage/trash/clear", {})
    transport.call("DELETE", f"/api/trash/{id_segment(args.copy)}")
    return {"id": args.copy, "purged": True}


def list_text(result: object) -> str:
    """Write the deleted projects.

    Args:
        result: the answer of ``GET /api/trash``.

    Returns:
        A header and one line per copy in columns, the deletion time local; ``The trash is empty.`` when
        there is none.
    """
    assert isinstance(result, dict)
    rows = [
        (item["id"], item["project_id"], item["name"], local_time(item["deleted_at"]))
        for item in result["projects"]
    ]
    if not rows:
        return "The trash is empty."
    return columns_text([HEADER, *rows])


def restore_text(result: object) -> str:
    """Write the project just restored.

    Args:
        result: the answer of ``POST /api/trash/{copy}/restore``.

    Returns:
        ``Restored`` with its id and name.
    """
    assert isinstance(result, dict)
    return f"Restored {result['id']}  {result['name']}"


def purge_text(result: object) -> str:
    """Write what was deleted.

    Args:
        result: the answer of the API.

    Returns:
        One sentence.
    """
    assert isinstance(result, dict)
    return "Deleted for good." if result.get("purged") else "Trash emptied."


def run(args: argparse.Namespace) -> int:
    """Run ``trash list``, ``trash restore`` or ``trash purge``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    if args.action == "restore":
        return run_command(args, restore_copy, restore_text)
    if args.action == "purge":
        return run_command(args, purge_copy, purge_text)
    return run_command(args, list_trash, list_text)
