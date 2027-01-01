"""``continuous-learning projects``: list the projects, create one or delete one."""

import argparse
from typing import Any

from continuous_learning.cli_api.runner import columns_text, common_options, id_segment, run_command, typed_id
from continuous_learning.cli_api.transport import Transport
from continuous_learning.core.config import chosen_language
from continuous_learning.core.errors import message
from continuous_learning.projects.project_models import CLASSIFICATION

HEADER = ("ID", "Name", "Annotation types")
MULTI_LABEL = "multi-label"


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``projects`` with its ``list``, ``create`` and ``delete`` commands.

    Args:
        commands: the sub-parsers of the program.
    """
    projects = commands.add_parser(
        "projects", parents=[common_options()], help="list, create or delete projects"
    )
    actions = projects.add_subparsers(dest="action", metavar="action")
    projects.set_defaults(action="list")  # no action lists, as jobs does
    actions.add_parser(
        "list", parents=[common_options(True)], help="list the projects", description="List the projects."
    )
    create = actions.add_parser(
        "create",
        parents=[common_options(True)],
        help="create a project",
        description="Create a project; it never changes or deletes another one.",
    )
    create.add_argument("name", help="the name of the project")
    create.add_argument("--description", default="", help="a short description")
    create.add_argument(
        "--type",
        dest="types",
        metavar="TYPE",
        action="append",
        default=None,
        help="annotation type: classification, detection, segmentation or anomaly (repeat for several;"
        " default: classification)",
    )
    create.add_argument(
        "--multi-label",
        action="store_true",
        help="let an image have several classes (the classification type only)",
    )
    delete = actions.add_parser(
        "delete",
        parents=[common_options(True)],
        help="move a project to the trash",
        description="Move a project to the trash; 'trash restore' brings it back. Refused while a job of the"
        " project is queued or running.",
    )
    delete.add_argument("project", type=typed_id, metavar="ID", help="the project id (see projects list)")


def list_projects(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the projects.

    Args:
        transport: the connection to the API.
        args: the parsed options (unused).

    Returns:
        The answer of ``GET /api/projects``.
    """
    return transport.call("GET", "/api/projects")


def create_project(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to create a project.

    Args:
        transport: the connection to the API.
        args: the parsed options (``name``, ``description``, ``types``, ``multi_label``).

    Returns:
        The answer of ``POST /api/projects``: the new project.
    """
    body: dict[str, object] = {"name": args.name, "description": args.description}
    if args.types:
        body["types"] = args.types
    if args.multi_label:
        body["multi_label"] = True
    return transport.call("POST", "/api/projects", body)


def delete_project(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API to move a project to the trash.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``).

    Returns:
        ``{"id": ..., "trashed": true}``; the route itself answers no body.
    """
    project = id_segment(args.project)
    transport.call("DELETE", f"/api/projects/{project}")
    return {"id": project, "trashed": True}


def delete_text(result: object) -> str:
    """Write what was done.

    Args:
        result: what ``delete_project`` returned (unused).

    Returns:
        One sentence, with the command that undoes it.
    """
    return "Moved to the trash. 'trash list' shows it; 'trash restore' brings it back."


def project_cells(project: dict[str, Any]) -> tuple[str, str, str]:
    """Give the columns of a project.

    Args:
        project: a project as the API gives it.

    Returns:
        The id, the name and the annotation types joined by a comma and a space; the classification type of a
        project whose images may have several classes reads ``classification (multi-label)``.
    """
    types = [
        f"{kind} ({MULTI_LABEL})" if kind == CLASSIFICATION and project.get("multi_label") else kind
        for kind in project["types"]
    ]
    return project["id"], project["name"], ", ".join(types)


def list_text(result: object) -> str:
    """Write the list of projects.

    Args:
        result: the answer of ``GET /api/projects``.

    Returns:
        A header and one line per project in columns, then one per folder that could not be read with what
        happened (in the language of the refusals); ``No projects.`` when there is none.
    """
    assert isinstance(result, dict)
    rows = [project_cells(project) for project in result["projects"]]
    lines = [columns_text([HEADER, *rows])] if rows else []
    language = chosen_language()
    lines += [
        f"{item['id']}  could not be read: {message(item['code'], {}, language)}"
        for item in result["damaged"]
    ]
    return "\n".join(lines) or "No projects."


def create_text(result: object) -> str:
    """Write the project just created.

    Args:
        result: the answer of ``POST /api/projects``.

    Returns:
        ``Created`` and the line of the project.
    """
    assert isinstance(result, dict)
    return "Created " + "  ".join(project_cells(result))


def run(args: argparse.Namespace) -> int:
    """Run ``projects list``, ``projects create`` or ``projects delete``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    if args.action == "create":
        return run_command(args, create_project, create_text)
    if args.action == "delete":
        return run_command(args, delete_project, delete_text)
    return run_command(args, list_projects, list_text)
