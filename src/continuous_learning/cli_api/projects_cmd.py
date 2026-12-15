"""``continuous-learning projects``: list the projects or create one."""

import argparse
from typing import Any

from continuous_learning.cli_api.runner import common_options, run_command
from continuous_learning.cli_api.transport import Transport


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``projects`` with its ``list`` and ``create`` commands.

    Args:
        commands: the sub-parsers of the program.
    """
    projects = commands.add_parser("projects", help="list or create projects (the API, from the terminal)")
    actions = projects.add_subparsers(dest="action", metavar="action", required=True)
    actions.add_parser(
        "list", parents=[common_options()], help="list the projects", description="List the projects."
    )
    create = actions.add_parser(
        "create",
        parents=[common_options()],
        help="create a project",
        description="Create a project; it never changes or deletes another one.",
    )
    create.add_argument("name", help="the name of the project")
    create.add_argument("--description", default="", help="a short description")
    create.add_argument(
        "--type",
        dest="types",
        action="append",
        default=None,
        help="annotation type: classification, detection, segmentation or anomaly (repeat for several;"
        " default: classification)",
    )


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
        args: the parsed options (``name``, ``description``, ``types``).

    Returns:
        The answer of ``POST /api/projects``: the new project.
    """
    body: dict[str, object] = {"name": args.name, "description": args.description}
    if args.types:
        body["types"] = args.types
    return transport.call("POST", "/api/projects", body)


def project_line(project: dict[str, Any]) -> str:
    """Write a project in one line.

    Args:
        project: a project as the API gives it.

    Returns:
        ``id``, ``name`` and the annotation types, separated by two spaces.
    """
    return f"{project['id']}  {project['name']}  {','.join(project['types'])}"


def list_text(result: object) -> str:
    """Write the list of projects.

    Args:
        result: the answer of ``GET /api/projects``.

    Returns:
        One line per project, then one per damaged folder; ``No projects.`` when there is none.
    """
    assert isinstance(result, dict)
    lines = [project_line(project) for project in result["projects"]]
    lines += [f"{item['id']}  damaged ({item['code']})" for item in result["damaged"]]
    return "\n".join(lines) or "No projects."


def create_text(result: object) -> str:
    """Write the project just created.

    Args:
        result: the answer of ``POST /api/projects``.

    Returns:
        ``Created`` and the line of the project.
    """
    assert isinstance(result, dict)
    return f"Created {project_line(result)}"


def run(args: argparse.Namespace) -> int:
    """Run ``projects list`` or ``projects create``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    if args.action == "create":
        return run_command(args, create_project, create_text)
    return run_command(args, list_projects, list_text)
