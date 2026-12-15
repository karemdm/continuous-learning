"""``continuous-learning versions``: list the versions a type of a project has learned."""

import argparse
from typing import Any

from continuous_learning.cli_api.runner import project_options, run_command
from continuous_learning.cli_api.transport import Transport

DEFAULT_TYPE = "classification"


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``versions``.

    Args:
        commands: the sub-parsers of the program.
    """
    versions = commands.add_parser(
        "versions",
        parents=project_options(),
        help="list the versions of a type, newest first",
        description="List the versions a type learned, newest first, with the current one marked.",
    )
    versions.add_argument("--type", default=DEFAULT_TYPE, help=f"annotation type (default: {DEFAULT_TYPE})")


def list_versions(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the versions of a type.

    Args:
        transport: the connection to the API.
        args: the parsed options (``project``, ``type``).

    Returns:
        The answer of ``GET /api/projects/{id}/types/{type}/models``.
    """
    return transport.call("GET", f"/api/projects/{args.project}/types/{args.type}/models")


def version_line(card: dict[str, Any], current: int | None) -> str:
    """Write a version in one line.

    Args:
        card: the card of the version, as the API gives it.
        current: the number of the current version, or None when none was chosen.

    Returns:
        ``m<number>`` (as the app names it), the family and the date it was made, then ``current`` for the
        current version.
    """
    parts = [f"m{card.get('number')}", str(card.get("family") or "-"), str(card.get("created") or "-")]
    if card.get("number") == current:
        parts.append("current")
    return "  ".join(parts)


def versions_text(result: object) -> str:
    """Write the versions of a type.

    Args:
        result: the answer of the models route.

    Returns:
        One line per version, newest first; ``No versions.`` when there is none.
    """
    assert isinstance(result, dict)
    lines = [version_line(card, result.get("current")) for card in result["models"]]
    return "\n".join(lines) or "No versions."


def run(args: argparse.Namespace) -> int:
    """Run ``versions``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    return run_command(args, list_versions, versions_text)
