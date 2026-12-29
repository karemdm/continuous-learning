"""``continuous-learning families``: list the ids of the model families, to give to ``learn --family``."""

import argparse

from continuous_learning.cli_api.learn_cmd import families_of
from continuous_learning.cli_api.runner import columns_text, common_options, run_command
from continuous_learning.cli_api.transport import Transport

TYPES = ("classification", "detection", "segmentation", "anomaly")
HEADER = ("ID", "Type", "Approach")


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``families``.

    Args:
        commands: the sub-parsers of the program.
    """
    families = commands.add_parser(
        "families",
        parents=[common_options()],
        help="list the model families (the ids of learn --family)",
        description="List the model families with their annotation type and approach.",
    )
    families.add_argument("--type", choices=TYPES, default=None, help="only the families of this type")


def list_families(transport: Transport, args: argparse.Namespace) -> object:
    """Ask the API for the families a person can choose.

    Args:
        transport: the connection to the API.
        args: the parsed options (``type``).

    Returns:
        The families as ``GET /api/families`` gives them, in a dict under ``families``.
    """
    return {"families": families_of(transport, args.type)}


def families_text(result: object) -> str:
    """Write the families.

    Args:
        result: the answer of `list_families`.

    Returns:
        A header and one line per family: its id, type and approach; ``No families.`` when there is none.
    """
    assert isinstance(result, dict)
    rows = [
        (str(item["id"]), str(item["functionality"]), str(item["approach"])) for item in result["families"]
    ]
    return columns_text([HEADER, *rows]) if rows else "No families."


def run(args: argparse.Namespace) -> int:
    """Run ``families``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    return run_command(args, list_families, families_text)
