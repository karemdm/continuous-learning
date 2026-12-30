"""``continuous-learning families``: list the model families and their variants, for ``learn``."""

import argparse
from typing import Any

from continuous_learning.cli_api.learn_cmd import families_of
from continuous_learning.cli_api.runner import columns_text, common_options, run_command
from continuous_learning.cli_api.transport import Transport

TYPES = ("classification", "detection", "segmentation", "anomaly")
HEADER = ("ID", "Type", "Approach", "State", "Variants")
LEGEND = "* weights downloaded; (default) the variant learn uses when --variant is not given"
STATES = {"installed": "ready", "needs_extra": "needs extra", "not_available": "not available"}


def add_parser(commands: "argparse._SubParsersAction[argparse.ArgumentParser]") -> None:
    """Add ``families``.

    Args:
        commands: the sub-parsers of the program.
    """
    families = commands.add_parser(
        "families",
        parents=[common_options()],
        help="list the model families and their variants (the ids of learn --family and --variant)",
        description=(
            "List the model families with their annotation type, approach, whether they can run now and their"
            " variants (the ids of learn --variant); * marks the variants whose weights are downloaded."
        ),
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


def variants_text(family: dict[str, Any]) -> str:
    """Write the variants of a family, for ``learn --variant``.

    Args:
        family: a family as the API gives it.

    Returns:
        The variant ids separated by commas: ``*`` after the ones with downloaded weights and ``(default)``
        after the one a job gets when it names none (the default of the recommended device); ``-`` for a
        family with no variants.
    """
    defaults = family.get("defaults") or {}
    device = family.get("recommended_device")
    chosen = (defaults.get(device) or {}).get("variant") if device else None
    chosen = chosen or next((item.get("variant") for item in defaults.values() if item.get("variant")), None)
    names = []
    for variant in family.get("variants") or []:
        weights = variant.get("weights") or {}
        mark = "*" if weights.get("cached") else ""
        names.append(f"{variant['id']}{mark}{' (default)' if variant['id'] == chosen else ''}")
    return ", ".join(names) or "-"


def families_text(result: object) -> str:
    """Write the families.

    Args:
        result: the answer of `list_families`.

    Returns:
        A header, one line per family (its id, type, approach, whether it can run now and its variants) and
        a legend; ``No families.`` when there is none.
    """
    assert isinstance(result, dict)
    rows = [
        (
            str(item["id"]),
            str(item["functionality"]),
            str(item["approach"]),
            STATES.get(str(item.get("status")), str(item.get("status") or "-")),
            variants_text(item),
        )
        for item in result["families"]
    ]
    return f"{columns_text([HEADER, *rows])}\n{LEGEND}" if rows else "No families."


def run(args: argparse.Namespace) -> int:
    """Run ``families``.

    Args:
        args: the parsed options.

    Returns:
        The exit code.
    """
    return run_command(args, list_families, families_text)
