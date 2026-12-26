"""Find the packages that go away with an extra: its own and the ones only they needed.

``pip uninstall`` removes only the packages it is given, so the dependencies an extra brought (numba and
llvmlite for UMAP, sympy and networkx for torch) would stay behind. This script runs in the ML Python as a
file (``<ml_python> -I orphans.py``), so it uses only the standard library and never imports the server
package. It reads the metadata of the installed packages and prints, as a JSON list, the packages to remove:
the ones asked for plus every dependency of them that no package staying installed needs, however deep.
``keep`` (the core packages and those of the extras that stay) and ``pip`` itself are never listed.

``python orphans.py <keep,...> <package> [<package> ...]``: ``keep`` is comma separated, possibly empty.
"""

import json
import re
import sys
from collections.abc import Iterable, Mapping
from importlib import metadata

SEPARATORS = re.compile(r"[-_.]+")
NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")
ALWAYS_KEPT = frozenset({"pip", "setuptools", "wheel"})
OPTIONAL = re.compile(r"extra\s*==")


def normalize(name: str) -> str:
    """Give the name of a package in its normalized form.

    Args:
        name: the name as the metadata or a requirement writes it.

    Returns:
        Lower case with ``-`` between its parts.
    """
    return SEPARATORS.sub("-", name).lower()


def requirement_name(line: str) -> str:
    """Give the normalized name of the package a requirement line names.

    Args:
        line: a requirement or a ``Requires-Dist`` line (``torch>=2.2``, ``SAM-2 @ git+https://...``).

    Returns:
        The name in lower case with ``-`` between its parts (``sam-2``); empty when the line names none.
    """
    found = NAME.match(line)
    return normalize(found.group(1)) if found else ""


def installed() -> dict[str, tuple[set[str], set[str]]]:
    """Read the installed packages and what each one requires.

    Returns:
        Each package by normalized name, with the packages it always requires and those it may require only
        for an optional extra (named apart, because nobody asked for the extra).
    """
    found: dict[str, tuple[set[str], set[str]]] = {}
    for dist in metadata.distributions():
        name = normalize(dist.metadata["Name"] or "")
        if not name:
            continue
        needs: set[str] = set()
        optional: set[str] = set()
        for line in dist.requires or ():
            target = optional if OPTIONAL.search(line) else needs
            target.add(requirement_name(line))
        found[name] = (needs - {""}, optional - {""})
    return found


def needed_by_the_others(
    packages: Mapping[str, tuple[set[str], set[str]]], leaving: set[str], keep: Iterable[str]
) -> set[str]:
    """Name what the packages that stay need, directly.

    Args:
        packages: the installed packages (``installed``).
        leaving: the packages being removed.
        keep: the packages that always stay.

    Returns:
        Every package some staying package requires, optional requirements included so that nothing a
        package might use goes away, and those of ``keep``.
    """
    needed = set(keep)
    for name, (needs, optional) in packages.items():
        if name not in leaving:
            needed |= needs | optional
    return needed


def plan(
    packages: Mapping[str, tuple[set[str], set[str]]], asked: Iterable[str], keep: Iterable[str]
) -> list[str]:
    """Choose the packages to remove: the ones asked for and the dependencies nothing else needs.

    Args:
        packages: the installed packages (``installed``).
        asked: the packages to remove, as the extra names them.
        keep: the packages that always stay (core, the extras that stay).

    Returns:
        The normalized names, sorted: the asked ones that are installed or not (pip skips what is missing)
        and the installed dependencies, at any depth, that no package staying needs.
    """
    kept = {normalize(name) for name in keep} | ALWAYS_KEPT
    asked_names = {normalize(name) for name in asked} - kept
    leaving = set(asked_names)
    pending = list(asked_names)
    while pending:
        for dependency in packages.get(pending.pop(), (set(), set()))[0]:
            if dependency in packages and dependency not in leaving and dependency not in kept:
                leaving.add(dependency)
                pending.append(dependency)
    while True:
        needed = needed_by_the_others(packages, leaving, kept)
        stay = {name for name in leaving - asked_names if name in needed}
        if not stay:
            return sorted(leaving)
        leaving -= stay


def main(argv: list[str]) -> int:
    """Print the packages to remove as a JSON list.

    Args:
        argv: the arguments after the script name: ``keep`` and the packages asked for.

    Returns:
        0 after printing; 2 when the arguments are missing.
    """
    if len(argv) < 2:
        return 2
    keep = [name for name in argv[0].split(",") if name]
    sys.stdout.write(json.dumps(plan(installed(), argv[1:], keep)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
