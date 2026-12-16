"""Download, once, the pinned weights that some tests marked ``ml`` train from, into a folder CI keeps.

Each entry of ``WEIGHTS`` is a component variant of the catalog and the environment variable its test reads.
The download goes through the same checked path as the app (``ensure_weights``: pinned size and SHA-256), with
the consent given on the command line; a file already in the folder and intact is not downloaded again.

Usage: ``python tools/dev/fetch_test_weights.py <folder>`` prints one ``NAME=path`` line per file, ready
to append to ``$GITHUB_ENV``.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.weights import ensure_weights

# (component, variant, environment variable the test reads)
WEIGHTS: tuple[tuple[str, str, str], ...] = (("maskrcnn", "r50fpn", "CL_TEST_MASKRCNN"),)


def no_progress(received: int, total: int) -> None:
    """Ignore the progress of a download.

    Args:
        received: the bytes received.
        total: the size of the file.
    """


def never_cancelled() -> bool:
    """Tell that a download from the command line is never cancelled.

    Returns:
        Always False.
    """
    return False


def fetch(home: Path, components: Components) -> list[str]:
    """Make every file of ``WEIGHTS`` available in a folder.

    Args:
        home: the folder that keeps the files (a workspace of the app, for its weights cache).
        components: the catalog.

    Returns:
        One ``NAME=path`` line per file.
    """
    lines = []
    for component_id, variant_id, name in WEIGHTS:
        component = components.get(component_id)
        path = ensure_weights(
            home, component, component.variant(variant_id), True, no_progress, never_cancelled
        )
        if path is not None:
            lines.append(f"{name}={path}")
    return lines


def main(argv: Sequence[str] | None = None) -> int:
    """Download the weights of the tests and print where they are.

    Args:
        argv: the arguments (the folder).

    Returns:
        The exit code.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("home", type=Path, help="the folder that keeps the weights between runs")
    home = parser.parse_args(argv).home.resolve()
    for line in fetch(home, Components()):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
