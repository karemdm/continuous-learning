"""Command line: ``continuous-learning`` (also ``cl``)."""

import argparse
from collections.abc import Sequence

from continuous_learning import __version__


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser.

    Returns:
        The parser of the command line.
    """
    parser = argparse.ArgumentParser(
        prog="continuous-learning",
        description="Few-shot and continual learning on abstract objects",
    )
    parser.add_argument("--version", action="version", version=f"continuous-learning {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point.

    Args:
        argv: the arguments after the program name; None reads ``sys.argv``.

    Returns:
        The exit code, 0 on success.
    """
    build_parser().parse_args(argv)
    return 0
