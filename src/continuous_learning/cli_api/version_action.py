"""The ``--version`` option, apart so the command line reads the version only when it is asked."""

import argparse
import sys
from collections.abc import Sequence
from typing import Any

import continuous_learning


class VersionAction(argparse.Action):
    """Print ``continuous-learning <version>`` and exit, reading the version at that moment."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        """Print the version and end the command.

        Args:
            parser: the parser that met the option.
            namespace: the options parsed so far (unused).
            values: the values of the option (none).
            option_string: the option as typed.
        """
        sys.stdout.write(f"{parser.prog} {continuous_learning.__version__}\n")
        parser.exit()
