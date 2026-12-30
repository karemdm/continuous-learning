"""Continuous Learning: few-shot and continual learning on abstract objects."""

import importlib
from typing import Any

FALLBACK_VERSION = "0.0.0+unknown"


def __getattr__(name: str) -> Any:
    """Give ``__version__`` when asked, so importing the package does not read the package metadata.

    Args:
        name: the attribute that was not found in the module.

    Returns:
        The version: the git tag read by setuptools-scm when the package was built, or ``FALLBACK_VERSION``
        when running from a source folder that was never installed.

    Raises:
        AttributeError: if the name is not ``__version__``.
    """
    if name != "__version__":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    metadata = importlib.import_module("importlib.metadata")
    try:
        return metadata.version("continuous-learning")
    except metadata.PackageNotFoundError:
        return FALLBACK_VERSION
