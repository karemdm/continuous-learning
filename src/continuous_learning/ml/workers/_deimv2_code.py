"""Load the model code of DEIMv2 that the application downloaded on demand, unchanged, from its pinned commit.

The code of the authors is under the DEIMv2 License (research and other non-commercial use only), so it is
not shipped with the application: the server downloads the files the component lists (``code.files``, each
with its SHA-256) only after the person accepted that licence, into ``<workspace>/cache/code/``. The spec
gives the folder and the hashes; every file is checked again here before anything is imported.

The files keep the layout of the repository (``engine/deim``, ``engine/backbone``) and their relative imports.
They are loaded as the subpackages of ``deimv2_engine``, whose other parents are made here instead of the
``__init__`` files of the authors (which import their whole training framework): ``core`` gives a ``register``
decorator that returns the class unchanged, and ``misc.dist_utils`` says the run is not distributed.
"""

import hashlib
import importlib
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

PACKAGE = "deimv2_engine"
ENGINE = "engine"
SUBPACKAGES = ("deim", "backbone")  # the folders of the files of the authors


class CodeMismatch(RuntimeError):
    """A file of the downloaded code is missing or is not the pinned one."""


def keep(item: Any) -> Any:
    """Give a class back unchanged (what ``register()`` decorates with).

    Args:
        item: the class.

    Returns:
        The same class.
    """
    return item


def register(*_args: Any, **_kwargs: Any) -> Any:
    """Stand for the registry of the authors, which only names the classes for their configuration files.

    Args:
        _args: ignored.
        _kwargs: ignored.

    Returns:
        ``keep``.
    """
    return keep


def get_world_size() -> int:
    """Give the number of processes of the run: one.

    Returns:
        1.
    """
    return 1


def is_dist_available_and_initialized() -> bool:
    """Tell whether the run is distributed: never here.

    Returns:
        False.
    """
    return False


def verify(root: Path, files: dict[str, str]) -> None:
    """Check that every file of the code is there with its pinned SHA-256.

    Args:
        root: the folder of the downloaded code.
        files: the path of each file in the repository and its SHA-256.

    Raises:
        CodeMismatch: if a file is missing or differs.
    """
    for name, expected in files.items():
        path = root / name
        try:
            found = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as error:
            raise CodeMismatch(f"missing file of the DEIMv2 code: {name}") from error
        if found != expected:
            raise CodeMismatch(f"the DEIMv2 code file {name} is not the pinned one")


def package(name: str, folder: Path | None = None) -> ModuleType:
    """Make a package module and register it.

    Args:
        name: its full name.
        folder: where its submodules are, or None for a package without files.

    Returns:
        The module, in ``sys.modules``.
    """
    module = ModuleType(name)
    module.__path__ = [str(folder)] if folder is not None else []
    sys.modules[name] = module
    return module


def load(root: Path, files: dict[str, str]) -> None:
    """Check the downloaded code and make ``deimv2_engine`` importable (once per folder).

    Args:
        root: the folder of the downloaded code.
        files: the path of each file in the repository and its SHA-256.

    Raises:
        CodeMismatch: if a file is missing or differs.
    """
    verify(root, files)
    engine = root / ENGINE
    loaded = sys.modules.get(PACKAGE)
    if loaded is not None and list(getattr(loaded, "__path__", [])) == [str(engine)]:
        return
    for name in [name for name in sys.modules if name == PACKAGE or name.startswith(PACKAGE + ".")]:
        del sys.modules[name]  # the code of another folder
    package(PACKAGE, engine)
    core = package(f"{PACKAGE}.core")
    core.register = register  # type: ignore[attr-defined]
    package(f"{PACKAGE}.misc")
    dist = ModuleType(f"{PACKAGE}.misc.dist_utils")
    dist.get_world_size = get_world_size  # type: ignore[attr-defined]
    dist.is_dist_available_and_initialized = is_dist_available_and_initialized  # type: ignore[attr-defined]
    sys.modules[dist.__name__] = dist
    for name in SUBPACKAGES:
        package(f"{PACKAGE}.{name}", engine / name)


def module(name: str) -> ModuleType:
    """Import a module of the code (after ``load``).

    Args:
        name: its path under ``engine``, dotted (``deim.deim_decoder``).

    Returns:
        The module.
    """
    return importlib.import_module(f"{PACKAGE}.{name}")
