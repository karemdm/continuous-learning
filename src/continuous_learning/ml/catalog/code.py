"""Model code a component downloads on demand: pinned to a commit, each file with its SHA-256.

Some networks run code their authors publish under a licence that does not allow every use (DEIMv2: research
and other non-commercial use only), so it is not shipped with the application. The component file names it in
a ``code`` block: the raw address of the repository, the pinned commit, the licence, whether it is for
non-commercial use only, and every file with its SHA-256 and size. It is downloaded with the weights, only
after the person accepted the licence (``ml/catalog/weights.py``), to
``<workspace>/cache/code/<component>-<commit[:8]>/`` with the layout of the repository; the worker checks the
hashes again before importing it.
"""

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CODE_FOLDER = Path("cache") / "code"
CODE_HOST = "https://raw.githubusercontent.com/"  # the only place code comes from
COMMIT = re.compile(r"^[0-9a-f]{40}$")
SHA256 = re.compile(r"^[0-9a-f]{64}$")
SAFE_PATH = re.compile(r"^[A-Za-z0-9_]+(/[A-Za-z0-9_]+)*\.(py|md)$")


class CodeError(ValueError):
    """A ``code`` block breaks the contract; the message names the field."""


@dataclass(frozen=True)
class CodeFile:
    """One pinned file of the code.

    Attributes:
        path: its path in the repository (``engine/deim/deim.py``).
        sha256: its SHA-256.
        bytes: its size.
    """

    path: str
    sha256: str
    bytes: int


@dataclass(frozen=True)
class Code:
    """The model code of a component, downloaded on demand.

    Attributes:
        source: the raw address of the repository (``https://raw.githubusercontent.com/<owner>/<repo>``).
        revision: the pinned commit (40 hex digits).
        licence: the name of its licence.
        licence_file: the path of the licence in the repository (also downloaded).
        non_commercial: the licence allows research and other non-commercial use only.
        files: the files, the licence among them.
    """

    source: str
    revision: str
    licence: str
    licence_file: str
    non_commercial: bool
    files: tuple[CodeFile, ...]

    @property
    def bytes(self) -> int:
        """The size of all the files."""
        return sum(item.bytes for item in self.files)

    def url(self, item: CodeFile) -> str:
        """Give the download address of a file at the pinned commit.

        Args:
            item: one of ``files``.

        Returns:
            ``<source>/<revision>/<path>``.
        """
        return f"{self.source.rstrip('/')}/{self.revision}/{item.path}"

    def licence_url(self) -> str:
        """Give the page of the licence at the pinned commit, for the person to read.

        Returns:
            ``https://github.com/<owner>/<repo>/blob/<revision>/<licence_file>``.
        """
        repository = self.source.removeprefix(CODE_HOST).strip("/")
        return f"https://github.com/{repository}/blob/{self.revision}/{self.licence_file}"

    def hashes(self) -> dict[str, str]:
        """Give the SHA-256 of each file of Python code (what the worker checks before importing).

        Returns:
            ``{path: sha256}``.
        """
        return {item.path: item.sha256 for item in self.files if item.path.endswith(".py")}


def _file(entry: Any) -> CodeFile:
    """Read one entry of ``code.files``.

    Args:
        entry: ``{path, sha256, bytes}``.

    Returns:
        The file.

    Raises:
        CodeError: if a field is missing or wrong.
    """
    if not isinstance(entry, dict):
        raise CodeError("code.files: each entry must be an object")
    path, sha256, size = entry.get("path"), entry.get("sha256"), entry.get("bytes")
    if not isinstance(path, str) or not SAFE_PATH.match(path):
        raise CodeError("code.files.path: must be a relative path of .py or .md files")
    if not isinstance(sha256, str) or not SHA256.match(sha256):
        raise CodeError("code.files.sha256: must be 64 hex digits")
    if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
        raise CodeError("code.files.bytes: must be a positive whole number")
    return CodeFile(path, sha256, size)


def parse_code(data: dict[str, Any]) -> Code | None:
    """Read the ``code`` block of a component file.

    Args:
        data: the component file.

    Returns:
        The code, or None when the component has no ``code`` block.

    Raises:
        CodeError: if the block breaks the contract.
    """
    block = data.get("code")
    if block is None:
        return None
    if not isinstance(block, dict):
        raise CodeError("code: must be an object")
    source, revision = block.get("source"), block.get("revision")
    if not isinstance(source, str) or not source.startswith(CODE_HOST):
        raise CodeError(f"code.source: must be an address under {CODE_HOST}")
    if not isinstance(revision, str) or not COMMIT.match(revision):
        raise CodeError("code.revision: must be a commit of 40 hex digits")
    licence, licence_file = block.get("licence"), block.get("licence_file")
    non_commercial = block.get("non_commercial")
    if not isinstance(licence, str) or not licence:
        raise CodeError("code.licence: must name the licence")
    if not isinstance(non_commercial, bool):
        raise CodeError("code.non_commercial: must be true or false")
    files = block.get("files")
    if not isinstance(files, list) or not files:
        raise CodeError("code.files: must list the files")
    parsed = tuple(_file(entry) for entry in files)
    if licence_file not in {item.path for item in parsed}:
        raise CodeError("code.licence_file: must be one of the files")
    return Code(source, revision, licence, str(licence_file), non_commercial, parsed)


def code_folder(workspace_root: Path, component_id: str, code: Code) -> Path:
    """Give where the code of a component is kept.

    Args:
        workspace_root: the workspace.
        component_id: the component.
        code: its code.

    Returns:
        ``<workspace>/cache/code/<component>-<revision[:8]>``.
    """
    return workspace_root / CODE_FOLDER / f"{component_id}-{code.revision[:8]}"


def code_ready(workspace_root: Path, component_id: str, code: Code | None) -> bool:
    """Tell whether the code of a component is downloaded (no download needed).

    Args:
        workspace_root: the workspace.
        component_id: the component.
        code: its code, or None for a component without one.

    Returns:
        True without code, or when every file is there with its pinned size (the SHA-256 was checked when it
        was downloaded, and the worker checks it again).
    """
    if code is None:
        return True
    folder = code_folder(workspace_root, component_id, code)
    for item in code.files:
        try:
            if (folder / item.path).stat().st_size != item.bytes:
                return False
        except OSError:
            return False
    return True
