"""The text vectors already computed: one file per text and text tower, so a search asked again is instant.

``<workspace>/cache/text/<component>-<variant>-<sha256[:8]>/`` (the SHA-256 of the text checkpoint) holds
``<key>.npy`` for each text (``key``: the first 16 hex digits of the SHA-256 of the text, lower-cased with
single spaces: every tokenizer of these networks lower-cases) and, for a network whose stored image embeddings
come before the last projection of its image tower (Perception Encoder), ``head.npy``. A vector is written
only after the worker finished; a file that cannot be read counts as missing.
"""

import hashlib
from pathlib import Path

import numpy as np

from continuous_learning.core.storage import replace_file
from continuous_learning.ml.search.towers import TextTower

TEXT_FOLDER = Path("cache") / "text"
HEAD_FILE = "head.npy"
KEY_LENGTH = 16


def clean_query(text: str) -> str:
    """Write a text the way it is cached and sent to the worker.

    Args:
        text: what the person typed.

    Returns:
        Lower case, single spaces, no space at the ends.
    """
    return " ".join(text.lower().split())


def tower_folder(workspace_root: Path, tower: TextTower) -> Path:
    """Give the folder of a text tower.

    Args:
        workspace_root: the workspace.
        tower: the tower.

    Returns:
        ``<workspace>/cache/text/<component>-<variant>-<sha8>``.
    """
    return workspace_root / TEXT_FOLDER / f"{tower.component}-{tower.variant}-{tower.weights.sha256[:8]}"


def query_path(workspace_root: Path, tower: TextTower, query: str) -> Path:
    """Give the file of the vector of a text.

    Args:
        workspace_root: the workspace.
        tower: the tower.
        query: the text (cleaned here).

    Returns:
        ``<folder>/<key>.npy``.
    """
    key = hashlib.sha256(clean_query(query).encode("utf-8")).hexdigest()[:KEY_LENGTH]
    return tower_folder(workspace_root, tower) / f"{key}.npy"


def read_array(path: Path) -> np.ndarray | None:
    """Read a cached array.

    Args:
        path: the ``.npy`` file.

    Returns:
        float32, or None when the file is missing or damaged.
    """
    try:
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float32)
    except (OSError, ValueError):
        return None


def write_array(path: Path, array: np.ndarray) -> None:
    """Write a cached array (a temporary file moved into place).

    Args:
        path: the ``.npy`` file.
        array: the values.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part.npy")
    np.save(part, np.asarray(array, dtype=np.float32), allow_pickle=False)
    replace_file(part, path)


def read_text_vector(workspace_root: Path, tower: TextTower, query: str) -> np.ndarray | None:
    """Read the vector of a text.

    Args:
        workspace_root: the workspace.
        tower: the tower.
        query: the text.

    Returns:
        float32 ``(dim,)``, or None when it was not computed.
    """
    return read_array(query_path(workspace_root, tower, query))


def read_head(workspace_root: Path, tower: TextTower) -> np.ndarray | None:
    """Read the last projection of the image tower, when the network has one.

    Args:
        workspace_root: the workspace.
        tower: the tower.

    Returns:
        float32 ``(joint dim, stored dim)``, or None.
    """
    return read_array(tower_folder(workspace_root, tower) / HEAD_FILE)


def write_text_vector(
    workspace_root: Path, tower: TextTower, query: str, vector: np.ndarray, head: np.ndarray | None
) -> None:
    """Keep the vector of a text (and the image projection, first).

    Args:
        workspace_root: the workspace.
        tower: the tower.
        query: the text.
        vector: float32 ``(dim,)``.
        head: the image projection, or None.
    """
    if head is not None:
        write_array(tower_folder(workspace_root, tower) / HEAD_FILE, head)
    write_array(query_path(workspace_root, tower, query), vector)
