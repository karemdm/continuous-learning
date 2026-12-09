"""Helpers the workers share: reading a JSON lines file and scaling rows to unit length.

Standard library and NumPy only. A worker imports it as a neighbour (``import _common``), the same way it
imports ``_protocol``, because workers run as scripts in the ML Python.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np


def read_lines(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file.

    Args:
        path: the file.

    Returns:
        One object per non-empty line.
    """
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]


def normalise(vectors: np.ndarray) -> np.ndarray:
    """Scale every row to length 1.

    Args:
        vectors: ``(n, dim)``.

    Returns:
        float32 rows of norm 1 (a zero row stays zero).
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    result: np.ndarray = (vectors / np.maximum(norms, 1e-12)).astype(np.float32)
    return result
