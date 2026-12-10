"""Helpers the workers share: JSON lines, rows of unit length and the support images the levels count.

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


def counts_in_levels(line: dict[str, Any]) -> bool:
    """Tell whether the core can count the guesses on a support image when it calibrates the levels.

    A guess counts only where a wrong one would be seen: on an image marked complete, or for a class marked
    absent there. A family by example scores only these support images leaving each one out.

    Args:
        line: a line of the dataset view (``complete``, ``absent``).

    Returns:
        True when the image is marked complete or has a class marked absent.
    """
    return bool(line.get("complete")) or bool(line.get("absent"))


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
