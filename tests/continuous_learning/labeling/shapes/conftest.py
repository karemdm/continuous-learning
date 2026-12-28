"""Helpers shared by the shape tests: pixel grids and disc masks."""

import numpy as np

WIDTH, HEIGHT = 120, 80


def grid():
    """The row and column index of every pixel of a WIDTH x HEIGHT picture."""
    return np.mgrid[:HEIGHT, :WIDTH]


def disc(cx, cy, radius):
    """A filled circle of ``radius`` around (``cx``, ``cy``) as a mask."""
    rows, cols = grid()
    return (cols - cx) ** 2 + (rows - cy) ** 2 < radius**2
