"""The ``instances/<image id>.npz`` file of an ``instance_masks`` family (docs/models/README.md 2.3.2).

Shared by the families that write masks (`fake_instance`, `ins_derived_boxsam`), one format in one place.
NumPy only. The file is written whole or not at all (``_common.save_npz``), so a job that resumes after a
restart can keep it.
"""

from pathlib import Path

import _common
import numpy as np
from numpy.typing import NDArray

Mask = NDArray[np.bool_]
Found = list[tuple[str, Mask, float]]


def runs(mask: Mask) -> list[int]:
    """Encode a mask as COCO run-lengths (column-major, the first run of background).

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        The runs, which add up to the pixels of the image.
    """
    flat = mask.ravel(order="F")
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = [int(item) for item in np.diff(np.concatenate(([0], change, [flat.size])))]
    return [0, *counts] if flat[0] else counts


def write_instances(path: Path, size: tuple[int, int], found: Found) -> None:
    """Write the ``instances/<image id>.npz`` file of an image.

    Args:
        path: the file.
        size: the width and height of the image in pixels.
        found: ``(class id, mask, score)`` of each object.
    """
    encoded = [runs(mask) for _, mask, _ in found]
    _common.save_npz(
        path,
        size=np.array([size[1], size[0]], dtype=np.int32),
        classes=np.array([name for name, _, _ in found], dtype="U32"),
        scores=np.array([score for _, _, score in found], dtype=np.float32),
        counts=np.array([item for part in encoded for item in part], dtype=np.int64),
        offsets=np.cumsum([0, *[len(part) for part in encoded]]).astype(np.int64),
    )


def mask_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Give the IoU of every pair of masks.

    Args:
        first: booleans ``(N, h, w)``.
        second: booleans ``(M, h, w)``.

    Returns:
        float64 ``(N, M)``; 0 for two empty masks.
    """
    one = first.reshape(len(first), -1).astype(np.float64)
    two = second.reshape(len(second), -1).astype(np.float64)
    inter = one @ two.T
    union = one.sum(axis=1)[:, None] + two.sum(axis=1)[None, :] - inter
    result: np.ndarray = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return result
