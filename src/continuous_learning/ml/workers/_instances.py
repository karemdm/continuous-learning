"""The ``instances/<image id>.npz`` file of an ``instance_masks`` family (docs/models/README.md 2.3.2).

Shared by the families that write masks (`fake_instance`, `ins_derived_boxsam`), one format in one place.
NumPy only.
"""

from pathlib import Path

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
    np.savez(
        path,
        size=np.array([size[1], size[0]], dtype=np.int32),
        classes=np.array([name for name, _, _ in found], dtype="U32"),
        scores=np.array([score for _, _, score in found], dtype=np.float32),
        counts=np.array([item for part in encoded for item in part], dtype=np.int64),
        offsets=np.cumsum([0, *[len(part) for part in encoded]]).astype(np.int64),
    )
