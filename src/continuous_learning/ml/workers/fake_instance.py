"""The test family ``fake-instance``: deterministic object masks around the mean box of each class.

It produces ``instance_masks`` (``instances/<image id>.npz``, docs/models/README.md 2.3.2) and learns nothing
about the pixels (see ``_fake_masks``). A prediction gives every class ``objects_per_class`` rectangles around
its mean box, moved and scored by a random generator seeded with the SHA-256 of the image bytes and the seed.
Each rectangle also gets a near copy with a lower score, which the mask NMS of the core removes. With
``score_by_fit`` the score is the overlap of the rectangle with the mean box, so the best masks are the right
ones and Likely masks appear.
"""

from pathlib import Path
from typing import Any

import numpy as np
from _fake_masks import FakeMasks, image_rng
from numpy.typing import NDArray

Mask = NDArray[np.bool_]
Found = list[tuple[str, Mask, float]]
JITTER = 0.05  # how far a predicted centre moves from the mean, relative to the image
COPY_SCORE = 0.9  # the near copy keeps this share of the score
MIN_SIDE = 0.05


def rectangle(box: list[float], size: tuple[int, int]) -> Mask:
    """Paint a relative ``x, y, w, h`` box as a mask of at least one pixel.

    Args:
        box: the box, relative to the image.
        size: the width and height of the image in pixels.

    Returns:
        ``(height, width)`` booleans.
    """
    width, height = size
    left = min(width - 1, max(0, round(box[0] * width)))
    top = min(height - 1, max(0, round(box[1] * height)))
    right = min(width, max(left + 1, round((box[0] + box[2]) * width)))
    bottom = min(height, max(top + 1, round((box[1] + box[3]) * height)))
    mask = np.zeros((height, width), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def overlap(first: Mask, second: Mask) -> float:
    """Measure the intersection over union of two masks.

    Args:
        first: the first mask.
        second: the second mask of the same size.

    Returns:
        The IoU, from 0 to 1.
    """
    union = int(np.count_nonzero(first | second))
    return int(np.count_nonzero(first & second)) / union if union else 0.0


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


def image_masks(
    data: bytes,
    size: tuple[int, int],
    model: dict[str, dict[str, Any]],
    seed: int,
    per_class: int,
    by_fit: bool = False,
) -> Found:
    """Predict the object masks of one image from its bytes.

    Args:
        data: the bytes of the image file.
        size: the width and height of the image in pixels.
        model: class id to its mean box.
        seed: the seed of the job.
        per_class: the rectangles per class (each with a near copy).
        by_fit: score a mask by its overlap with the mean box instead of at random.

    Returns:
        ``(class id, mask, score)`` of each object, scores from 0 to 1.
    """
    rng = image_rng(data, seed)
    found: Found = []
    for name in sorted(model):
        x, y, w, h = model[name]["bbox"]
        mean = rectangle([x, y, w, h], size)
        for _ in range(per_class):
            side_w = float(np.clip(w * rng.uniform(0.8, 1.2), MIN_SIDE, 1.0))
            side_h = float(np.clip(h * rng.uniform(0.8, 1.2), MIN_SIDE, 1.0))
            left = float(np.clip(x + w / 2 + rng.normal(0.0, JITTER) - side_w / 2, 0.0, 1.0 - side_w))
            top = float(np.clip(y + h / 2 + rng.normal(0.0, JITTER) - side_h / 2, 0.0, 1.0 - side_h))
            mask = rectangle([left, top, side_w, side_h], size)
            score = float(rng.uniform(0.05, 1.0))
            if by_fit:
                score = max(0.05, overlap(mask, mean))
            near = rectangle([left + 1.0 / size[0], top, side_w, side_h], size)
            found.append((name, mask, round(score, 6)))
            found.append((name, near, round(score * COPY_SCORE, 6)))
    return found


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


class Family(FakeMasks):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The worker of ``fake-instance``.

    Args:
        spec: the content of ``spec.json``.
    """

    folder = "instances"

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.per_class = int(self.params.get("objects_per_class", 2))
        self.by_fit = bool(self.params.get("score_by_fit", False))

    def write_image(
        self, path: Path, data: bytes, size: tuple[int, int], model: dict[str, dict[str, Any]]
    ) -> None:
        """Write the instances of one image.

        Args:
            path: the ``.npz`` file.
            data: the bytes of the image.
            size: its width and height in pixels.
            model: class id to its mean box.
        """
        write_instances(path, size, image_masks(data, size, model, self.seed, self.per_class, self.by_fit))

    def check_image(self, model: dict[str, dict[str, Any]], data: bytes, size: tuple[int, int]) -> None:
        """Check that two predictions of the same image are equal and valid.

        Args:
            model: class id to its mean box.
            data: the bytes of an image.
            size: its width and height.

        Raises:
            ValueError: if the predictions differ, a mask is empty or a score is out of 0 to 1.
        """
        first = image_masks(data, size, model, self.seed, self.per_class)
        second = image_masks(data, size, model, self.seed, self.per_class)
        same = len(first) == len(second) and all(
            one[0] == two[0] and one[2] == two[2] and np.array_equal(one[1], two[1])
            for one, two in zip(first, second, strict=True)
        )
        valid = all(mask.any() and 0.0 <= score <= 1.0 for _, mask, score in first)
        if not same or not valid:
            raise ValueError("fake instances failed their check")
