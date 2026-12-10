"""The test family ``fake-semantic``: deterministic class probabilities around the mean box of each class.

It produces ``region_probs`` (``regions/<image id>.npz``, docs/models/README.md 2.3.2): a float16
``(C, g, g)`` grid in 0 to 1, with ``g`` the parameter ``grid`` (the core stretches it to the image), and
learns nothing about the pixels (see ``_fake_masks``). The cells of the mean box of a class get a high
probability for it, the others a low one, with a noise seeded by the SHA-256 of the image bytes and the
seed. The probabilities are real scores (``provides_scores``), so the threshold slider and the region
levels apply.
"""

from pathlib import Path
from typing import Any

import _common
import numpy as np
from _fake_masks import MIDDLE, FakeMasks, image_rng
from numpy.typing import NDArray

LOW = 0.25  # the noise outside a class is between 0 and this
HIGH = (0.6, 1.0)  # the probability inside the mean box of its class
JITTER = 0.03  # how far the edges of the mean box move, relative to the image


def image_probs(
    data: bytes, model: dict[str, dict[str, Any]], classes: list[str], seed: int, grid: int
) -> NDArray[np.float16]:
    """Predict the class probabilities of one image from its bytes.

    Args:
        data: the bytes of the image file.
        model: class id to its mean box.
        classes: the class ids of the job, in the order of the planes.
        seed: the seed of the job.
        grid: the side of the probability grid.

    Returns:
        ``(len(classes), grid, grid)`` float16 in 0 to 1.
    """
    rng = image_rng(data, seed)
    centres = (np.arange(grid) + 0.5) / grid
    probs = rng.uniform(0.0, LOW, size=(len(classes), grid, grid))
    for index, name in enumerate(classes):
        x, y, w, h = model.get(name, {"bbox": MIDDLE})["bbox"]
        left, top = x + rng.normal(0.0, JITTER), y + rng.normal(0.0, JITTER)
        right, bottom = left + w + rng.normal(0.0, JITTER), top + h + rng.normal(0.0, JITTER)
        rows = (centres >= top) & (centres <= bottom)
        columns = (centres >= left) & (centres <= right)
        inside = rows[:, None] & columns[None, :]
        probs[index][inside] = rng.uniform(HIGH[0], HIGH[1], size=int(inside.sum()))
    clipped: NDArray[np.float16] = np.clip(probs, 0.0, 1.0).astype(np.float16)
    return clipped


class Family(FakeMasks):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The worker of ``fake-semantic``.

    Args:
        spec: the content of ``spec.json``.
    """

    folder = "regions"

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.grid = int(self.params.get("grid", 16))

    def write_image(
        self, path: Path, data: bytes, size: tuple[int, int], model: dict[str, dict[str, Any]]
    ) -> None:
        """Write the regions of one image.

        Args:
            path: the ``.npz`` file.
            data: the bytes of the image.
            size: its width and height in pixels (the grid does not depend on it).
            model: class id to its mean box.
        """
        classes = self.classes or sorted(model)
        _common.save_npz(
            path,
            classes=np.array(classes, dtype="U32"),
            probs=image_probs(data, model, classes, self.seed, self.grid),
        )

    def check_image(self, model: dict[str, dict[str, Any]], data: bytes, size: tuple[int, int]) -> None:
        """Check that two predictions of the same image are equal and valid.

        Args:
            model: class id to its mean box.
            data: the bytes of an image.
            size: its width and height (unused).

        Raises:
            ValueError: if the predictions differ or a probability is out of 0 to 1.
        """
        classes = sorted(model)
        first = image_probs(data, model, classes, self.seed, self.grid)
        second = image_probs(data, model, classes, self.seed, self.grid)
        valid = np.isfinite(first).all() and first.min() >= 0 and first.max() <= 1
        if not np.array_equal(first, second) or not valid:
            raise ValueError("fake regions failed their check")
