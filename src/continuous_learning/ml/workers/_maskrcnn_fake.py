"""The NumPy stand-in for Mask R-CNN of ``ins-finetune-maskrcnn`` (tests only).

It has the contract of ``_maskrcnn.MaskRcnnEngine``: one object per class, the pixels close to the mean colour
of that class, so the loop, the files and the protocol of the worker run without PyTorch.
"""

from pathlib import Path
from typing import Any

import numpy as np
from _colour_means import ColourMeans

Found = tuple[np.ndarray, np.ndarray, np.ndarray]  # labels, scores and masks of one image
Target = tuple[np.ndarray, np.ndarray, np.ndarray]  # boxes, labels from 1 and masks of one image


class FakeEngine(ColourMeans):  # type: ignore[misc,unused-ignore]  # a sibling module is Any to mypy
    """A tiny colour matcher with the contract of the network: one object per class, where its colour is.

    Args:
        spec: the spec of the job (unused).
    """

    size = 0
    TOLERANCE = 0.3

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__()

    def train_step(self, images: list[np.ndarray], targets: list[Target]) -> float:
        """Add the colours of the objects to the mean of their class.

        Args:
            images: float32 ``(3, h, w)``.
            targets: boxes, labels from 1 and masks per image.

        Returns:
            The mean distance of an object pixel to the mean of its class.
        """
        distances: list[float] = []
        for image, (_, labels, masks) in zip(images, targets, strict=True):
            for label, mask in zip(labels, masks, strict=True):
                pixels = image[:, mask].T
                self.sums[label] += pixels.sum(axis=0)
                self.counts[label] += len(pixels)
                self.colours[label] = (self.sums[label] / self.counts[label]).astype(np.float32)
                distances.append(float(np.linalg.norm(pixels - self.colours[label], axis=1).mean()))
        return float(np.mean(distances)) if distances else 0.0

    def predict(self, images: list[np.ndarray]) -> list[Found]:
        """Give, per class seen, the pixels close to its colour as one object.

        Args:
            images: float32 ``(3, h, w)``.

        Returns:
            Per image the labels, scores and masks.
        """
        found: list[Found] = []
        for image in images:
            labels, scores, masks = [], [], []
            for label in range(1, len(self.colours)):
                if not self.counts[label]:
                    continue
                close = np.linalg.norm(image - self.colours[label][:, None, None], axis=0) < self.TOLERANCE
                if close.any():
                    labels.append(label)
                    scores.append(float(close.mean()) * 0.5 + 0.5)
                    masks.append(close)
            shape = image.shape[1:]
            found.append(
                (
                    np.array(labels, np.int64),
                    np.array(scores, np.float32),
                    np.stack(masks) if masks else np.zeros((0, *shape), bool),
                )
            )
        return found

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Read the means of a version.

        Args:
            folder: the folder of the artefact.
            classes: the classes of the version.
            file: the file name.
        """
        super().load(folder, classes, file)
        self.counts[1:] = 1
