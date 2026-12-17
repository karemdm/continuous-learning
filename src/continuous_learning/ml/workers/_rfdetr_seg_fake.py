"""The NumPy stand-in for RF-DETR segmentation of ``ins-finetune-rfdetr`` (tests only).

It has the contract of ``_rfdetr_seg.RfDetrSegEngine``, so the loop, the files and the protocol of the worker
run without the network.
"""

from pathlib import Path
from typing import Any

import numpy as np

FAKE_GRID = 16  # side of the mask logits of the stand-in
FAKE_LOGIT = 8.0


class FakeEngine:
    """A tiny NumPy stand-in for RF-DETR segmentation: one mask per class, the mean mask of that class.

    The score of a class is near 1 when the mean colour of an image is near the mean colour of the training
    images of that class. Training moves the means towards each batch, so the epochs, the best epoch and the
    files behave as with the network.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.size = FAKE_GRID
        self.mirror = False  # its masks are the mean of the class: a mirror would move them
        self.mean = [0.0, 0.0, 0.0]
        self.std = [1.0, 1.0, 1.0]
        self.interpolation = "bilinear"
        self.rate = 0.5
        self.masks = np.zeros((0, FAKE_GRID, FAKE_GRID), np.float32)
        self.colours = np.zeros((0, 3), np.float32)
        self.seen = np.zeros(0, np.float32)

    def grid(self) -> int:
        """Give the side of the grid of the mask logits.

        Returns:
            The side.
        """
        return FAKE_GRID

    def plan(self, accumulate: int, epochs: int) -> None:
        """Do nothing: the stand-in steps at every batch.

        Args:
            accumulate: the batches per optimiser step.
            epochs: the epochs of the schedule.
        """

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, Any]] | None = None,
    ) -> None:
        """Start with no knowledge of the classes, or with the means of an earlier version.

        Args:
            classes: the class ids.
            pretrained: ignored.
            start: the ``model.npz`` of an earlier version with the same classes (a warm start).
            examples: ignored.
        """
        count = len(classes)
        self.masks = np.zeros((count, FAKE_GRID, FAKE_GRID), np.float32)
        self.colours = np.full((count, 3), 0.5, np.float32)
        self.seen = np.zeros(count, np.float32)
        if start is not None:
            with np.load(start, allow_pickle=False) as stored:
                self.load_state({key: stored[key] for key in ("masks", "colours", "seen")})

    def train_step(
        self, pixels: np.ndarray, targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> float:
        """Move the means of the classes of a batch towards it.

        Args:
            pixels: ``(N, 3, size, size)``.
            targets: per image, its boxes, class numbers and masks ``(n, grid, grid)``.

        Returns:
            The mean distance before the step.
        """
        losses = []
        for image, (_, classes, masks) in zip(pixels, targets, strict=True):
            colour = image.reshape(3, -1).mean(axis=1)
            for mask, number in zip(masks, classes, strict=True):
                losses.append(float(np.abs(self.masks[number] - mask).mean()))
                self.masks[number] += self.rate * (mask.astype(np.float32) - self.masks[number])
                self.colours[number] += self.rate * (colour - self.colours[number])
                self.seen[number] = 1.0
        return float(np.mean(losses)) if losses else 0.0

    def end_epoch(self) -> None:
        """Slow the learning down, like a schedule."""
        self.rate *= 0.8

    def predict(self, pixels: np.ndarray) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Give one mask per learnt class.

        Args:
            pixels: ``(N, 3, size, size)``.

        Returns:
            Per image: class numbers, scores and mask logits.
        """
        learnt = np.flatnonzero(self.seen > 0)
        found = []
        for image in pixels:
            colour = image.reshape(3, -1).mean(axis=1)
            distance = np.abs(self.colours[learnt] - colour).mean(axis=1)
            scores = np.exp(-4.0 * distance).astype(np.float32)
            logits = np.where(self.masks[learnt] > 0.5, FAKE_LOGIT, -FAKE_LOGIT).astype(np.float32)
            found.append((learnt.astype(np.int64), scores, logits))
        return found

    def state(self) -> dict[str, np.ndarray]:
        """Copy the means.

        Returns:
            The arrays.
        """
        return {"masks": self.masks.copy(), "colours": self.colours.copy(), "seen": self.seen.copy()}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Put the means back.

        Args:
            state: a copy from ``state``.
        """
        self.masks, self.colours, self.seen = state["masks"], state["colours"], state["seen"]

    def save(self, folder: Path) -> str:
        """Write the means.

        Args:
            folder: the ``weights`` folder.

        Returns:
            The file name.
        """
        name = "model.npz"
        with (folder / name).open("wb") as handle:
            np.savez(handle, masks=self.masks, colours=self.colours, seen=self.seen)
        return name

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Read the means of a version.

        Args:
            folder: the ``weights`` folder.
            classes: the classes of the version.
            file: the file name.
        """
        self.build(classes, False)
        with np.load(folder / file, allow_pickle=False) as stored:
            self.load_state({key: stored[key] for key in ("masks", "colours", "seen")})

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries.

        Returns:
            ``{numpy}``.
        """
        return {"numpy": np.__version__}
