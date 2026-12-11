"""The networks of the DETR fine-tuning worker: the contract of the loop, the NumPy stand-in, the choice.

``Engine`` is what ``det_finetune.Family`` needs from a network; ``FakeEngine`` is a tiny NumPy detector with
that contract (tests only, ``spec["test"]["fake"]``); ``engine_class`` picks ``_rfdetr.RfDetrEngine``,
``_dfine.DFineEngine`` or ``_deimv2.DeimEngine`` from the component of a job (``ENGINES``).
"""

from pathlib import Path
from typing import Any, Protocol

import _deimv2
import _det_metrics
import _dfine
import _rfdetr
import numpy as np

FAKE_SIZE = 16
ENGINES: dict[str, type[_rfdetr.RfDetrEngine]] = {
    "rfdetr": _rfdetr.RfDetrEngine,
    "dfine": _dfine.DFineEngine,
    "deimv2": _deimv2.DeimEngine,
}


class Engine(Protocol):
    """What the loop needs from a network (``_rfdetr.RfDetrEngine`` or ``FakeEngine``)."""

    size: int
    mirror: bool
    mean: list[float]
    std: list[float]
    interpolation: str

    def plan(self, accumulate: int, epochs: int) -> None:
        """Set the batches per optimiser step and the epochs of the schedule, before ``build``."""

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, _det_metrics.Target]] | None = None,
    ) -> None:
        """Build the network for the classes (from ``start`` on a warm start; ``examples`` pick the rows)."""

    def train_step(self, pixels: np.ndarray, targets: list[_det_metrics.Target]) -> float:
        """Learn from one batch and give its loss."""

    def end_epoch(self) -> None:
        """Close an epoch."""

    def predict(self, pixels: np.ndarray) -> list[_det_metrics.Found]:
        """Give the boxes, classes and scores of each image of a batch."""

    def state(self) -> Any:
        """Copy the weights."""

    def load_state(self, state: Any) -> None:
        """Put weights back."""

    def save(self, folder: Path) -> str:
        """Write the weights and give the file name."""

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights."""

    def export(self, target: Path, example: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Write ``model.onnx`` and give the outputs of the network on the example."""

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries."""


class FakeEngine:
    """A tiny NumPy stand-in for RF-DETR: one box per class, where that class's boxes are on average.

    The score of a class is near 1 when the mean colour of an image is near the mean colour of the training
    images of that class. Training moves both means towards each batch, so the epochs, the best epoch and the
    files behave as with the network.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.size = FAKE_SIZE
        self.mirror = False  # its boxes are the mean of the class: a mirror would move them
        self.mean = [0.0, 0.0, 0.0]
        self.std = [1.0, 1.0, 1.0]
        self.interpolation = "bilinear"
        self.rate = 0.5
        self.boxes = np.zeros((0, 4), np.float32)
        self.colours = np.zeros((0, 3), np.float32)
        self.seen = np.zeros(0, np.float32)
        self.planned = (1, 1)

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, _det_metrics.Target]] | None = None,
    ) -> None:
        """Start with no knowledge of the classes, or with the means of an earlier version.

        Args:
            classes: the class ids.
            pretrained: ignored.
            start: the ``model.npz`` of an earlier version with the same classes (a warm start).
            examples: ignored.
        """
        count = len(classes)
        self.boxes = np.tile(np.asarray([[0.25, 0.25, 0.5, 0.5]], np.float32), (count, 1))
        self.colours = np.full((count, 3), 0.5, np.float32)
        self.seen = np.zeros(count, np.float32)
        if start is not None:
            with np.load(start, allow_pickle=False) as stored:
                self.load_state({key: stored[key] for key in ("boxes", "colours", "seen")})

    def train_step(self, pixels: np.ndarray, targets: list[_det_metrics.Target]) -> float:
        """Move the means of the classes of a batch towards it.

        Args:
            pixels: ``(N, 3, size, size)``.
            targets: per image, its relative ``(cx, cy, w, h)`` boxes and class numbers.

        Returns:
            The mean distance before the step.
        """
        losses = []
        for image, (boxes, classes) in zip(pixels, targets, strict=True):
            colour = image.reshape(3, -1).mean(axis=1)
            for box, number in zip(boxes, classes, strict=True):
                corner = np.asarray([box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]], np.float32)
                losses.append(float(np.abs(self.boxes[number] - corner).mean()))
                self.boxes[number] += self.rate * (corner - self.boxes[number])
                self.colours[number] += self.rate * (colour - self.colours[number])
                self.seen[number] = 1.0
        return float(np.mean(losses)) if losses else 0.0

    def plan(self, accumulate: int, epochs: int) -> None:
        """Keep the plan of the training (the fake steps at every batch).

        Args:
            accumulate: the batches per optimiser step.
            epochs: the epochs of the schedule.
        """
        self.planned = (accumulate, epochs)

    def end_epoch(self) -> None:
        """Slow the learning down, like a schedule."""
        self.rate *= 0.8

    def predict(self, pixels: np.ndarray) -> list[_det_metrics.Found]:
        """Give one box per learnt class.

        Args:
            pixels: ``(N, 3, size, size)``.

        Returns:
            Per image: boxes, class numbers and scores.
        """
        learnt = np.flatnonzero(self.seen > 0)
        found = []
        for image in pixels:
            colour = image.reshape(3, -1).mean(axis=1)
            distance = np.abs(self.colours[learnt] - colour).mean(axis=1)
            scores = np.exp(-4.0 * distance).astype(np.float32)
            found.append((self.boxes[learnt].copy(), learnt.astype(np.int64), scores))
        return found

    def state(self) -> dict[str, np.ndarray]:
        """Copy the means.

        Returns:
            The arrays.
        """
        return {"boxes": self.boxes.copy(), "colours": self.colours.copy(), "seen": self.seen.copy()}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Put the means back.

        Args:
            state: a copy from ``state``.
        """
        self.boxes, self.colours, self.seen = state["boxes"], state["colours"], state["seen"]

    def save(self, folder: Path) -> str:
        """Write the means.

        Args:
            folder: the ``weights`` folder.

        Returns:
            The file name.
        """
        name = "model.npz"
        with (folder / name).open("wb") as handle:
            np.savez(handle, boxes=self.boxes, colours=self.colours, seen=self.seen)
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
            self.load_state({key: stored[key] for key in ("boxes", "colours", "seen")})

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries.

        Returns:
            ``{numpy}``.
        """
        return {"numpy": np.__version__}

    def export(self, target: Path, example: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Write a stand-in file (it is not an ONNX model) and give the outputs of the means.

        Args:
            target: the ``model.onnx`` path.
            example: the batch.

        Returns:
            ``(scores, boxes)`` shaped like those of the network: one query per class.
        """
        target.write_bytes(b"fake")
        count = len(self.boxes)
        scores = np.zeros((len(example), count, count), np.float32)
        for index, (_, classes, values) in enumerate(self.predict(example)):
            scores[index, classes, classes] = values  # query i is class i
        boxes = np.tile(_det_metrics.to_centres(self.boxes)[None], (len(example), 1, 1)).astype(np.float32)
        return scores, boxes


def engine_class(spec: dict[str, Any]) -> type[_rfdetr.RfDetrEngine]:
    """Give the network of the component of a job.

    Args:
        spec: the content of ``spec.json`` (``component.detector.id``).

    Returns:
        The engine of ``ENGINES`` for that component; RF-DETR when the spec names none.
    """
    detector: dict[str, Any] = (spec.get("component") or {}).get("detector") or {}
    chosen: type[_rfdetr.RfDetrEngine] = ENGINES.get(str(detector.get("id") or "rfdetr"), ENGINES["rfdetr"])
    return chosen
