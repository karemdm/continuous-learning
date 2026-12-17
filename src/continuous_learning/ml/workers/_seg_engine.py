"""The networks of the semantic fine-tuning worker (``sem_finetune``): what the loop needs and which one runs.

``network`` builds ``_segformer.SegformerEngine`` when the spec names the ``segformer`` component
(``sem-finetune-segformer``) and ``_unet.UnetEngine`` otherwise (``sem-finetune-unet``). Neither imports a
heavy library before it builds its network. ``FakeEngine`` (tests only) is a tiny NumPy colour classifier
with the same contract.
"""

from pathlib import Path
from typing import Any, Protocol

import _segformer
import _unet
import numpy as np

SEGFORMER = "segformer"
FAKE_SIZE = 32


class Engine(Protocol):
    """What the loop needs from a network (``UnetEngine``, ``SegformerEngine`` or the test ``FakeEngine``)."""

    size: int
    mirror: bool
    mean: list[float]
    std: list[float]
    interpolation: str

    def plan(self, epochs: int) -> None:
        """Set the epochs of the schedule, before ``build``."""

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Build the network for the classes (from ``start`` on a warm start)."""

    def train_step(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        """Learn from one batch and give its loss."""

    def end_epoch(self) -> None:
        """Close an epoch."""

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        """Give the class probabilities (with the background plane first) of each image of a batch."""

    def state(self) -> Any:
        """Copy the weights."""

    def load_state(self, state: Any) -> None:
        """Put back the weights ``state`` copied."""

    def save(self, folder: Path) -> str:
        """Write the weights in the folder and give the file name."""

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights."""

    def export(self, target: Path, example: np.ndarray) -> np.ndarray:
        """Write the ONNX file and give what the network answers to the example."""

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries."""


def network(spec: dict[str, Any]) -> Engine:
    """Give the engine of the component the spec names.

    Args:
        spec: the spec of the job (``component.dino.id``).

    Returns:
        A ``SegformerEngine`` for the ``segformer`` component, else a ``UnetEngine``.
    """
    component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
    engine: Engine = (
        _segformer.SegformerEngine(spec) if component.get("id") == SEGFORMER else _unet.UnetEngine(spec)
    )
    return engine


class FakeEngine:
    """A tiny colour classifier with the contract of the network: the mean colour of each label.

    Args:
        spec: the spec of the job (``params.resolution``).
    """

    mirror = False
    mean = [0.0, 0.0, 0.0]
    std = [1.0, 1.0, 1.0]
    interpolation = "bilinear"

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.size = FAKE_SIZE if not params.get("resolution") else _unet.snap(int(params["resolution"]))
        self.size = int(params.get("tile_size") or 0) or self.size
        self.colours = np.zeros((1, 3), np.float32)
        self.sums = np.zeros((1, 3), np.float64)
        self.counts = np.zeros(1, np.float64)

    def plan(self, epochs: int) -> None:
        """Nothing to schedule.

        Args:
            epochs: the epochs (unused).
        """

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Start the means at zero, or from the means of an earlier version.

        Args:
            classes: the class ids.
            pretrained: unused.
            start: the ``.npz`` of an earlier version.
        """
        count = len(classes) + 1
        self.colours = np.zeros((count, 3), np.float32)
        self.sums = np.zeros((count, 3), np.float64)
        self.counts = np.zeros(count, np.float64)
        if start is not None:
            with np.load(start) as stored:
                self.colours = stored["colours"].astype(np.float32)

    def train_step(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        """Add the colours of the batch to the means of their labels.

        Args:
            pixels: float32 ``(N, 3, s, s)``.
            masks: int ``(N, s, s)``.

        Returns:
            The mean distance of a pixel to the mean of its label.
        """
        flat = pixels.transpose(0, 2, 3, 1).reshape(-1, 3)
        labels = masks.reshape(-1)
        for label in range(len(self.counts)):
            chosen = flat[labels == label]
            if len(chosen):
                self.sums[label] += chosen.sum(axis=0)
                self.counts[label] += len(chosen)
        seen = self.counts > 0
        self.colours[seen] = (self.sums[seen] / self.counts[seen, None]).astype(np.float32)
        return float(np.linalg.norm(flat - self.colours[labels], axis=1).mean())

    def end_epoch(self) -> None:
        """Nothing to close."""

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        """Give a softmax over the distance to each mean colour.

        Args:
            pixels: float32 ``(N, 3, s, s)``.

        Returns:
            float32 ``(N, labels, s, s)``.
        """
        distance = np.linalg.norm(pixels[:, None] - self.colours[None, :, :, None, None], axis=2)
        scaled = np.exp(-8.0 * (distance - distance.min(axis=1, keepdims=True)))
        probs: np.ndarray = (scaled / scaled.sum(axis=1, keepdims=True)).astype(np.float32)
        return probs

    def state(self) -> np.ndarray:
        """Copy the means.

        Returns:
            float32 ``(labels, 3)``.
        """
        return self.colours.copy()

    def load_state(self, state: np.ndarray) -> None:
        """Put back means.

        Args:
            state: what ``state`` returned.
        """
        self.colours = state.copy()

    def save(self, folder: Path) -> str:
        """Write the means.

        Args:
            folder: the folder of the artefact.

        Returns:
            The file name.
        """
        np.savez(folder / "model.npz", colours=self.colours)
        return "model.npz"

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Read the means of a version.

        Args:
            folder: the folder of the artefact.
            classes: the classes of the version.
            file: the file name.
        """
        self.build(classes, pretrained=False, start=folder / file)

    def export(self, target: Path, example: np.ndarray) -> np.ndarray:
        """Write a placeholder file and give what the stand-in answers.

        Args:
            target: the file.
            example: float32 ``(N, 3, s, s)``.

        Returns:
            The probabilities of the example.
        """
        target.write_bytes(b"fake-onnx")
        return self.predict(example)

    def versions(self) -> dict[str, str]:
        """Give no library versions.

        Returns:
            An empty dict.
        """
        return {}
