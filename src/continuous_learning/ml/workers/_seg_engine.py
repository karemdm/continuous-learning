"""The networks of the semantic fine-tuning worker (``sem_finetune``): what the loop needs and which one runs.

``network`` builds ``_segformer.SegformerEngine`` when the spec names the ``segformer`` component
(``sem-finetune-segformer``) and ``_unet.UnetEngine`` otherwise (``sem-finetune-unet``). Neither imports a
heavy library before it builds its network.
"""

from pathlib import Path
from typing import Any, Protocol

import _segformer
import _unet
import numpy as np

SEGFORMER = "segformer"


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
