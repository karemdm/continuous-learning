"""The mean colour of each class: what the NumPy stand-ins of the fine-tuning networks learn (tests only).

``_seg_engine.FakeEngine`` (semantic) and ``_maskrcnn_fake.FakeEngine`` (instances) keep these means, write
them as ``model.npz`` and read them back; each adds its own training step and answer.
"""

from pathlib import Path

import numpy as np

MODEL_FILE = "model.npz"


class ColourMeans:
    """The mean colour of each label (0 is the background), with the files and the state of a network."""

    mirror = False

    def __init__(self) -> None:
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

    def end_epoch(self) -> None:
        """Nothing to close."""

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
        np.savez(folder / MODEL_FILE, colours=self.colours)
        return MODEL_FILE

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Read the means of a version.

        Args:
            folder: the folder of the artefact.
            classes: the classes of the version.
            file: the file name.
        """
        self.build(classes, pretrained=False, start=folder / file)

    def versions(self) -> dict[str, str]:
        """Give no library versions.

        Returns:
            An empty dict.
        """
        return {}
