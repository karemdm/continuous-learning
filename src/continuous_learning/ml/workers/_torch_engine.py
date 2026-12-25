"""What the PyTorch engines of the segmentation families share: the schedule, the best epoch and the weights.

The engine of a family subclasses ``TorchEngine`` and keeps what differs (the network, the training step, the
prediction and the export). ``safetensors`` is imported when a file is written or read, so this module loads
without it.
"""

import importlib
from pathlib import Path
from typing import Any

WEIGHTS_FILE = "model.safetensors"
CHECK_SIZE = 64


class TorchEngine:
    """The methods of an engine over one network (``net``) with a learning rate schedule (``schedule``)."""

    epochs: int
    net: Any
    schedule: Any

    def plan(self, epochs: int) -> None:
        """Set the epochs of the cosine schedule, before ``build``.

        Args:
            epochs: how many epochs the training runs at most.
        """
        self.epochs = max(1, epochs)

    def check_size(self) -> int:
        """Give the small input side of the self-check.

        Returns:
            ``CHECK_SIZE``.
        """
        return CHECK_SIZE

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Build the network for the classes, pretrained or from an earlier version (each engine has its own).

        Args:
            classes: the class ids of the job.
            pretrained: load the pretrained weights of the component (false: random).
            start: a weights file of an earlier version with the same classes (a warm start).

        Raises:
            NotImplementedError: always; the engine of a family builds its own network.
        """
        raise NotImplementedError

    def end_epoch(self) -> None:
        """Close an epoch: one step of the learning rate schedule."""
        self.schedule.step()

    def state(self) -> dict[str, Any]:
        """Copy the weights (to keep the best epoch).

        Returns:
            The state dict, on the CPU.
        """
        return {name: value.detach().cpu().clone() for name, value in self.net.state_dict().items()}

    def load_state(self, state: dict[str, Any]) -> None:
        """Put back weights taken with ``state``.

        Args:
            state: what ``state`` returned.
        """
        self.net.load_state_dict(state)

    def save(self, folder: Path) -> str:
        """Write the weights.

        Args:
            folder: the folder of the artefact.

        Returns:
            The file name.
        """
        safetensors = importlib.import_module("safetensors.torch")
        state = {name: value.contiguous() for name, value in self.state().items()}
        safetensors.save_file(state, str(folder / WEIGHTS_FILE))
        return WEIGHTS_FILE

    def load_weights(self, file: Path) -> None:
        """Load a weights file written by ``save`` into the network.

        Args:
            file: the file.

        Raises:
            ValueError: if the weights do not fit the network.
        """
        safetensors = importlib.import_module("safetensors.torch")
        try:
            self.net.load_state_dict(safetensors.load_file(str(file)))
        except RuntimeError as error:
            raise ValueError(f"the weights file does not fit the network: {error}") from error

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights.

        Args:
            folder: the folder of the artefact.
            classes: the classes of the version.
            file: the weights file name.
        """
        self.build(classes, pretrained=False, start=folder / file)
