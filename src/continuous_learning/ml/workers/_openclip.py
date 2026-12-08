"""The image tower of an OpenCLIP checkpoint (BioCLIP), for the backbone worker.

The checkpoints of these networks hold an image tower and a text tower. Only the image tower is kept: the
network is built from its architecture name (``config.openclip_model``), the weights file the server
downloaded and checked is loaded into it, and the text tower is dropped. Nothing is downloaded here, and a
``.bin`` file is read with ``weights_only=True`` (tensors only, no pickled code).
"""

from pathlib import Path
from typing import Any

import open_clip
import torch
from safetensors.torch import load_file

SAFETENSORS = ".safetensors"
WRAPPER_KEY = "state_dict"  # some checkpoints keep the tensors under this key
PARALLEL_PREFIX = "module."  # and some were saved from a data-parallel wrapper


def read_state(path: Path) -> dict[str, Any]:
    """Read the tensors of a checkpoint file.

    Args:
        path: a ``.safetensors`` file or a PyTorch ``.bin`` file.

    Returns:
        The state dictionary, without a data-parallel prefix on its names.
    """
    if path.suffix == SAFETENSORS:
        state: dict[str, Any] = load_file(str(path))
    else:
        state = torch.load(str(path), map_location="cpu", weights_only=True)
    state = dict(state.get(WRAPPER_KEY, state))
    return {name.removeprefix(PARALLEL_PREFIX): value for name, value in state.items()}


def build_image_tower(architecture: str, weights: Path | None) -> Any:
    """Build the image tower of an OpenCLIP network.

    Args:
        architecture: the OpenCLIP architecture name (``ViT-B-16``).
        weights: the checkpoint file, or None for random weights (tests).

    Returns:
        The image tower in evaluation mode: float32 ``(N, 3, size, size)`` to ``(N, embed_dim)``, not yet
        normalised.
    """
    model = open_clip.create_model(architecture, pretrained=None)
    if weights is not None:
        model.load_state_dict(read_state(weights))
    tower = model.visual
    del model
    return tower.eval()
