"""SegGPT in context, for the worker of ``sem-matching-seggpt`` (torch + transformers).

SegGPT (BAAI, Apache-2.0) reads a prompt, an example image with its painted mask, and paints the same kind of
region on a new image: the network is never trained and nothing is fitted, the masks of the person are the
prompt. The image and the prompt are squashed to ``SIDE`` pixels, stacked into one 896 x 448 canvas, and the
network fills in the lower half. A binary mask is painted white on black, so the probability of a pixel is how
white the network painted it. One prompt per class and shot; several shots are ensembled (the mean of the
predictions, or the ensemble of their features inside the network).

The architecture comes from the ``transformers`` library and the weights from the file the server downloaded
and checked (``model.safetensors``); no remote code is run. ``tiny`` builds a very small network with random
weights, for the tests.
"""

from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from transformers import SegGptConfig, SegGptForImageSegmentation

SIDE = 448  # the side of the image and of the prompt in pixels
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EMBEDDING = "semantic"  # the prompt is the class of a region, not one instance
THUMB = 16  # the side of the grey thumbnail that tells two support images apart
TINY: dict[str, Any] = {  # a network the size of a test: the same code path as the real one
    "hidden_size": 32,
    "num_hidden_layers": 6,
    "num_attention_heads": 2,
    "intermediate_hidden_state_indices": (3, 5),
    "merge_index": 2,
    "decoder_hidden_size": 16,
}


def build_model(weights: Path | None, tiny: bool, device: str) -> Any:
    """Build the network.

    Args:
        weights: the checkpoint file (``model.safetensors``), or None with ``tiny``.
        tiny: build the very small network with random weights (tests).
        device: the device.

    Returns:
        The network in evaluation mode.

    Raises:
        FileNotFoundError: if the weights are needed and the file is missing.
    """
    if tiny:
        small: Any = SegGptForImageSegmentation(SegGptConfig(**TINY))
        return small.eval().to(device)
    if weights is None or not weights.is_file():
        raise FileNotFoundError(f"weights file not found: {weights}")
    model: Any = SegGptForImageSegmentation(SegGptConfig())
    model.load_state_dict(load_file(str(weights)))
    return model.eval().to(device)


def squash(image: Image.Image, resample: Image.Resampling) -> Image.Image:
    """Resize a picture to the side of the network, the whole picture, nothing cropped.

    Args:
        image: the picture.
        resample: the filter.

    Returns:
        The ``SIDE`` x ``SIDE`` picture.
    """
    return image.resize((SIDE, SIDE), resample)


def to_tensor(pixels: np.ndarray) -> Any:
    """Normalise a picture for the network.

    Args:
        pixels: uint8 ``(SIDE, SIDE, 3)``.

    Returns:
        float32 ``(3, SIDE, SIDE)``.
    """
    scaled = pixels.astype(np.float32) / 255.0
    normal = (scaled - np.asarray(MEAN, dtype=np.float32)) / np.asarray(STD, dtype=np.float32)
    return torch.from_numpy(np.ascontiguousarray(normal.transpose(2, 0, 1)))


def paint(mask: np.ndarray) -> np.ndarray:
    """Paint a binary mask as the network reads it: white on black.

    Args:
        mask: booleans ``(SIDE, SIDE)``.

    Returns:
        uint8 ``(SIDE, SIDE, 3)``.
    """
    return np.repeat((mask.astype(np.uint8) * 255)[:, :, None], 3, axis=2)


def region_probability(
    model: Any, query: np.ndarray, prompts: list[tuple[np.ndarray, np.ndarray]], feature_ensemble: bool
) -> np.ndarray:
    """Give the probability of the class at every pixel of one image.

    Args:
        model: the network.
        query: the image, uint8 ``(SIDE, SIDE, 3)``.
        prompts: ``[(image uint8 (SIDE, SIDE, 3), mask bool (SIDE, SIDE))]``, one per shot.
        feature_ensemble: ensemble the features of the shots inside the network (more than one shot), else the
            predictions are averaged.

    Returns:
        float32 ``(SIDE, SIDE)`` in 0 to 1.
    """
    device = next(model.parameters()).device
    shots = len(prompts)
    pixels = to_tensor(query).unsqueeze(0).repeat(shots, 1, 1, 1)
    images = torch.stack([to_tensor(image) for image, _ in prompts])
    masks = torch.stack([to_tensor(paint(mask)) for _, mask in prompts])
    with torch.inference_mode():
        output = model(
            pixel_values=pixels.to(device),
            prompt_pixel_values=images.to(device),
            prompt_masks=masks.to(device),
            feature_ensemble=feature_ensemble and shots > 1,
            embedding_type=EMBEDDING,
        )
    lower = output.pred_masks[:, :, SIDE:, :].float().cpu()  # the network fills in the lower half
    colour = lower * torch.tensor(STD).view(1, 3, 1, 1) + torch.tensor(MEAN).view(1, 3, 1, 1)
    probability: np.ndarray = colour.clamp(0.0, 1.0).mean(dim=1).mean(dim=0).numpy()
    return probability.astype(np.float32)


def thumbnail(image: Image.Image) -> np.ndarray:
    """Give a small grey picture that tells two images apart.

    Args:
        image: the picture.

    Returns:
        float32 ``(THUMB * THUMB,)`` with zero mean and unit length.
    """
    grey = np.asarray(image.convert("L").resize((THUMB, THUMB), Image.Resampling.BILINEAR), dtype=np.float32)
    flat = grey.reshape(-1) - float(grey.mean())
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 0 else flat


def choose_shots(areas: list[float], looks: list[np.ndarray], shots: int) -> list[int]:
    """Choose the support images that become the prompts of a class: a large region first, then the unlike.

    Args:
        areas: the share of each candidate image the class covers.
        looks: the thumbnail of each candidate (``thumbnail``).
        shots: how many to choose.

    Returns:
        The positions of the chosen candidates, the first being the one with the largest region (a tie goes
        to the earlier one).
    """
    chosen = [int(np.argmax(areas))]
    while len(chosen) < min(shots, len(areas)):
        rest = [number for number in range(len(areas)) if number not in chosen]
        likeness = [max(float(looks[number] @ looks[other]) for other in chosen) for number in rest]
        chosen.append(rest[int(np.argmin(likeness))])
    return chosen
