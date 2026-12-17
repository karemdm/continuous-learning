"""The DINOv2 patch tokens the matching workers compare: the real network through timm, and a NumPy stand-in.

``DinoAdapter`` reads the ``dino`` component of the spec (model, cached weights, input size, normalisation)
and gives the patch tokens of the last block, after its norm, as a ``(side, side, D)`` grid. ``FakeDino``
keeps the same contract for the tests, without weights.
"""

import importlib
from pathlib import Path
from typing import Any

import _embedding
import numpy as np
from PIL import Image

DEFAULT_DINO_SIZE = 448
FAKE_GRID = 8


class FakeDino:
    """A tiny NumPy stand-in for DINOv2: the tokens of a patch are its mean colour and a constant.

    Args:
        spec: the content of ``spec.json`` (unused).
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    def load(self) -> None:
        """Do nothing: there are no weights."""

    def patches(self, rgb: np.ndarray) -> np.ndarray:
        """Give the token grid of an image.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            float32 ``(8, 8, 4)``.
        """
        small = Image.fromarray(rgb).resize((FAKE_GRID, FAKE_GRID), Image.Resampling.BILINEAR)
        colour = np.asarray(small, dtype=np.float32) / 255.0
        return np.concatenate([colour, np.full((FAKE_GRID, FAKE_GRID, 1), 0.2, np.float32)], axis=2)


class DinoAdapter:
    """DINOv2 through timm: the patch tokens of the last block, after its norm.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
        self.model_name = str(component.get("model", "vit_small_patch14_dinov2.lvd142m"))
        self.weights = component.get("weights")
        self.size = int(component.get("size", DEFAULT_DINO_SIZE))
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bicubic"))
        self.device = str(spec.get("device") or "cpu")
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.torch: Any = None
        self.model: Any = None

    def load(self) -> None:
        """Build the network on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        self.torch = importlib.import_module("torch")
        timm = importlib.import_module("timm")
        self.torch.manual_seed(self.seed)
        options: dict[str, Any] = {"num_classes": 0, "img_size": self.size, "pretrained": False}
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)

    def patches(self, rgb: np.ndarray) -> np.ndarray:
        """Give the token grid of an image.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            float32 ``(size / 14, size / 14, D)``.
        """
        pixels = _embedding.preprocess(
            Image.fromarray(rgb), self.size, self.mean, self.std, self.interpolation
        )
        torch = self.torch
        with torch.inference_mode():
            tokens = self.model.forward_features(torch.from_numpy(pixels[None]).to(self.device)).float()
        grid = tokens[0, int(getattr(self.model, "num_prefix_tokens", 1)) :].cpu().numpy()
        side = int(round(np.sqrt(grid.shape[0])))
        result: np.ndarray = grid.reshape(side, side, -1).astype(np.float32)
        return result
