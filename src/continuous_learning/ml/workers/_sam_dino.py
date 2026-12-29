"""What the matching workers that pair SAM 2.1 with DINOv2 share: both networks and the SAM cache.

``SamDino`` builds both networks from the spec (``component.sam`` for SAM, the spec itself for DINOv2; tiny
NumPy ones when ``spec["test"]["fake"]``), loads them on first use, and gives the SAM embedding of an image
from ``inputs.sam_cache`` when it is there.
"""

from pathlib import Path
from typing import Any

import _common
import _dino_patches
import _sam_adapters
import numpy as np


class SamDino:
    """SAM 2.1 and DINOv2, built once, with the cache of the SAM embeddings.

    Args:
        spec: the content of ``spec.json``.
        dino: the class of the real DINOv2 network (``DinoAdapter`` or one that extends it).
    """

    def __init__(self, spec: dict[str, Any], dino: Any = _dino_patches.DinoAdapter) -> None:
        self.stamp = _common.inputs_stamp(spec)  # the files of an earlier attempt are kept only for it
        inputs: dict[str, Any] = spec.get("inputs") or {}
        self.sam_cache = Path(str(inputs["sam_cache"])) if inputs.get("sam_cache") else None
        components: dict[str, Any] = spec.get("component") or {}
        fake = bool((spec.get("test") or {}).get("fake"))
        sam_spec = {**spec, "component": components.get("sam") or {}}
        self.sam: _sam_adapters.FakeAdapter | _sam_adapters.Sam2Adapter = (
            _sam_adapters.FakeAdapter(sam_spec) if fake else _sam_adapters.Sam2Adapter(sam_spec)
        )
        self.dino: _dino_patches.FakeDino | _dino_patches.DinoAdapter = (
            _dino_patches.FakeDino(spec) if fake else dino(spec)
        )
        self.loaded = False

    def load(self) -> None:
        """Build both networks once."""
        if not self.loaded:
            self.sam.load()
            self.dino.load()
            self.loaded = True

    def embedding(self, image_id: str, rgb: np.ndarray, keep: bool) -> dict[str, np.ndarray]:
        """Give the SAM embedding of an image, from the SAM cache when it is there.

        Args:
            image_id: the image.
            rgb: uint8 ``(H, W, 3)``.
            keep: write it to the SAM cache (a support image, decoded again on the next learning).

        Returns:
            The embedding arrays.
        """
        target = None if self.sam_cache is None else self.sam_cache / f"{image_id}.f16.npz"
        if target is not None and target.is_file():
            try:
                stored: tuple[dict[str, np.ndarray], tuple[int, int]] = _sam_adapters.read_embedding(target)
                if stored[1] == (int(rgb.shape[0]), int(rgb.shape[1])):
                    return stored[0]
            except (OSError, ValueError):
                pass
        arrays: dict[str, np.ndarray] = self.sam.encode(rgb)
        if keep and target is not None:
            _sam_adapters.write_embedding(
                target, arrays, (int(rgb.shape[0]), int(rgb.shape[1])), _sam_adapters.HALF
            )
        return arrays
