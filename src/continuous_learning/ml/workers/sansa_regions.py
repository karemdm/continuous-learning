"""The worker of ``sem-matching-sansa``: regions by example with SANSA on a frozen SAM 2 (torch + sam2).

Nothing is trained and no head is fitted: the support images with their masks are the examples. The shared
part (``_example_regions``) chooses the prompts of every class, saves them in ``out/weights/prompts.npz``,
scores the support images leaving each one out and predicts the validation images and the targets; this
module gives the network (``_sansa``). Each example image of a class becomes a memory frame of SAM 2 with its
mask, and a new image is segmented from that memory as the next frame of a video. The encoder of an image runs
once per image (the examples are encoded once and their memory kept), so a class costs only the memory
attention and the mask decoder of SAM 2.

Spec (written by the server): ``component.sam`` and ``component.dino`` (``weights``: the SAM 2 Large
checkpoint and the SANSA adapters the server downloaded and verified), ``params`` (``shots``),
``inputs.classes``, ``inputs.dataset``, ``inputs.validation``, ``inputs.predict``, ``inputs.weights``,
``device``, ``threads``, ``seed``, ``out_dir``. ``spec["test"]["random_weights"]`` (tests only) builds the
tiny SAM 2 with random weights; ``spec["test"]["fake_network"]`` (tests only) paints the mean of the example
masks with no network at all, so the contract runs without torch.

The probability of a pixel is the sigmoid of the mask logits of SAM 2, written on a grid of ``GRID`` x
``GRID`` cells, which the core stretches to the image.
"""

import hashlib
import importlib
from pathlib import Path
from typing import Any

import _example_regions
import numpy as np
from _example_regions import Prompts
from PIL import Image

LOAD = 640  # the side an image is squashed to (``_sansa.LOAD``)
GRID = 160  # the cells a side of the probability file
MEMORY_CACHE = 256  # example memories kept between images


class FakeNetwork:
    """A stand-in for the network in the tests: a class is the mean of its example masks."""

    def paint(self, prompts: list[_example_regions.Prompt]) -> np.ndarray:
        """Give the mean of the example masks.

        Args:
            prompts: ``[(image, mask)]`` of one class.

        Returns:
            float32 ``(LOAD, LOAD)``.
        """
        result: np.ndarray = np.mean([mask for _, mask in prompts], axis=0).astype(np.float32)
        return result


class Family(_example_regions.Family):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The ``sem-matching-sansa`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    SIDE = LOAD
    GRID = GRID
    RESAMPLE = Image.Resampling.BILINEAR
    COMPONENT = "dino"  # the adapters; SAM 2 is ``sam``

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        sam: dict[str, Any] = (spec.get("component") or {}).get("sam") or {}
        self.sam_weights = sam.get("weights")
        self.fake = bool((spec.get("test") or {}).get("fake_network"))
        self.memories: dict[tuple[int, str], dict[str, Any]] = {}

    def load(self) -> None:
        """Build SAM 2 with the SANSA adapters on the device.

        Raises:
            FileNotFoundError: if a weights file is missing.
        """
        if self.fake:
            self.model = FakeNetwork()
            return
        _sansa = importlib.import_module("_sansa")
        torch = importlib.import_module("torch")
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        sam = Path(str(self.sam_weights)) if self.sam_weights else None
        adapters = Path(str(self.weights)) if self.weights else None
        self.model = _sansa.build_model(sam, adapters, self.random_weights, self.device)

    def class_planes(self, query: np.ndarray, prompts: Prompts, planes: np.ndarray) -> None:
        """Paint the probability of each class with examples on one image.

        Args:
            query: the image, uint8 ``(LOAD, LOAD, 3)``.
            prompts: class position to its examples.
            planes: float32 ``(classes, GRID, GRID)`` to fill.
        """
        if isinstance(self.model, FakeNetwork):
            for position, shots in prompts.items():
                planes[position] = _example_regions.pool_to_grid(self.model.paint(shots), GRID)
            return
        _sansa = importlib.import_module("_sansa")
        torch = importlib.import_module("torch")
        with torch.inference_mode():
            features = _sansa.encode(self.model, query)
            for position, shots in prompts.items():
                bank = [self.memory(position, image, mask) for image, mask in shots]
                logits = _sansa.segment(self.model, features, bank)
                plane = _sansa.probability(logits, LOAD)
                planes[position] = _example_regions.pool_to_grid(plane, GRID)

    def memory(self, position: int, image: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
        """Give the memory frame of one example, encoded once and kept for the next images.

        Args:
            position: the class position.
            image: the example image, uint8 ``(LOAD, LOAD, 3)``.
            mask: its mask, bool ``(LOAD, LOAD)``.

        Returns:
            The memory frame (``_sansa.memory_of_example``).
        """
        _sansa = importlib.import_module("_sansa")
        key = (position, hashlib.blake2b(image.tobytes() + mask.tobytes(), digest_size=16).hexdigest())
        found = self.memories.get(key)
        if found is None:
            if len(self.memories) >= MEMORY_CACHE:
                self.memories.clear()
            found = _sansa.memory_of_example(self.model, _sansa.encode(self.model, image), mask)
            self.memories[key] = found
        return found
