"""The worker of ``sem-matching-sine``: regions by example with SINE on DINOv2 (torch + timm).

Nothing is trained and no head is fitted: the support images with their masks are the examples. The shared
part (``_example_regions``) chooses the prompts of every class, saves them in ``out/weights/prompts.npz``,
scores the support images leaving each one out and predicts the validation images and the targets; this module
gives the network (``_sine``). The examples of a class are the references of SINE, which decodes masks of the
new image with a probability of the class each; the probability of a pixel is the sum of the masks weighted by
those probabilities, clipped to 1. The encoder of an image runs once per image (the features of the examples
are kept), so a class costs only the decoder.

Spec (written by the server): ``component.dino`` (``weights``: the SINE checkpoint the server downloaded and
verified), ``params`` (``shots``), ``inputs.classes``, ``inputs.dataset``, ``inputs.validation``,
``inputs.predict``, ``inputs.weights``, ``device``, ``threads``, ``seed``, ``out_dir``.
``spec["test"]["random_weights"]`` (tests only) builds a tiny SINE with random weights;
``spec["test"]["fake_network"]`` (tests only) paints the mean of the example masks with no network at all, so
the contract runs without torch.

The probability is written on a grid of ``GRID`` x ``GRID`` cells, which the core stretches to the image; a
pixel is of a class from ``THRESHOLD``, the score threshold of SINE.
"""

import hashlib
import importlib
from pathlib import Path
from typing import Any

import _example_regions
import numpy as np
from _example_regions import Prompts
from PIL import Image

LOAD = 518  # the side an image is squashed to (``_sine.IMAGE``)
GRID = 259  # the cells a side of the probability file
THRESHOLD = 0.7  # the score threshold of SINE's evaluation
FEATURE_CACHE = 64  # example features kept between images (4 MB each on the device)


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
    """The ``sem-matching-sine`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    SIDE = LOAD
    GRID = GRID
    RESAMPLE = Image.Resampling.BILINEAR
    COMPONENT = "dino"
    THRESHOLD = THRESHOLD

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.fake = bool((spec.get("test") or {}).get("fake_network"))
        self.features: dict[str, Any] = {}

    def load(self) -> None:
        """Build SINE on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if self.fake:
            self.model = FakeNetwork()
            return
        _sine = importlib.import_module("_sine")
        torch = importlib.import_module("torch")
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        weights = Path(str(self.weights)) if self.weights else None
        self.model = _sine.build_model(weights, self.random_weights, self.device)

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
        _sine = importlib.import_module("_sine")
        torch = importlib.import_module("torch")
        with torch.inference_mode():
            features = _sine.encode(self.model, query)
            for position, shots in prompts.items():
                examples = [(self.feature(image), mask) for image, mask in shots]
                plane = np.clip(_sine.class_probability(self.model, examples, features, LOAD), 0.0, 1.0)
                planes[position] = _example_regions.pool_to_grid(plane, GRID)

    def feature(self, image: np.ndarray) -> Any:
        """Give the features of one example image, encoded once and kept for the next images.

        Args:
            image: the example image, uint8 ``(LOAD, LOAD, 3)``.

        Returns:
            The features (``_sine.encode``).
        """
        _sine = importlib.import_module("_sine")
        key = hashlib.blake2b(image.tobytes(), digest_size=16).hexdigest()
        found = self.features.get(key)
        if found is None:
            if len(self.features) >= FEATURE_CACHE:
                self.features.clear()
            found = _sine.encode(self.model, image)
            self.features[key] = found
        return found
