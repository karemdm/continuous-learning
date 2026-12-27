"""SAM-HQ behind the contract of the ``sam21`` worker.

SAM-HQ (Ke et al., NeurIPS 2023) is SAM with one more output token and a small fusion of early encoder
features, which sharpens the masks on thin structures and fine edges. The embedding file holds ``image_embed``
and the intermediate features of the encoder (``interm0``, ...) the HQ decoder reads. The HQ decoder returns
one mask (its best) per prompt, also when several are asked for.

The real network is the ``segment_anything_hq`` package of the SAM-HQ authors (the ``samhq`` extra), loaded
lazily, so this module imports with NumPy alone. It resizes the longest side to 1024 and pads the rest, so its
low resolution logits cover the padded square; ``decode_points`` crops them to the image and gives them back
over the whole image, as the other adapters do.
"""

import importlib
from pathlib import Path
from typing import Any

import _sam_predict
import numpy as np

MODEL_TYPE = "vit_tiny"
INTERM = "interm"  # prefix of the intermediate features in the embedding file
PACKAGE = "segment_anything_hq"


class SamHqAdapter(_sam_predict.PredictorAdapter):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The reference SAM-HQ (``segment_anything_hq``) behind the contract of the adapters.

    Args:
        spec: the content of ``spec.json``; ``component.model`` is the key of the model registry.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        component: dict[str, Any] = spec.get("component") or {}
        self.config = str(component.get("model") or MODEL_TYPE)

    def load(self) -> None:
        """Build the network on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        self.torch = importlib.import_module("torch")
        if self.device == "cpu" and self.threads > 0:
            self.torch.set_num_threads(self.threads)
        self.torch.manual_seed(self.seed)
        found = Path(str(self.weights)) if self.weights else None
        if not self.random_weights and (found is None or not found.is_file()):
            raise FileNotFoundError(f"weights file not found: {self.weights}")
        package = importlib.import_module(PACKAGE)
        # the package loads a checkpoint without a map location, which fails on a machine without CUDA
        network = package.sam_model_registry[self.config](checkpoint=None)
        if not self.random_weights and found is not None:
            outcome = network.load_state_dict(
                self.torch.load(found, map_location="cpu", weights_only=True), strict=False
            )
            if outcome.missing_keys:
                raise ValueError(f"weights do not fit the network: {len(outcome.missing_keys)} keys missing")
        network.to(device=self.device)
        network.eval()
        self.predictor = package.SamPredictor(network)

    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Run the image encoder.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            ``image_embed`` and ``interm0``... (the early features the HQ decoder fuses), float32.
        """
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
        arrays = {"image_embed": self.predictor.features.float().cpu().numpy()}
        for number, feature in enumerate(self.predictor.interm_features):
            arrays[f"{INTERM}{number}"] = feature.float().cpu().numpy()
        return arrays

    def _set(self, features: dict[str, np.ndarray], hw: tuple[int, int]) -> None:
        """Give the predictor the cached features of an image (the encoder does not run).

        Args:
            features: what ``encode`` returned (or the file held).
            hw: image height and width.
        """
        device = self.predictor.device
        number = 0
        interm: list[Any] = []
        while f"{INTERM}{number}" in features:
            interm.append(self.torch.from_numpy(features[f"{INTERM}{number}"]).to(device))
            number += 1
        self.predictor.features = self.torch.from_numpy(features["image_embed"]).to(device)
        self.predictor.interm_features = interm
        self.predictor.original_size = hw
        self.predictor.input_size = self.predictor.transform.get_preprocess_shape(
            hw[0], hw[1], _sam_predict.SIZE
        )
        self.predictor.is_image_set = True

    def decode_points(
        self, features: dict[str, np.ndarray], hw: tuple[int, int], coords: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode a batch of single-point prompts to low resolution logits.

        Args:
            features: the embedding.
            hw: image height and width.
            coords: ``(N, 2)`` pixels as ``(x, y)``.

        Returns:
            Logits ``(N, K, 256, 256)`` and predicted IoU ``(N, K)``.
        """
        self._set(features, hw)
        torch = self.torch
        with torch.inference_mode():
            points = torch.as_tensor(coords, dtype=torch.float32, device=self.predictor.device)
            moved = self.predictor.transform.apply_coords_torch(points, hw)
            labels = torch.ones(moved.shape[0], dtype=torch.int, device=moved.device)
            _, scores, low = self.predictor.predict_torch(
                moved[:, None, :], labels[:, None], multimask_output=True, return_logits=True
            )
        low = _sam_predict.over_image(low, self.predictor.input_size)
        return low.float().cpu().numpy(), scores.float().cpu().numpy()
