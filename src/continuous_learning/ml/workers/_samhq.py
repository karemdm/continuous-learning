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

import numpy as np

SIZE = 1024
LOW_RES = 256  # side of the mask logits of SAM-HQ
MODEL_TYPE = "vit_tiny"
INTERM = "interm"  # prefix of the intermediate features in the embedding file
PACKAGE = "segment_anything_hq"


class SamHqAdapter:
    """The reference SAM-HQ (``segment_anything_hq``) behind the contract of the adapters.

    Args:
        spec: the content of ``spec.json``; ``component.model`` is the key of the model registry.
    """

    low_res = LOW_RES

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        self.config = str(component.get("model") or MODEL_TYPE)
        self.weights = component.get("weights")
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.torch: Any = None
        self.predictor: Any = None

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
            outcome = network.load_state_dict(self.torch.load(found, map_location="cpu"), strict=False)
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
        self.predictor.input_size = self.predictor.transform.get_preprocess_shape(hw[0], hw[1], SIZE)
        self.predictor.is_image_set = True

    def decode(
        self,
        features: dict[str, np.ndarray],
        hw: tuple[int, int],
        points: np.ndarray,
        labels: np.ndarray,
        box: np.ndarray | None,
        multimask: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode a prompt on a cached embedding.

        Args:
            features: the embedding.
            hw: image height and width.
            points: ``(P, 2)`` pixels as ``(x, y)``.
            labels: ``(P,)`` 1 inside, 0 outside.
            box: ``(4,)`` pixels, or None.
            multimask: three masks instead of one.

        Returns:
            Boolean masks ``(K, H, W)`` and their predicted IoU ``(K,)``.
        """
        self._set(features, hw)
        with self.torch.inference_mode():
            masks, scores, _ = self.predictor.predict(
                point_coords=points if points.shape[0] else None,
                point_labels=labels if points.shape[0] else None,
                box=box,
                multimask_output=multimask,
            )
        return np.asarray(masks, dtype=bool), np.asarray(scores, dtype=np.float32)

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
        low = self._over_image(low, self.predictor.input_size)
        return low.float().cpu().numpy(), scores.float().cpu().numpy()

    def _over_image(self, low: Any, input_size: tuple[int, int]) -> Any:
        """Crop low resolution logits to the image and stretch them back to the low resolution square.

        Args:
            low: logits ``(N, 3, 256, 256)`` over the padded square.
            input_size: height and width of the resized image inside the 1024 square.

        Returns:
            Logits ``(N, 3, 256, 256)`` over the image alone.
        """
        functional = importlib.import_module("torch.nn.functional")
        full = functional.interpolate(low, (SIZE, SIZE), mode="bilinear", align_corners=False)
        cropped = full[..., : input_size[0], : input_size[1]]
        return functional.interpolate(cropped, (LOW_RES, LOW_RES), mode="bilinear", align_corners=False)
