"""MobileSAM behind the contract of the ``sam21`` worker.

An encoder gives ``image_embed`` and a decoder turns prompts into masks on a cached embedding.

MobileSAM (the ``mobile_sam`` package, the ``mobilesam`` extra) is SAM with a tiny ViT image encoder and the
original prompt encoder and mask decoder. It resizes the longest side of the image to 1024 and pads the rest,
so its low resolution logits cover the padded square; ``decode_points`` crops them to the image and gives them
back over the whole image (as the logits of SAM 2.1) so ``_sam_masks`` reads both the same way. The package is
loaded lazily, so this module imports with NumPy alone.
"""

import importlib
import warnings
from pathlib import Path
from typing import Any

import numpy as np

SIZE = 1024
LOW_RES = 256  # side of the mask logits (a quarter of the input)
MODEL_TYPE = "vit_t"
EMBED_KEY = "image_embed"


class MobileSamAdapter:
    """The reference MobileSAM behind the same contract as ``Sam2Adapter``.

    Args:
        spec: the content of ``spec.json``.
    """

    low_res = LOW_RES

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        self.model_type = str(component.get("model") or MODEL_TYPE)
        self.weights = component.get("weights")
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.torch: Any = None
        self.package: Any = None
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
        checkpoint: str | None = None
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            checkpoint = str(self.weights)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # timm warns about the names the package registers
            self.package = importlib.import_module("mobile_sam")
        model = self.package.sam_model_registry[self.model_type](checkpoint=checkpoint)
        model.to(device=self.device)
        model.eval()
        self.predictor = self.package.SamPredictor(model)

    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Run the image encoder.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            ``{image_embed: (1, 256, 64, 64)}`` in float32.
        """
        with self.torch.inference_mode():
            self.predictor.set_image(rgb, image_format="RGB")
        return {EMBED_KEY: self.predictor.features.float().cpu().numpy()}

    def _set(self, features: dict[str, np.ndarray], hw: tuple[int, int]) -> None:
        """Give the predictor the cached embedding of an image (the encoder does not run).

        Args:
            features: what ``encode`` returned (or the file held).
            hw: image height and width.
        """
        predictor = self.predictor
        predictor.reset_image()
        predictor.features = self.torch.from_numpy(features[EMBED_KEY]).to(self.device)
        predictor.original_size = hw
        predictor.input_size = predictor.transform.get_preprocess_shape(hw[0], hw[1], SIZE)
        predictor.is_image_set = True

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
        return np.asarray(masks) > 0, np.asarray(scores, dtype=np.float32)

    def decode_points(
        self, features: dict[str, np.ndarray], hw: tuple[int, int], coords: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode a batch of single-point prompts to low resolution logits over the whole image.

        Args:
            features: the embedding.
            hw: image height and width.
            coords: ``(N, 2)`` pixels as ``(x, y)``.

        Returns:
            Logits ``(N, 3, 256, 256)`` and predicted IoU ``(N, 3)``.
        """
        self._set(features, hw)
        torch = self.torch
        predictor = self.predictor
        model = predictor.model
        with torch.inference_mode():
            points = torch.as_tensor(coords, dtype=torch.float32, device=self.device)
            moved = predictor.transform.apply_coords_torch(points, hw)
            labels = torch.ones(moved.shape[0], 1, dtype=torch.int, device=self.device)
            sparse, dense = model.prompt_encoder(points=(moved[:, None, :], labels), boxes=None, masks=None)
            low, scores = model.mask_decoder(
                image_embeddings=predictor.features,
                image_pe=model.prompt_encoder.get_dense_pe(),
                sparse_prompt_embeddings=sparse,
                dense_prompt_embeddings=dense,
                multimask_output=True,
            )
            low = self._over_image(low, predictor.input_size)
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
