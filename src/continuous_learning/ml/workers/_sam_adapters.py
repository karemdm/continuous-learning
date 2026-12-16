"""The networks behind the SAM worker and the embedding files it caches.

``FakeAdapter`` is a tiny NumPy network with the contract of SAM, for tests; ``Sam2Adapter`` wraps the
reference SAM 2.1 (``sam2`` package); ``real_adapter`` picks SAM 2.1, MobileSAM or SAM-HQ from the component
of the spec. ``write_embedding`` and ``read_embedding`` keep the encoder output of one image in an ``.npz``
written in one step. The worker modules of the matching families share them.
"""

import importlib
import os
from pathlib import Path
from typing import Any

import _mobilesam
import _sam_masks
import _samhq
import numpy as np
from PIL import Image

MOBILESAM = "mobilesam"
SAMHQ = "samhq"
LOW_RES = 256  # side of the mask logits of SAM 2.1 (a quarter of the input)
ORIG_HW = "orig_hw"
PRECISION = "precision"
HALF = "f16"
FAKE_LOW = 16  # side of the logits of the fake network
FAKE_TOLERANCES = (0.05, 0.15, 0.4)  # the three masks of the fake decoder, from the tightest to the widest
FAKE_LOGIT = 8.0


class FakeAdapter:
    """A tiny NumPy network with the contract of SAM: an embedding, and masks from prompts on it.

    The embedding of an image is its colour on a 16 x 16 grid plus the luminance; a mask is where the
    luminance is
    within a tolerance of the luminance at the prompt. It exists so the contract of the worker (cache files,
    prompts, automatic masks, determinism) is tested everywhere, without weights.

    Args:
        spec: the content of ``spec.json`` (unused: the fake needs nothing).
    """

    low_res = FAKE_LOW

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    def load(self) -> None:
        """Do nothing: there are no weights."""

    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Encode an image.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            ``{image_embed: (1, 4, 16, 16)}`` in float32.
        """
        small = Image.fromarray(rgb).resize((FAKE_LOW, FAKE_LOW), Image.Resampling.BILINEAR)
        channels = np.asarray(small, dtype=np.float32).transpose(2, 0, 1) / 255.0
        luminance = channels.mean(axis=0, keepdims=True)
        return {"image_embed": np.concatenate([channels, luminance])[None].astype(np.float32)}

    def _logits(
        self, features: dict[str, np.ndarray], row: float, col: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Give the three masks around a point of the grid.

        Args:
            features: the embedding.
            row: the row of the point on the 16 x 16 grid.
            col: its column.

        Returns:
            Logits ``(3, 16, 16)`` and their predicted IoU ``(3,)``.
        """
        luminance = features["image_embed"][0, 3]
        centre = luminance[min(FAKE_LOW - 1, int(row)), min(FAKE_LOW - 1, int(col))]
        masks = [
            np.where(np.abs(luminance - centre) <= tolerance, FAKE_LOGIT, -FAKE_LOGIT)
            for tolerance in FAKE_TOLERANCES
        ]
        return np.stack(masks).astype(np.float32), np.asarray([0.9, 0.85, 0.8], dtype=np.float32)

    def decode(
        self,
        features: dict[str, np.ndarray],
        hw: tuple[int, int],
        points: np.ndarray,
        labels: np.ndarray,
        box: np.ndarray | None,
        multimask: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode a prompt.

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
        height, width = hw
        if points.shape[0]:
            x, y = points[0]
        else:
            assert box is not None
            x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        logits, scores = self._logits(features, y / height * FAKE_LOW, x / width * FAKE_LOW)
        count = len(FAKE_TOLERANCES) if multimask else 1
        masks = np.stack([_sam_masks.upscale(item, height, width) for item in logits[:count]])
        if box is not None:
            outside = np.ones((height, width), dtype=bool)
            outside[int(box[1]) : int(box[3]), int(box[0]) : int(box[2])] = False
            masks[:, outside] = False
        return masks, scores[:count]

    def decode_points(
        self, features: dict[str, np.ndarray], hw: tuple[int, int], coords: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Decode a batch of single-point prompts to low resolution logits.

        Args:
            features: the embedding.
            hw: image height and width.
            coords: ``(N, 2)`` pixels as ``(x, y)``.

        Returns:
            Logits ``(N, 3, 16, 16)`` and predicted IoU ``(N, 3)``.
        """
        height, width = hw
        pairs = [self._logits(features, y / height * FAKE_LOW, x / width * FAKE_LOW) for x, y in coords]
        return np.stack([pair[0] for pair in pairs]), np.stack([pair[1] for pair in pairs])

    def decode_prompts(
        self, features: dict[str, np.ndarray], hw: tuple[int, int], coords: np.ndarray
    ) -> np.ndarray:
        """Decode a batch of prompts of positive points to one low resolution mask each.

        Args:
            features: the embedding.
            hw: image height and width.
            coords: ``(N, P, 2)`` pixels as ``(x, y)``, ``P`` points per prompt.

        Returns:
            Logits ``(N, 16, 16)``: the tightest mask around any point of the prompt.
        """
        height, width = hw
        found = [
            np.max(
                [
                    self._logits(features, y / height * FAKE_LOW, x / width * FAKE_LOW)[0][0]
                    for x, y in points
                ],
                0,
            )
            for points in coords
        ]
        return np.asarray(found, dtype=np.float32).reshape(len(coords), FAKE_LOW, FAKE_LOW)


class Sam2Adapter:
    """The reference SAM 2.1 (``sam2`` package) behind the same contract as ``FakeAdapter``.

    Args:
        spec: the content of ``spec.json``.
    """

    low_res = LOW_RES

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = spec.get("component") or {}
        self.config = str(component["model"])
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
        checkpoint: str | None = None
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            checkpoint = str(self.weights)
        build = importlib.import_module("sam2.build_sam").build_sam2
        predictor_class = importlib.import_module("sam2.sam2_image_predictor").SAM2ImagePredictor
        self.predictor = predictor_class(build(self.config, checkpoint, device=self.device))

    def encode(self, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Run the image encoder.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            ``image_embed`` and ``feat0``, ``feat1``... (the high resolution features), float32, with the
            batch axis of 1.
        """
        with self.torch.inference_mode():
            self.predictor.set_image(rgb)
        found = self.predictor._features
        arrays = {"image_embed": found["image_embed"].float().cpu().numpy()}
        for number, feature in enumerate(found["high_res_feats"]):
            arrays[f"feat{number}"] = feature.float().cpu().numpy()
        return arrays

    def _set(self, features: dict[str, np.ndarray], hw: tuple[int, int]) -> None:
        """Give the predictor the cached features of an image (the encoder does not run).

        Args:
            features: what ``encode`` returned (or the file held).
            hw: image height and width.
        """
        device = self.predictor.device
        number = 0
        high: list[Any] = []
        while f"feat{number}" in features:
            high.append(self.torch.from_numpy(features[f"feat{number}"]).to(device))
            number += 1
        self.predictor._features = {
            "image_embed": self.torch.from_numpy(features["image_embed"]).to(device),
            "high_res_feats": high,
        }
        self.predictor._orig_hw = [hw]
        self.predictor._is_image_set = True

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
        """Decode a batch of single-point prompts to low resolution logits (as the SAM automatic generator).

        Args:
            features: the embedding.
            hw: image height and width.
            coords: ``(N, 2)`` pixels as ``(x, y)``.

        Returns:
            Logits ``(N, 3, 256, 256)`` and predicted IoU ``(N, 3)``.
        """
        self._set(features, hw)
        torch = self.torch
        with torch.inference_mode():
            points = torch.as_tensor(coords, dtype=torch.float32, device=self.predictor.device)
            moved = self.predictor._transforms.transform_coords(points, normalize=True, orig_hw=hw)
            labels = torch.ones(moved.shape[0], dtype=torch.int, device=moved.device)
            _, scores, low = self.predictor._predict(
                moved[:, None, :], labels[:, None], multimask_output=True, return_logits=True
            )
        return low.float().cpu().numpy(), scores.float().cpu().numpy()

    def decode_prompts(
        self, features: dict[str, np.ndarray], hw: tuple[int, int], coords: np.ndarray
    ) -> np.ndarray:
        """Decode a batch of prompts of positive points to one low resolution mask each (no multimask).

        Args:
            features: the embedding.
            hw: image height and width.
            coords: ``(N, P, 2)`` pixels as ``(x, y)``, ``P`` points per prompt.

        Returns:
            Logits ``(N, 256, 256)``.
        """
        self._set(features, hw)
        torch = self.torch
        with torch.inference_mode():
            points = torch.as_tensor(coords, dtype=torch.float32, device=self.predictor.device)
            moved = self.predictor._transforms.transform_coords(points, normalize=True, orig_hw=hw)
            labels = torch.ones(moved.shape[:2], dtype=torch.int, device=moved.device)
            _, _, low = self.predictor._predict(moved, labels, multimask_output=False, return_logits=True)
        result: np.ndarray = low[:, 0].float().cpu().numpy()
        return result


def real_adapter(
    spec: dict[str, Any],
) -> Sam2Adapter | _mobilesam.MobileSamAdapter | _samhq.SamHqAdapter:
    """Pick the reference network of the component the spec names.

    Args:
        spec: the content of ``spec.json``.

    Returns:
        The MobileSAM adapter for the ``mobilesam`` component, the SAM-HQ adapter for ``samhq``, the SAM 2.1
        adapter for any other.
    """
    if (spec.get("component") or {}).get("id") == MOBILESAM:
        return _mobilesam.MobileSamAdapter(spec)
    if (spec.get("component") or {}).get("id") == SAMHQ:
        return _samhq.SamHqAdapter(spec)
    return Sam2Adapter(spec)


Adapter = FakeAdapter | Sam2Adapter | _mobilesam.MobileSamAdapter | _samhq.SamHqAdapter


def write_embedding(path: Path, arrays: dict[str, np.ndarray], hw: tuple[int, int], precision: str) -> None:
    """Write an embedding file in one step.

    Args:
        path: the final file.
        arrays: the encoder output.
        hw: image height and width.
        precision: ``f16`` stores the arrays in half precision, ``f32`` as they are.
    """
    kept: dict[str, Any] = {
        name: value.astype(np.float16) if precision == HALF else value for name, value in arrays.items()
    }
    kept[ORIG_HW] = np.asarray(hw, dtype=np.int64)
    kept[PRECISION] = np.asarray(precision)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    with part.open("wb") as handle:
        np.savez(handle, **kept)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(part, path)


def read_embedding(path: Path) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
    """Read an embedding file.

    Args:
        path: the file ``write_embedding`` made.

    Returns:
        The arrays in float32 and the height and width of the image.

    Raises:
        OSError: if the file cannot be read.
        ValueError: if it is not an embedding file.
    """
    with np.load(path, allow_pickle=False) as stored:
        if ORIG_HW not in stored.files or "image_embed" not in stored.files:
            raise ValueError("not an embedding file")
        height, width = (int(value) for value in stored[ORIG_HW])
        arrays = {
            name: stored[name].astype(np.float32) for name in stored.files if name not in (ORIG_HW, PRECISION)
        }
    return arrays, (height, width)
