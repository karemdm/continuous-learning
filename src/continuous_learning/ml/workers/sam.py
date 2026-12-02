"""The worker of the ``sam21`` component (SAM 2.1): ``encode``, ``decode``, ``masks`` and ``self_check``.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec the server wrote holds
``component`` (the config name of the variant, the input size, the path of the cached weights file),
``inputs``, ``params``, ``device``, ``threads``, ``seed`` and ``out_dir``. The worker never downloads
anything: the server downloaded and verified the weights before, with the person's consent
(``ml/weights.py``). ``spec["test"]["fake"]`` (tests only) swaps the network for a tiny NumPy one with the
same contract, and ``spec["test"]["random_weights"]`` builds the real network without weights.

**encode.** ``inputs.images`` is ``[{id, path, out}]``. The image encoder runs once per image and its output
(the
image embedding and the high resolution features the decoder reads) is written to ``out`` as an ``.npz`` (the
file the server cache, ``ml/sam_cache.py``, names), in half precision when ``params.precision`` is ``f16``.
The
file is written next to its name with ``.part`` and replaced in one step, so a cancel or a crash leaves no
half file. An unreadable image gives a ``bad_image`` warning and the job goes on.

**decode.** ``inputs.items`` is ``[{embedding, out_dir, prompt}]`` where ``prompt`` is ``{points: [[x, y,
label]], box: [x0, y0, x1, y1]}`` in pixels of the image (label 1 inside, 0 outside). The decoder reads the
cached
embedding only (no encoder) and writes ``mask-<k>.png`` (0 or 255) for each of the masks it proposes, best
first; the result lists their predicted IoU. ``params.multimask`` asks for three masks of different extent.

**masks.** ``inputs.items`` is ``[{embedding, out}]``. Automatic mask generation for the matching families:
a grid
of ``params.points_per_side`` points is decoded on the cached embedding (``_sam_masks.generate``) and the
masks go to ``out`` as an ``.npz`` (``masks``, ``boxes``, ``iou``, ``stability``, ``areas``).

The real network is the reference implementation of Meta (the ``sam2`` package, the ``sam`` extra), loaded
lazily so this module imports with NumPy and Pillow alone.
"""

import importlib
import os
import time
from functools import partial
from pathlib import Path
from typing import Any

import _embedding
import _sam_masks
import numpy as np
from PIL import Image

SIZE = 1024
LOW_RES = 256  # side of the mask logits of SAM 2.1 (a quarter of the input)
SELF_CHECK_SIZE = (96, 128)
PHASE_ENCODE = "encode"
PHASE_DECODE = "decode"
PHASE_MASKS = "masks"
ORIG_HW = "orig_hw"
PRECISION = "precision"
HALF = "f16"
MASK_VALUE = 255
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


class Family:
    """The ``sam21`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.device = str(spec.get("device") or "cpu")
        self.precision = str(params.get("precision", HALF))
        self.multimask = bool(params.get("multimask", True))
        self.points_per_side = int(params.get("points_per_side", _sam_masks.DEFAULT_POINTS_PER_SIDE))
        self.iou_threshold = float(params.get("pred_iou_thresh", _sam_masks.DEFAULT_IOU_THRESHOLD))
        self.stability_threshold = float(
            params.get("stability_score_thresh", _sam_masks.DEFAULT_STABILITY_THRESHOLD)
        )
        self.nms_iou = float(params.get("box_nms_thresh", _sam_masks.DEFAULT_NMS_IOU))
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        fake = bool((spec.get("test") or {}).get("fake"))
        self.adapter: FakeAdapter | Sam2Adapter = FakeAdapter(spec) if fake else Sam2Adapter(spec)

    def load(self) -> float:
        """Build the network.

        Returns:
            The seconds it took.
        """
        started = time.perf_counter()
        self.adapter.load()
        return time.perf_counter() - started

    def encode(self, session: Any) -> dict[str, Any]:
        """Encode ``inputs.images`` to embedding files.

        Args:
            session: the protocol session.

        Returns:
            ``{encoded, skipped, total, seconds, images_per_second, load_seconds, device, precision, bytes}``.
        """
        load_seconds = self.load()
        images: list[dict[str, str]] = list(self.inputs.get("images") or [])
        total, encoded, size = len(images), 0, 0
        skipped: list[str] = []
        started = time.perf_counter()
        session.progress(PHASE_ENCODE, 0, total)
        for number, item in enumerate(images):
            if session.cancelled():
                break
            try:
                rgb = np.asarray(_embedding.decode(item["path"]))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                skipped.append(item["id"])
                session.warning("bad_image", f"cannot read {item['id']}: {error}", {"image": item["id"]})
                continue
            target = Path(item["out"])
            write_embedding(
                target, self.adapter.encode(rgb), (int(rgb.shape[0]), int(rgb.shape[1])), self.precision
            )
            encoded += 1
            size += target.stat().st_size
            session.progress(PHASE_ENCODE, number + 1, total)
        seconds = time.perf_counter() - started
        return {
            "encoded": encoded,
            "skipped": skipped,
            "total": total,
            "seconds": round(seconds, 3),
            "images_per_second": round(encoded / seconds, 3) if seconds > 0 and encoded else 0.0,
            "load_seconds": round(load_seconds, 3),
            "device": self.device,
            "precision": self.precision,
            "bytes": size,
        }

    def decode(self, session: Any) -> dict[str, Any]:
        """Turn prompts into masks on cached embeddings.

        Args:
            session: the protocol session.

        Returns:
            ``{items: [{masks: [file names], iou: [...]}], seconds, load_seconds, device}``.
        """
        load_seconds = self.load()
        items: list[dict[str, Any]] = list(self.inputs.get("items") or [])
        started = time.perf_counter()
        session.progress(PHASE_DECODE, 0, len(items))
        results: list[dict[str, Any]] = []
        for number, item in enumerate(items):
            features, hw = read_embedding(Path(item["embedding"]))
            prompt: dict[str, Any] = item.get("prompt") or {}
            rows = np.asarray(prompt.get("points") or [], dtype=np.float32).reshape(-1, 3)
            box = np.asarray(prompt["box"], dtype=np.float32) if prompt.get("box") else None
            if rows.shape[0] == 0 and box is None:
                raise ValueError("a prompt needs a point or a box")
            masks, scores = self.adapter.decode(
                features, hw, rows[:, :2], rows[:, 2].astype(np.int32), box, self.multimask
            )
            folder = Path(item["out_dir"])
            folder.mkdir(parents=True, exist_ok=True)
            names = []
            for index, mask in enumerate(masks):
                name = f"mask-{index}.png"
                Image.fromarray(mask.astype(np.uint8) * MASK_VALUE).save(folder / name)
                names.append(name)
            results.append({"masks": names, "iou": [round(float(score), 4) for score in scores]})
            session.progress(PHASE_DECODE, number + 1, len(items))
        return {
            "items": results,
            "seconds": round(time.perf_counter() - started, 3),
            "load_seconds": round(load_seconds, 3),
            "device": self.device,
        }

    def masks(self, session: Any) -> dict[str, Any]:
        """Generate the automatic masks of cached embeddings.

        Args:
            session: the protocol session.

        Returns:
            ``{items: [{count}], seconds, load_seconds, device}``.
        """
        load_seconds = self.load()
        items: list[dict[str, Any]] = list(self.inputs.get("items") or [])
        started = time.perf_counter()
        session.progress(PHASE_MASKS, 0, len(items))
        results: list[dict[str, Any]] = []
        for number, item in enumerate(items):
            if session.cancelled():
                break
            features, hw = read_embedding(Path(item["embedding"]))

            found = _sam_masks.generate(
                partial(self.adapter.decode_points, features, hw),
                hw[0],
                hw[1],
                self.points_per_side,
                self.iou_threshold,
                self.stability_threshold,
                self.nms_iou,
                cancelled=session.cancelled,
            )
            target = Path(item["out"])
            target.parent.mkdir(parents=True, exist_ok=True)
            part = target.with_name(target.name + ".part")
            with part.open("wb") as handle:
                np.savez_compressed(handle, **found)
            os.replace(part, target)
            results.append({"count": int(found["masks"].shape[0])})
            session.progress(PHASE_MASKS, number + 1, len(items))
        return {
            "items": results,
            "seconds": round(time.perf_counter() - started, 3),
            "load_seconds": round(load_seconds, 3),
            "device": self.device,
        }

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the shape and the determinism of an encode and the decode of a point on a random image.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.load()
        generator = np.random.default_rng(0)
        height, width = SELF_CHECK_SIZE
        rgb = generator.integers(0, 256, (height, width, 3), dtype=np.uint8)
        first, again = self.adapter.encode(rgb), self.adapter.encode(rgb)
        checks = []
        if first["image_embed"].ndim == 4 and first["image_embed"].shape[0] == 1:
            checks.append("shape")
        if all(np.allclose(first[name], again[name], atol=1e-4) for name in first):
            checks.append("determinism")
        masks, scores = self.adapter.decode(
            first,
            (height, width),
            np.asarray([[width / 2, height / 2]], dtype=np.float32),
            np.ones(1, dtype=np.int32),
            None,
            False,
        )
        if masks.shape == (1, height, width) and scores.shape == (1,):
            checks.append("decode")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == len({"shape", "determinism", "decode"}), "checks": checks}
