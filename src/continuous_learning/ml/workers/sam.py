"""The worker of the ``sam21`` (SAM 2.1), ``mobilesam`` (MobileSAM) and ``samhq`` (SAM-HQ) components.

It runs encode, decode, serve, clicks, masks, propagate and self_check.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec the server wrote holds
``component`` (the config name of the variant, the input size, the path of the cached weights file),
``inputs``, ``params``, ``device``, ``threads``, ``seed`` and ``out_dir``. The worker never downloads
anything: the server downloaded and verified the weights before, with the person's consent
(``ml/catalog/weights.py``). ``spec["test"]["fake"]`` (tests only) swaps the network for a tiny NumPy one
with the same contract, and ``spec["test"]["random_weights"]`` builds the real network without weights.

**encode.** ``inputs.images`` is ``[{id, path, out}]``. The image encoder runs once per image and its output
(the image embedding and the high resolution features the decoder reads) is written to ``out`` as an
``.npz`` (the file the server cache, ``ml/segmentation/sam_cache.py``, names), in half precision when
``params.precision`` is ``f16``. The file is written next to its name with ``.part`` and replaced in one
step, so a cancel or a crash leaves no half file. An unreadable image gives a ``bad_image`` warning and the
job goes on.

**decode.** ``inputs.items`` is ``[{embedding, out_dir, prompt}]`` where ``prompt`` is ``{points: [[x, y,
label]], box: [x0, y0, x1, y1]}`` in pixels of the image (label 1 inside, 0 outside). The decoder reads the
cached embedding only (no encoder) and writes ``mask-<k>.png`` (0 or 255) for each of the masks it proposes,
in the order of the network; the result lists their predicted IoU. ``params.multimask`` asks for three masks
of different extent.

**serve.** The warm worker of click-to-segment: the network is loaded once, then each line of stdin is one
request ``{request, op, ...}`` and each answer is one ``reply`` line with the same ``request`` number. ``op:
decode`` takes ``embedding``, ``out_dir``, ``prompt`` and ``multimask`` (as one item of ``decode``) and
answers ``{masks, iou, seconds}``, or ``{error, message}`` when the embedding cannot be read or the prompt
is empty; ``op: encode`` takes ``path``, ``out`` and ``precision`` (as one image of ``encode``) and answers
``{bytes, seconds}``, or ``{error: bad_image, message}`` when the image cannot be read, so the encoder of
click-to-segment stays loaded from one image to the next; ``op: stop`` or the end of stdin ends the worker
with ``done``. The last embeddings read stay in memory, so the clicks on one image read its file once.

**clicks.** ``inputs.items`` is ``[{embedding, mask}]`` (a reference mask PNG of the image). For ``bench``:
the clicks the decoder needs to reach ``params.target`` IoU, by the protocol of ``_sam_clicks``.

**masks.** ``inputs.items`` is ``[{embedding, out}]``. Automatic mask generation for the matching families:
a grid of ``params.points_per_side`` points is decoded on the cached embedding (``_sam_masks.generate``) and
the masks go to ``out`` as an ``.npz`` (``masks``, ``boxes``, ``iou``, ``stability``, ``areas``).

**propagate.** The SAM 2.1 video predictor follows one object from a keyframe through the next frames of a
video and writes its mask on each frame (``_sam_video``).

The networks and the embedding files live in ``_sam_adapters``. The real network is the reference
implementation of Meta (the ``sam2`` package, the ``sam`` extra), loaded lazily so this module imports with
NumPy and Pillow alone.
"""

import json
import os
import sys
import time
from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Any

import _common
import _embedding
import _protocol
import _sam_adapters
import _sam_clicks
import _sam_masks
import _sam_video
import numpy as np
from PIL import Image

SIZE = 1024
SELF_CHECK_SIZE = (96, 128)
PHASE_ENCODE = "encode"
PHASE_DECODE = "decode"
PHASE_MASKS = "masks"
PHASE_CLICKS = "clicks"
OP_DECODE = "decode"
OP_ENCODE = "encode"
OP_STOP = "stop"
KEPT_EMBEDDINGS = 2  # embeddings a warm worker keeps in memory (the image on screen and the one before)
MASK_VALUE = 255


class DecodeTimer:
    """Decode clicks with the adapter and add up the time the decoder took (``clicks``).

    Args:
        adapter: the network.
    """

    def __init__(self, adapter: _sam_adapters.Adapter) -> None:
        self.adapter = adapter
        self.count = 0
        self.seconds = 0.0

    def decode(self, features: dict[str, np.ndarray], hw: tuple[int, int], points: np.ndarray) -> np.ndarray:
        """Decode the clicks so far into one mask.

        Args:
            features: the embedding.
            hw: image height and width.
            points: ``(P, 3)`` as ``(x, y, label)`` in pixels.

        Returns:
            Boolean ``(H, W)``: the best of three masks for the first click, the single mask after.
        """
        started = time.perf_counter()
        multimask = points.shape[0] == 1
        masks, scores = self.adapter.decode(
            features, hw, points[:, :2], points[:, 2].astype(np.int32), None, multimask
        )
        self.seconds += time.perf_counter() - started
        self.count += 1
        return np.asarray(masks[int(np.argmax(scores))], dtype=bool)


class Family:
    """The worker of the SAM components.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.device = str(spec.get("device") or "cpu")
        self.precision = str(params.get("precision", _sam_adapters.HALF))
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
        self.adapter: _sam_adapters.Adapter = (
            _sam_adapters.FakeAdapter(spec) if fake else _sam_adapters.real_adapter(spec)
        )
        self.spec = spec
        self.embeddings: OrderedDict[tuple[str, int], tuple[dict[str, np.ndarray], tuple[int, int]]] = (
            OrderedDict()
        )
        self.requests: Any = sys.stdin  # the lines of the warm worker (tests give a list)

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
                size += self.encode_file(item["path"], Path(item["out"]), self.precision)
            except _embedding.UNREADABLE as error:
                skipped.append(item["id"])
                _common.warn_unreadable(session, item["id"], error)
                continue
            encoded += 1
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

    def encode_file(self, path: str, target: Path, precision: str) -> int:
        """Encode one image to its embedding file.

        Args:
            path: the image.
            target: the embedding file.
            precision: ``f32`` or ``f16``.

        Returns:
            The size of the file, bytes.

        Raises:
            OSError: if the image cannot be read.
            ValueError: if the image cannot be decoded.
            Image.DecompressionBombError: if the image is too large to open.
        """
        rgb = np.asarray(_embedding.decode(path))
        _sam_adapters.write_embedding(
            target, self.adapter.encode(rgb), (int(rgb.shape[0]), int(rgb.shape[1])), precision
        )
        return target.stat().st_size

    def embedding(self, path: str) -> tuple[dict[str, np.ndarray], tuple[int, int]]:
        """Read an embedding file, from memory when it was read lately.

        Args:
            path: the file.

        Returns:
            The arrays and the height and width of the image.

        Raises:
            OSError: if the file cannot be read.
            ValueError: if it is not an embedding file.
        """
        key = (path, os.stat(path).st_mtime_ns)
        found = self.embeddings.get(key)
        if found is None:
            found = _sam_adapters.read_embedding(Path(path))
            self.embeddings[key] = found
            while len(self.embeddings) > KEPT_EMBEDDINGS:
                self.embeddings.popitem(last=False)
        else:
            self.embeddings.move_to_end(key)
        return found

    def decode_item(self, item: dict[str, Any], multimask: bool) -> dict[str, Any]:
        """Turn one prompt into masks on a cached embedding and write them as PNG.

        Args:
            item: ``{embedding, out_dir, prompt}``.
            multimask: three masks instead of one.

        Returns:
            ``{masks: [file names], iou: [...]}``, in the order of the network.

        Raises:
            ValueError: if the prompt has no point and no box, or the file is not an embedding.
            OSError: if the embedding cannot be read.
        """
        features, hw = self.embedding(str(item["embedding"]))
        prompt: dict[str, Any] = item.get("prompt") or {}
        rows = np.asarray(prompt.get("points") or [], dtype=np.float32).reshape(-1, 3)
        box = np.asarray(prompt["box"], dtype=np.float32) if prompt.get("box") else None
        if rows.shape[0] == 0 and box is None:
            raise ValueError("a prompt needs a point or a box")
        masks, scores = self.adapter.decode(
            features, hw, rows[:, :2], rows[:, 2].astype(np.int32), box, multimask
        )
        folder = Path(item["out_dir"])
        folder.mkdir(parents=True, exist_ok=True)
        names = []
        for index, mask in enumerate(masks):
            name = f"mask-{index}.png"
            Image.fromarray(mask.astype(np.uint8) * MASK_VALUE).save(folder / name)
            names.append(name)
        return {"masks": names, "iou": [round(float(score), 4) for score in scores]}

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
            results.append(self.decode_item(item, self.multimask))
            session.progress(PHASE_DECODE, number + 1, len(items))
        return {
            "items": results,
            "seconds": round(time.perf_counter() - started, 3),
            "load_seconds": round(load_seconds, 3),
            "device": self.device,
        }

    def answer(self, request: dict[str, Any]) -> dict[str, Any]:
        """Answer one request of the warm worker.

        Args:
            request: ``{op: decode, embedding, out_dir, prompt, multimask}`` or ``{op: encode, path, out,
                precision}``.

        Returns:
            ``{masks, iou, seconds}`` for a decode, ``{bytes, seconds}`` for an encode, or ``{error,
            message}`` with ``unknown_op``, ``bad_prompt``, ``embedding_unreadable`` or ``bad_image``.
        """
        if request.get("op") == OP_ENCODE:
            return self.answer_encode(request)
        if request.get("op") != OP_DECODE:
            return {"error": "unknown_op", "message": str(request.get("op"))}
        started = time.perf_counter()
        try:
            found = self.decode_item(request, bool(request.get("multimask", self.multimask)))
        except OSError as error:
            return {"error": "embedding_unreadable", "message": type(error).__name__}
        except ValueError as error:
            code = "bad_prompt" if "prompt" in str(error) else "embedding_unreadable"
            return {"error": code, "message": str(error)}
        return {**found, "seconds": round(time.perf_counter() - started, 4)}

    def answer_encode(self, request: dict[str, Any]) -> dict[str, Any]:
        """Encode the image of one request of the warm worker.

        Args:
            request: ``{op: encode, path, out, precision}``.

        Returns:
            ``{bytes, seconds}``, or ``{error: bad_image, message}`` when the image cannot be read.
        """
        started = time.perf_counter()
        precision = str(request.get("precision") or self.precision)
        try:
            size = self.encode_file(str(request["path"]), Path(str(request["out"])), precision)
        except _embedding.UNREADABLE as error:
            return {"error": "bad_image", "message": str(error)}
        return {"bytes": size, "seconds": round(time.perf_counter() - started, 4)}

    def serve(self, session: Any) -> dict[str, Any]:
        """Stay loaded and answer the requests read on stdin, one ``reply`` line each, until ``stop``.

        Args:
            session: the protocol session.

        Returns:
            ``{served, load_seconds, device}``.
        """
        load_seconds = self.load()
        session.progress(PHASE_DECODE, 0, 0)  # loaded: the server may send requests
        served = 0
        for line in self.requests:
            if not line.strip():
                continue
            request = json.loads(line)
            if request.get("op") == OP_STOP:
                break
            session.send(_protocol.REPLY, request=int(request.get("request", 0)), result=self.answer(request))
            served += 1
        return {"served": served, "load_seconds": round(load_seconds, 3), "device": self.device}

    def clicks(self, session: Any) -> dict[str, Any]:
        """Count the clicks to reach the target IoU on reference masks (``bench``).

        Args:
            session: the protocol session.

        Returns:
            ``{items: [{clicks, iou}], decodes, decode_seconds, load_seconds, device}``; ``clicks`` is None
            when the target was not reached within ``params.max_clicks``.
        """
        load_seconds = self.load()
        params: dict[str, Any] = self.spec.get("params") or {}
        target = float(params.get("target", _sam_clicks.DEFAULT_TARGET))
        most = int(params.get("max_clicks", _sam_clicks.DEFAULT_MAX_CLICKS))
        items: list[dict[str, Any]] = list(self.inputs.get("items") or [])
        session.progress(PHASE_CLICKS, 0, len(items))
        results: list[dict[str, Any]] = []
        timer = DecodeTimer(self.adapter)
        for number, item in enumerate(items):
            if session.cancelled():
                break
            features, hw = self.embedding(str(item["embedding"]))
            with Image.open(item["mask"]) as picture:
                reference = np.asarray(picture.convert("L").resize((hw[1], hw[0]))) > 0
            if reference.any():
                found, best = _sam_clicks.clicks_to_reach(
                    partial(timer.decode, features, hw), reference, target, most
                )
                results.append({"clicks": found, "iou": round(best, 4)})
            session.progress(PHASE_CLICKS, number + 1, len(items))
        return {
            "items": results,
            "decodes": timer.count,
            "decode_seconds": round(timer.seconds, 4),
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
            features, hw = _sam_adapters.read_embedding(Path(item["embedding"]))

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

    def propagate(self, session: Any) -> dict[str, Any]:
        """Follow one object from its keyframe through the frames of a video (``_sam_video.propagate``).

        Args:
            session: the protocol session.

        Returns:
            ``{frames: [{id, position, png}], total, lost, cancelled}``.
        """
        found: dict[str, Any] = _sam_video.propagate(self.spec, session)
        return found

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
