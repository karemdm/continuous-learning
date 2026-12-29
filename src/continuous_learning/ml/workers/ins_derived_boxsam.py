"""The worker of ``ins-derived-boxsam``: instance masks from the boxes of a detection version, no training.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.sam`` (the
config of
the SAM 2.1 variant and its cached weights file; the server downloaded it with the person's consent),
``params``
and ``inputs``. ``spec["test"]["fake"]`` (tests only) swaps SAM for a tiny NumPy network with the same
contract.

The family learns nothing. The server reads the current detection version of the project and writes its boxes
for the images, with each class already named as a class of the segmentation type, in ``inputs.boxes`` (a JSON
file, image id to ``[{class, bbox, score}]``, ``bbox`` as relative ``x, y, w, h``). For each box SAM 2.1
decodes
the box prompt (the image is encoded once, or read from ``inputs.sam_cache``) and the worker keeps one mask:

1. the masks of the prompt are tried by their predicted IoU, best first;
2. a mask is **consistent** with its box when at least ``CONSISTENT`` of its pixels lie inside the box
   (SAM may
   follow an object out of a loose box; a mask that spills out is not the object of that box); the first
   consistent mask wins;
3. when no mask is consistent, the **box itself** is the mask (the fallback), with the score lowered by
   ``FALLBACK_SCORE`` so the review can tell it from a decoded mask;
4. masks under ``params.min_area`` of the image are dropped.

The class is always the one of the detector (SAM does not tell classes apart); the score is the score of the
box times the predicted IoU of the mask. The core applies the score threshold and the NMS.

**fit** (``inputs.boxes``, ``inputs.validation``, ``inputs.predict``) writes ``validation.instances/`` and
``instances/`` (one ``.npz`` per image, ``_instances``) and no artefact: the version points to its source.
**predict** writes ``instances/`` for ``inputs.predict``. An image without an entry in ``inputs.boxes`` is
skipped; an entry with no box gives an empty file. An unreadable image gives a ``bad_image`` warning.
The cancel
is checked between images. The same inputs always give the same masks.
"""

import json
import time
from pathlib import Path
from typing import Any

import _common
import _embedding
import _instances
import _matching
import _sam_adapters
import numpy as np

INSTANCES = "instances"
VALIDATION = "validation.instances"
PHASE = "decode"
CONSISTENT = 0.8  # the share of a mask that must lie inside its box
FALLBACK_SCORE = 0.5  # the share of the score a box used as a mask keeps
DEFAULT_MIN_AREA = 0.001
SELF_CHECK_SIZE = (48, 64)


def pixel_box(box: list[float], height: int, width: int) -> np.ndarray:
    """Turn a relative ``x, y, w, h`` box into pixels ``x0, y0, x1, y1`` inside the image.

    Args:
        box: the box, relative to the image.
        height: image height.
        width: image width.

    Returns:
        float32 ``(4,)``, at least one pixel wide and high.
    """
    x0 = min(width - 1.0, max(0.0, box[0] * width))
    y0 = min(height - 1.0, max(0.0, box[1] * height))
    x1 = min(float(width), max(x0 + 1.0, (box[0] + box[2]) * width))
    y1 = min(float(height), max(y0 + 1.0, (box[1] + box[3]) * height))
    return np.asarray([x0, y0, x1, y1], dtype=np.float32)


def inside_share(mask: np.ndarray, box: np.ndarray) -> float:
    """Measure how much of a mask lies inside a box.

    Args:
        mask: boolean ``(H, W)``.
        box: ``(4,)`` pixels ``x0, y0, x1, y1``.

    Returns:
        The share of the mask pixels inside the box, 0 for an empty mask.
    """
    total = int(np.count_nonzero(mask))
    if total == 0:
        return 0.0
    left, top = int(np.floor(box[0])), int(np.floor(box[1]))
    right, bottom = int(np.ceil(box[2])), int(np.ceil(box[3]))
    return int(np.count_nonzero(mask[top:bottom, left:right])) / total


def choose_mask(
    masks: np.ndarray, scores: np.ndarray, box: np.ndarray, size: tuple[int, int]
) -> tuple[np.ndarray, float, bool]:
    """Pick the mask of a box among the masks the decoder proposed.

    Args:
        masks: boolean ``(K, H, W)``.
        scores: ``(K,)`` the predicted IoU of each.
        box: ``(4,)`` pixels.
        size: image height and width.

    Returns:
        The mask, the factor of the score (the predicted IoU, or ``FALLBACK_SCORE``) and whether the mask is
        the box itself (the fallback).
    """
    for index in sorted(range(masks.shape[0]), key=lambda item: (-float(scores[item]), item)):
        if inside_share(masks[index], box) >= CONSISTENT:
            return masks[index], float(np.clip(scores[index], 0.0, 1.0)), False
    return _matching.box_mask(box, size[0], size[1]), FALLBACK_SCORE, True


def read_boxes(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Read the boxes the server wrote for the job.

    Args:
        path: the ``inputs.boxes`` file.

    Returns:
        Image id to its boxes ``{class, bbox, score}``.
    """
    found: dict[str, list[dict[str, Any]]] = json.loads(path.read_text(encoding="utf-8"))
    return found


class Family:
    """The worker of ``ins-derived-boxsam``.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.stamp = _common.inputs_stamp(spec)  # the files of an earlier attempt are kept only for it
        params: dict[str, Any] = spec.get("params") or {}
        self.min_area = float(params.get("min_area", DEFAULT_MIN_AREA))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.sam_cache = Path(str(self.inputs["sam_cache"])) if self.inputs.get("sam_cache") else None
        fake = bool((spec.get("test") or {}).get("fake"))
        sam_spec = {**spec, "component": (spec.get("component") or {}).get("sam") or {}}
        self.sam: _sam_adapters.FakeAdapter | _sam_adapters.Sam2Adapter = (
            _sam_adapters.FakeAdapter(sam_spec) if fake else _sam_adapters.Sam2Adapter(sam_spec)
        )
        self.loaded = False
        self.fallbacks = 0
        self.decoded = 0

    def load(self) -> None:
        """Build the SAM network once."""
        if not self.loaded:
            self.sam.load()
            self.loaded = True

    def features(self, image_id: str, rgb: np.ndarray) -> dict[str, np.ndarray]:
        """Give the SAM embedding of an image, from the SAM cache when it is there.

        Args:
            image_id: the image.
            rgb: uint8 ``(H, W, 3)``.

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
        return arrays

    def masks_of(
        self, rgb: np.ndarray, found: dict[str, np.ndarray], boxes: list[dict[str, Any]]
    ) -> _instances.Found:
        """Turn the boxes of an image into masks.

        Args:
            rgb: uint8 ``(H, W, 3)``.
            found: the SAM embedding.
            boxes: ``[{class, bbox, score}]``.

        Returns:
            ``(class id, mask, score)`` of each mask that reaches ``min_area``.
        """
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        result: _instances.Found = []
        for item in boxes:
            pixels = pixel_box([float(value) for value in item["bbox"]], height, width)
            masks, predicted = self.sam.decode(
                found, (height, width), np.zeros((0, 2), np.float32), np.zeros(0, np.int32), pixels, True
            )
            mask, factor, fallback = choose_mask(masks, predicted, pixels, (height, width))
            if int(np.count_nonzero(mask)) < max(1.0, self.min_area * height * width):
                continue
            self.fallbacks += int(fallback)
            self.decoded += int(not fallback)
            result.append((str(item["class"]), mask, round(float(item["score"]) * factor, 6)))
        return result

    def predict_folder(
        self, items: list[dict[str, Any]], boxes: dict[str, list[dict[str, Any]]], name: str, session: Any
    ) -> dict[str, Any]:
        """Write the masks of the images that have boxes into one folder.

        Args:
            items: ``[{id, path}]``.
            boxes: image id to its boxes.
            name: the folder in the output folder.
            session: the protocol session.

        Returns:
            ``{predicted, skipped}``; an image an earlier attempt finished counts as predicted.
        """
        folder = self.out_dir / name
        kept = _common.kept_outputs(
            folder, [str(item["id"]) for item in items if str(item["id"]) in boxes], self.stamp
        )
        skipped: list[str] = []
        predicted = 0
        for number, item in enumerate(items):
            if session.cancelled():
                break
            image_id = str(item["id"])
            session.progress(PHASE, number + 1, len(items))
            if image_id not in boxes:
                continue
            if image_id in kept:
                predicted += 1
                continue
            try:
                rgb = np.asarray(_embedding.decode(str(item["path"])))
            except _embedding.UNREADABLE as error:
                _common.warn_unreadable(session, image_id, error)
                skipped.append(image_id)
                continue
            size = (int(rgb.shape[1]), int(rgb.shape[0]))
            found_masks: _instances.Found = []
            if boxes[image_id]:
                self.load()
                found_masks = self.masks_of(rgb, self.features(image_id, rgb), boxes[image_id])
            _instances.write_instances(folder / f"{image_id}.npz", size, found_masks)
            predicted += 1
        return {"predicted": predicted, "skipped": skipped}

    def fit(self, session: Any) -> dict[str, Any]:
        """Decode the boxes of the validation images and of the targets; nothing is trained.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, predicted, skipped, decoded, fallbacks, train_seconds, predict_seconds}``;
            ``trained`` is false when the job was cancelled.
        """
        started = time.monotonic()
        boxes = read_boxes(Path(str(self.inputs["boxes"])))
        validation = self.predict_folder(
            list(self.inputs.get("validation") or []), boxes, VALIDATION, session
        )
        predicted = self.predict_folder(list(self.inputs.get("predict") or []), boxes, INSTANCES, session)
        return {
            "trained": not session.cancelled(),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "decoded": self.decoded,
            "fallbacks": self.fallbacks,
            "train_seconds": 0.0,
            "predict_seconds": round(time.monotonic() - started, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Decode the boxes of ``inputs.predict``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, decoded, fallbacks, predict_seconds}``.
        """
        started = time.monotonic()
        boxes = read_boxes(Path(str(self.inputs["boxes"])))
        result = self.predict_folder(list(self.inputs.get("predict") or []), boxes, INSTANCES, session)
        return {
            **result,
            "decoded": self.decoded,
            "fallbacks": self.fallbacks,
            "predict_seconds": round(time.monotonic() - started, 3),
        }

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the masks of a random image: one valid mask per box and the same masks twice.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.load()
        height, width = SELF_CHECK_SIZE
        rgb = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
        boxes = [{"class": "c", "bbox": [0.1, 0.1, 0.5, 0.5], "score": 0.9}]
        first, again = (self.masks_of(rgb, self.sam.encode(rgb), boxes) for _ in range(2))
        checks = []
        if len(first) == 1 and first[0][1].shape == (height, width) and bool(first[0][1].any()):
            checks.append("shape")
        if all(0.0 <= score <= 1.0 for _, _, score in first):
            checks.append("range")
        if len(first) == len(again) and all(
            np.array_equal(one[1], two[1]) and one[2] == two[2] for one, two in zip(first, again, strict=True)
        ):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
