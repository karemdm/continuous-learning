"""The test family ``fake-detect``: deterministic boxes from a hash of the bytes, NumPy only, no network.

It follows the detection contract like a real family (docs/models/README.md 2.3), so the dataset view, the
prediction file ``boxes.jsonl``, the suggestions of kind ``box``, the model card and the measure can be
exercised without PyTorch. It learns nothing about the pixels:

- ``fit`` reads the dataset view (``inputs.dataset``, ``dataset.jsonl``) and keeps, per class, the mean box
  and the number of boxes (``weights/fake.json``); it then predicts ``inputs.validation`` into
  ``validation.boxes.jsonl`` and ``inputs.predict`` into ``boxes.jsonl``.
- ``predict`` loads ``inputs.weights`` and predicts ``inputs.predict`` into ``boxes.jsonl``.
- A prediction gives every class ``boxes_per_class`` boxes around its mean box, moved and scored by a random
  generator seeded with the SHA-256 of the image bytes and the seed: the same bytes always give the same
  boxes. Each box also gets a near copy with a lower score, which the core's NMS removes.
- With ``score_by_fit`` the score is the overlap (IoU) of the box with the mean box, not a random number,
  so the best boxes of a dataset whose boxes sit near the mean are also the right ones and the calibration
  can find Likely boxes (the batch dialog of the screens needs them).
- An image that cannot be read (missing or empty file) gives a ``bad_image`` warning and no line; the job goes
  on. The cancel request is checked between images; a job that resumes after a restart keeps the lines it had
  written for the same examples and settings (``_common.kept_lines``).
"""

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import _common
import numpy as np

WEIGHTS_FILE = "weights/fake.json"
BOXES_FILE = "boxes.jsonl"
VALIDATION_FILE = "validation.boxes.jsonl"
SELF_CHECK_IMAGES = 4
JITTER = 0.05  # how far a predicted centre moves from the mean, relative to the image
COPY_SHIFT = 0.01  # the near copy of a box (for NMS) is moved by this much
COPY_SCORE = 0.9  # and keeps this share of the score
MIN_SIDE = 0.02


def mean_boxes(lines: list[dict[str, Any]], classes: list[str]) -> dict[str, dict[str, Any]]:
    """Average the boxes of each class of the dataset view.

    Args:
        lines: the lines of the dataset view.
        classes: the class ids of the job.

    Returns:
        Class id to ``{bbox, n}``: the mean ``x, y, w, h`` and the number of boxes (a class with no box gets a
        box in the middle of the image and ``n`` 0).
    """
    found: dict[str, list[list[float]]] = {name: [] for name in classes}
    for line in lines:
        for item in line.get("objects") or []:
            if item.get("kind") == "box" and item.get("class") in found:
                found[str(item["class"])].append([float(value) for value in item["bbox"]])
    model: dict[str, dict[str, Any]] = {}
    for name, boxes in found.items():
        bbox = np.mean(np.array(boxes), axis=0) if boxes else np.array([0.25, 0.25, 0.5, 0.5])
        model[name] = {"bbox": [round(float(value), 6) for value in bbox], "n": len(boxes)}
    return model


def overlap(first: list[float], second: list[float]) -> float:
    """Measure the intersection over union of two relative ``x, y, w, h`` boxes.

    Args:
        first: the first box.
        second: the second box.

    Returns:
        The IoU, from 0 to 1.
    """
    width = min(first[0] + first[2], second[0] + second[2]) - max(first[0], second[0])
    height = min(first[1] + first[3], second[1] + second[3]) - max(first[1], second[1])
    inside = max(0.0, width) * max(0.0, height)
    union = first[2] * first[3] + second[2] * second[3] - inside
    return inside / union if union > 0 else 0.0


def image_boxes(
    data: bytes, model: dict[str, dict[str, Any]], seed: int, per_class: int, by_fit: bool = False
) -> list[dict[str, Any]]:
    """Predict the boxes of one image from its bytes.

    Args:
        data: the bytes of the image file.
        model: class id to its mean box (``mean_boxes``).
        seed: the seed of the job.
        per_class: the boxes per class (each with a near copy).
        by_fit: score a box by its overlap with the mean box instead of at random.

    Returns:
        ``[{bbox, class, score}]``, relative boxes inside the image, scores from 0 to 1.
    """
    digest = hashlib.sha256(data + seed.to_bytes(8, "little", signed=True)).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    boxes: list[dict[str, Any]] = []
    for name in sorted(model):
        x, y, w, h = model[name]["bbox"]
        for _ in range(per_class):
            width = float(np.clip(w * rng.uniform(0.8, 1.2), MIN_SIDE, 1.0))
            height = float(np.clip(h * rng.uniform(0.8, 1.2), MIN_SIDE, 1.0))
            left = float(np.clip(x + w / 2 + rng.normal(0.0, JITTER) - width / 2, 0.0, 1.0 - width))
            top = float(np.clip(y + h / 2 + rng.normal(0.0, JITTER) - height / 2, 0.0, 1.0 - height))
            score = float(rng.uniform(0.05, 1.0))
            if by_fit:
                score = max(0.05, overlap([left, top, width, height], [x, y, w, h]))
            near = min(left + COPY_SHIFT, 1.0 - width)
            for bbox, value in (
                ([left, top, width, height], score),
                ([near, top, width, height], score * COPY_SCORE),
            ):
                boxes.append({"bbox": [round(v, 6) for v in bbox], "class": name, "score": round(value, 6)})
    return boxes


class Family:
    """The worker of ``fake-detect``.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params = spec.get("params") or {}
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.per_class = int(params.get("boxes_per_class", 2))
        self.delay = int(params.get("delay_ms", 0)) / 1000.0
        self.by_fit = bool(params.get("score_by_fit", False))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.stamp = _common.inputs_stamp(spec)  # the lines of an earlier attempt are kept only for it

    def fit(self, session: Any) -> dict[str, Any]:
        """Keep the mean box of each class, then predict the validation and the images to suggest for.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, boxes, predicted, skipped, train_seconds, predict_seconds}``; ``trained`` is false
            when the job was cancelled.
        """
        started = time.monotonic()
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        model = mean_boxes(lines, self.classes)
        weights = self.out_dir / WEIGHTS_FILE
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_text(json.dumps({"classes": model}), encoding="utf-8")
        session.log(f"learned the mean box of {len(model)} classes from {len(lines)} images")
        trained = time.monotonic()
        validation = self._predict_file(
            model, list(self.inputs.get("validation") or []), VALIDATION_FILE, session
        )
        predicted = self._predict_file(model, list(self.inputs.get("predict") or []), BOXES_FILE, session)
        return {
            "trained": not session.cancelled(),
            "boxes": sum(int(item["n"]) for item in model.values()),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the mean boxes of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, predict_seconds}``.
        """
        started = time.monotonic()
        model = json.loads(Path(str(self.inputs["weights"])).read_text(encoding="utf-8"))["classes"]
        result = self._predict_file(model, list(self.inputs.get("predict") or []), BOXES_FILE, session)
        return {**result, "predict_seconds": round(time.monotonic() - started, 3)}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on tiny inputs: shapes, ranges and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, steps, checks}``.
        """
        model = mean_boxes(
            [{"objects": [{"kind": "box", "class": "a", "bbox": [0.1, 0.2, 0.3, 0.4]}]}], ["a"]
        )
        steps = 0
        for step in range(SELF_CHECK_IMAGES):
            if session.cancelled():
                break
            data = f"image-{step}".encode()
            boxes = image_boxes(data, model, self.seed, self.per_class)
            if boxes != image_boxes(data, model, self.seed, self.per_class) or not all(
                valid_box(item) for item in boxes
            ):
                raise ValueError(f"fake boxes failed their check at step {step}")
            steps = step + 1
            session.progress("self_check", steps, SELF_CHECK_IMAGES)
        ok = steps == SELF_CHECK_IMAGES
        return {"ok": ok, "steps": steps, "checks": ["shape", "range", "determinism"] if ok else []}

    def _predict_file(
        self, model: dict[str, dict[str, Any]], items: list[dict[str, Any]], name: str, session: Any
    ) -> dict[str, Any]:
        """Predict images into one ``boxes.jsonl`` file, one line per image that could be read.

        Args:
            model: class id to its mean box.
            items: ``[{id, path}]``.
            name: the file name in the output folder.
            session: the protocol session.

        Returns:
            ``{predicted, skipped}``: how many images got a line (those an earlier attempt finished included,
            ``_common.kept_lines``), and the ids of the unreadable ones.
        """
        path = self.out_dir / name
        kept = _common.kept_lines(path, [str(item["id"]) for item in items], self.stamp)
        skipped: list[str] = []
        predicted = 0
        with path.open("a", encoding="utf-8") as out:
            for number, item in enumerate(items):
                if session.cancelled():
                    break
                if str(item["id"]) in kept:
                    predicted += 1
                    session.progress("predict", number + 1, len(items), kept=len(kept))
                    continue
                try:
                    data = Path(str(item["path"])).read_bytes()
                except OSError:
                    data = b""
                if not data:
                    skipped.append(str(item["id"]))
                    _common.warn_unreadable(session, item["id"])
                    continue
                boxes = image_boxes(data, model, self.seed, self.per_class, self.by_fit)
                out.write(json.dumps({"image_id": item["id"], "boxes": boxes}) + "\n")
                out.flush()  # a stop keeps this image done
                predicted += 1
                session.progress("predict", number + 1, len(items), kept=len(kept))
                if self.delay:
                    time.sleep(self.delay)
        return {"predicted": predicted, "skipped": skipped}


def valid_box(item: dict[str, Any]) -> bool:
    """Tell whether a predicted box has the shape of ``boxes.jsonl``.

    Args:
        item: the box.

    Returns:
        True for four numbers inside the image with a positive size and a score from 0 to 1.
    """
    x, y, w, h = item["bbox"]
    inside = 0.0 <= x and 0.0 <= y and w > 0 and h > 0 and x + w <= 1.0 + 1e-6 and y + h <= 1.0 + 1e-6
    return inside and 0.0 <= float(item["score"]) <= 1.0 and isinstance(item["class"], str)
