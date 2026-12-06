"""The worker of the DETR fine-tuning families (``det-finetune-rfdetr``, ``det-finetune-dfine``).

A pretrained detector is fine-tuned on the boxes of a project.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.detector`` (the
architecture of the variant, its input size, preprocessing and the cached weights file the server downloaded
with the person's consent; the worker never downloads anything). The network is ``_rfdetr.RfDetrEngine`` or,
for the ``dfine`` component, ``_dfine.DFineEngine`` (``ENGINES``);
``spec["test"]["fake"]`` (tests only) swaps it for ``FakeEngine``, a tiny NumPy detector with the same
contract, so the loop, the files and the protocol are tested without PyTorch.

**fit** (``inputs.dataset``, ``inputs.validation_dataset``, ``inputs.validation``, ``inputs.predict``):

1. The training images (the dataset view: every box a person drew, corrected or confirmed; full replay) are
   decoded batch by batch, squashed to the input size and mirrored at random; nothing is kept in memory
   between batches, so a large project does not fill the RAM. The optimiser steps after about
   ``EFFECTIVE_BATCH`` images, fewer on a small set (``accumulation``), and a training makes at least
   ``MIN_STEPS`` steps: on a small project it runs more epochs than asked (``planned_epochs``), and it never
   stops early before that minimum.
2. After every epoch the validation images are predicted and their mAP50 (IoU 0.5, every class with a box)
   is reported in an ``epoch`` line; the weights of the best epoch are kept and the training stops after
   ``patience`` epochs without a better one. The validation only picks the epoch (and, in the core,
   calibrates the levels); the measure is on the reference boxes, apart.
3. ``weights/model.json`` (classes, input size, architecture, the weights file) and the weights, then
   ``inputs.validation`` into ``validation.boxes.jsonl`` and ``inputs.predict`` into ``boxes.jsonl``.

With ``inputs.start_weights`` (either file of an earlier version of the same variant) the training starts
from that version instead of the pretrained weights, when its classes are the classes of the job (a warm
start); otherwise a ``warm_start_skipped`` warning says why and the pretrained weights are used.

**predict** loads ``inputs.weights`` (either file of the artefact) and predicts ``inputs.predict``.

**export** loads ``inputs.weights`` and writes ``model.onnx`` (input ``image``, outputs ``scores`` and
``boxes``), then runs it in ONNX Runtime, when installed, on a random batch and compares both outputs.

Each line of a prediction file is ``{image_id, boxes: [{bbox, class, score}]}`` (relative ``x, y, w, h``); the
core applies ``score_threshold`` and ``nms_iou``. An unreadable image gives a ``bad_image`` warning and no
line; the cancel is checked between batches. Progress phases: ``train``, ``validate``, ``predict``. The same
seed and inputs give the same boxes on the same machine.
"""

import importlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Protocol

import _dfine
import _embedding
import _rfdetr
import numpy as np
from PIL import Image

MODEL_JSON = "weights/model.json"
BOXES_FILE = "boxes.jsonl"
VALIDATION_FILE = "validation.boxes.jsonl"
PHASE_TRAIN = "train"
PHASE_VALIDATE = "validate"
PHASE_PREDICT = "predict"
MIN_SCORE = 0.01  # boxes below this score are not written
MATCH_IOU = 0.5  # the IoU of a true box in the validation mAP50
FAKE_SIZE = 16
SELF_CHECK_SIZE = (40, 56)
ONNX_TOLERANCE = 1e-3
EXPORT_BATCH = 2
EFFECTIVE_BATCH = 16  # images per optimiser step on a large set, accumulating the batches
STEPS_PER_EPOCH = 4  # a small set still gets at least about this many optimiser steps an epoch
MIN_STEPS = 300  # optimiser steps a training makes at least: a new class head needs hundreds
ROW_EXAMPLES = 8  # training images the network reads to pick the pretrained class rows of each class
ENGINES: dict[str, type[_rfdetr.RfDetrEngine]] = {"rfdetr": _rfdetr.RfDetrEngine, "dfine": _dfine.DFineEngine}
Target = tuple[np.ndarray, np.ndarray]
Found = tuple[np.ndarray, np.ndarray, np.ndarray]


def accumulation(images: int, batch_size: int) -> int:
    """Give how many batches go into one optimiser step.

    About ``EFFECTIVE_BATCH`` images on a large set; on a small one fewer, so that an epoch still makes about
    ``STEPS_PER_EPOCH`` steps (with 14 images, 16 images a step would be one step an epoch).

    Args:
        images: the training images.
        batch_size: the images of a batch.

    Returns:
        The batches per step, at least 1.
    """
    per_step = min(EFFECTIVE_BATCH, max(batch_size, images // STEPS_PER_EPOCH))
    return max(1, per_step // batch_size)


def planned_epochs(asked: int, images: int, batch_size: int, min_steps: int = MIN_STEPS) -> tuple[int, int]:
    """Give the epochs a training runs, so that it makes at least ``min_steps`` optimiser steps.

    Args:
        asked: the epochs of the parameters.
        images: the training images.
        batch_size: the images of a batch.
        min_steps: the optimiser steps to make at least.

    Returns:
        ``(epochs, floor)``: the epochs to run (``asked`` or more) and the first epoch at which the minimum of
        steps is reached (no early stop before it).
    """
    batches = max(1, -(-images // batch_size))
    steps = max(1, -(-batches // accumulation(images, batch_size)))
    floor = -(-min_steps // steps)
    return max(asked, floor), floor


class Engine(Protocol):
    """What the loop needs from a network (``_rfdetr.RfDetrEngine`` or ``FakeEngine``)."""

    size: int
    mirror: bool
    mean: list[float]
    std: list[float]
    interpolation: str

    def plan(self, accumulate: int, epochs: int) -> None:
        """Set the batches per optimiser step and the epochs of the schedule, before ``build``."""

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, Target]] | None = None,
    ) -> None:
        """Build the network for the classes (from ``start`` on a warm start; ``examples`` pick the rows)."""

    def train_step(self, pixels: np.ndarray, targets: list[Target]) -> float:
        """Learn from one batch and give its loss."""

    def end_epoch(self) -> None:
        """Close an epoch."""

    def predict(self, pixels: np.ndarray) -> list[Found]:
        """Give the boxes, classes and scores of each image of a batch."""

    def state(self) -> Any:
        """Copy the weights."""

    def load_state(self, state: Any) -> None:
        """Put weights back."""

    def save(self, folder: Path) -> str:
        """Write the weights and give the file name."""

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights."""

    def export(self, target: Path, example: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Write ``model.onnx`` and give the outputs of the network on the example."""

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries."""


class FakeEngine:
    """A tiny NumPy stand-in for RF-DETR: one box per class, where that class's boxes are on average.

    The score of a class is near 1 when the mean colour of an image is near the mean colour of the training
    images of that class. Training moves both means towards each batch, so the epochs, the best epoch and the
    files behave as with the network.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.size = FAKE_SIZE
        self.mirror = False  # its boxes are the mean of the class: a mirror would move them
        self.mean = [0.0, 0.0, 0.0]
        self.std = [1.0, 1.0, 1.0]
        self.interpolation = "bilinear"
        self.rate = 0.5
        self.boxes = np.zeros((0, 4), np.float32)
        self.colours = np.zeros((0, 3), np.float32)
        self.seen = np.zeros(0, np.float32)
        self.planned = (1, 1)

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, Target]] | None = None,
    ) -> None:
        """Start with no knowledge of the classes, or with the means of an earlier version.

        Args:
            classes: the class ids.
            pretrained: ignored.
            start: the ``model.npz`` of an earlier version with the same classes (a warm start).
            examples: ignored.
        """
        count = len(classes)
        self.boxes = np.tile(np.asarray([[0.25, 0.25, 0.5, 0.5]], np.float32), (count, 1))
        self.colours = np.full((count, 3), 0.5, np.float32)
        self.seen = np.zeros(count, np.float32)
        if start is not None:
            with np.load(start, allow_pickle=False) as stored:
                self.load_state({key: stored[key] for key in ("boxes", "colours", "seen")})

    def train_step(self, pixels: np.ndarray, targets: list[Target]) -> float:
        """Move the means of the classes of a batch towards it.

        Args:
            pixels: ``(N, 3, size, size)``.
            targets: per image, its relative ``(cx, cy, w, h)`` boxes and class numbers.

        Returns:
            The mean distance before the step.
        """
        losses = []
        for image, (boxes, classes) in zip(pixels, targets, strict=True):
            colour = image.reshape(3, -1).mean(axis=1)
            for box, number in zip(boxes, classes, strict=True):
                corner = np.asarray([box[0] - box[2] / 2, box[1] - box[3] / 2, box[2], box[3]], np.float32)
                losses.append(float(np.abs(self.boxes[number] - corner).mean()))
                self.boxes[number] += self.rate * (corner - self.boxes[number])
                self.colours[number] += self.rate * (colour - self.colours[number])
                self.seen[number] = 1.0
        return float(np.mean(losses)) if losses else 0.0

    def plan(self, accumulate: int, epochs: int) -> None:
        """Keep the plan of the training (the fake steps at every batch).

        Args:
            accumulate: the batches per optimiser step.
            epochs: the epochs of the schedule.
        """
        self.planned = (accumulate, epochs)

    def end_epoch(self) -> None:
        """Slow the learning down, like a schedule."""
        self.rate *= 0.8

    def predict(self, pixels: np.ndarray) -> list[Found]:
        """Give one box per learnt class.

        Args:
            pixels: ``(N, 3, size, size)``.

        Returns:
            Per image: boxes, class numbers and scores.
        """
        learnt = np.flatnonzero(self.seen > 0)
        found = []
        for image in pixels:
            colour = image.reshape(3, -1).mean(axis=1)
            distance = np.abs(self.colours[learnt] - colour).mean(axis=1)
            scores = np.exp(-4.0 * distance).astype(np.float32)
            found.append((self.boxes[learnt].copy(), learnt.astype(np.int64), scores))
        return found

    def state(self) -> dict[str, np.ndarray]:
        """Copy the means.

        Returns:
            The arrays.
        """
        return {"boxes": self.boxes.copy(), "colours": self.colours.copy(), "seen": self.seen.copy()}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Put the means back.

        Args:
            state: a copy from ``state``.
        """
        self.boxes, self.colours, self.seen = state["boxes"], state["colours"], state["seen"]

    def save(self, folder: Path) -> str:
        """Write the means.

        Args:
            folder: the ``weights`` folder.

        Returns:
            The file name.
        """
        name = "model.npz"
        with (folder / name).open("wb") as handle:
            np.savez(handle, boxes=self.boxes, colours=self.colours, seen=self.seen)
        return name

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Read the means of a version.

        Args:
            folder: the ``weights`` folder.
            classes: the classes of the version.
            file: the file name.
        """
        self.build(classes, False)
        with np.load(folder / file, allow_pickle=False) as stored:
            self.load_state({key: stored[key] for key in ("boxes", "colours", "seen")})

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries.

        Returns:
            ``{numpy}``.
        """
        return {"numpy": np.__version__}

    def export(self, target: Path, example: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Write a stand-in file (it is not an ONNX model) and give the outputs of the means.

        Args:
            target: the ``model.onnx`` path.
            example: the batch.

        Returns:
            ``(scores, boxes)`` shaped like those of the network: one query per class.
        """
        target.write_bytes(b"fake")
        count = len(self.boxes)
        scores = np.zeros((len(example), count, count), np.float32)
        for index, (_, classes, values) in enumerate(self.predict(example)):
            scores[index, classes, classes] = values  # query i is class i
        boxes = np.tile(to_centres(self.boxes)[None], (len(example), 1, 1)).astype(np.float32)
        return scores, boxes


def engine_class(spec: dict[str, Any]) -> type[_rfdetr.RfDetrEngine]:
    """Give the network of the component of a job.

    Args:
        spec: the content of ``spec.json`` (``component.detector.id``).

    Returns:
        The engine of ``ENGINES`` for that component; RF-DETR when the spec names none.
    """
    detector: dict[str, Any] = (spec.get("component") or {}).get("detector") or {}
    chosen: type[_rfdetr.RfDetrEngine] = ENGINES.get(str(detector.get("id") or "rfdetr"), ENGINES["rfdetr"])
    return chosen


def read_lines(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file.

    Args:
        path: the file.

    Returns:
        One object per non-empty line.
    """
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]


def iou(box: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Give the IoU of one relative ``x, y, w, h`` box with several.

    Args:
        box: ``(4,)``.
        others: ``(n, 4)``.

    Returns:
        ``(n,)``.
    """
    x0 = np.maximum(box[0], others[:, 0])
    y0 = np.maximum(box[1], others[:, 1])
    x1 = np.minimum(box[0] + box[2], others[:, 0] + others[:, 2])
    y1 = np.minimum(box[1] + box[3], others[:, 1] + others[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    union = box[2] * box[3] + others[:, 2] * others[:, 3] - inter
    result: np.ndarray = np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)
    return result


def average_precision(hits: list[tuple[float, bool]], positives: int) -> float:
    """Give the all-point interpolated average precision of ranked detections.

    Args:
        hits: ``(score, true)`` of every detection of a class.
        positives: the true boxes of the class.

    Returns:
        The AP, from 0 to 1.
    """
    if positives == 0 or not hits:
        return 0.0
    ranked = sorted(hits, key=lambda item: -item[0])
    true = np.cumsum([1.0 if hit else 0.0 for _, hit in ranked])
    recall = np.concatenate([[0.0], true / positives])
    precision = np.concatenate([[1.0], true / np.arange(1, len(ranked) + 1)])
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))


def map50(truth: dict[str, Target], found: dict[str, Found], classes: int) -> float:
    """Give the mAP50 of predictions: the mean AP at IoU 0.5 of the classes with a true box.

    Args:
        truth: image id to its relative ``x, y, w, h`` boxes and class numbers.
        found: image id to its predicted boxes, classes and scores.
        classes: the number of classes.

    Returns:
        The mAP50, 0 when no class has a true box.
    """
    values = []
    for number in range(classes):
        hits: list[tuple[float, bool]] = []
        positives = 0
        for image_id, (boxes, labels) in truth.items():
            true = boxes[labels == number]
            positives += len(true)
            predicted, predicted_labels, scores = found.get(
                image_id, (np.zeros((0, 4)), np.zeros(0), np.zeros(0))
            )
            mine = np.flatnonzero(predicted_labels == number)
            taken = np.zeros(len(true), bool)
            for row in mine[np.argsort(-scores[mine], kind="stable")]:
                overlap = iou(predicted[row], true) if len(true) else np.zeros(0)
                best = int(np.argmax(overlap)) if len(overlap) else -1
                hit = best >= 0 and overlap[best] >= MATCH_IOU and not taken[best]
                if hit:
                    taken[best] = True
                hits.append((float(scores[row]), bool(hit)))
        if positives:
            values.append(average_precision(hits, positives))
    return float(np.mean(values)) if values else 0.0


def to_centres(boxes: np.ndarray) -> np.ndarray:
    """Turn relative ``x, y, w, h`` boxes into ``cx, cy, w, h``.

    Args:
        boxes: ``(n, 4)``.

    Returns:
        ``(n, 4)`` float32.
    """
    result = boxes.astype(np.float32).copy()
    result[:, 0] += result[:, 2] / 2
    result[:, 1] += result[:, 3] / 2
    return result


class Family:
    """The worker of the DETR fine-tuning families.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.params = params
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.batch_size = max(1, int(params.get("batch_size", 4)))
        fake = bool((spec.get("test") or {}).get("fake"))
        self.engine: Engine = FakeEngine(spec) if fake else engine_class(spec)(spec)
        # the stand-in needs no minimum of steps; ``test.min_steps`` sets one to test the plan
        self.min_steps = int((spec.get("test") or {}).get("min_steps", 0 if fake else MIN_STEPS))

    def pixels(self, path: str, mirror: bool = False) -> np.ndarray:
        """Decode an image into the input of the network.

        Args:
            path: the file.
            mirror: flip it left to right.

        Returns:
            float32 ``(3, size, size)``.

        Raises:
            OSError: if the file cannot be read.
        """
        image = _embedding.decode(path)
        if mirror:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        engine = self.engine
        pixels: np.ndarray = _embedding.preprocess(
            image, engine.size, engine.mean, engine.std, engine.interpolation
        )
        return pixels

    def samples(self, lines: list[dict[str, Any]]) -> list[tuple[dict[str, Any], np.ndarray, np.ndarray]]:
        """Keep the boxes of the job's classes of each line of a dataset view.

        Args:
            lines: the view.

        Returns:
            ``(line, boxes x, y, w, h, class numbers)`` per image.
        """
        index = {name: number for number, name in enumerate(self.classes)}
        result = []
        for line in lines:
            objects = [
                item
                for item in line.get("objects") or []
                if item.get("kind") == "box" and item["class"] in index
            ]
            boxes = np.asarray([item["bbox"] for item in objects], np.float32).reshape(-1, 4)
            labels = np.asarray([index[item["class"]] for item in objects], np.int64)
            result.append((line, boxes, labels))
        return result

    def train_epoch(
        self,
        samples: list[tuple[dict[str, Any], np.ndarray, np.ndarray]],
        epoch: int,
        epochs: int,
        session: Any,
    ) -> list[float]:
        """Run one epoch over the training images, in a seeded order, each mirrored at random.

        Args:
            samples: the training images and their boxes.
            epoch: the epoch, from 1.
            epochs: how many at most.
            session: the protocol session.

        Returns:
            The loss of every batch (empty after a cancel before the first one).
        """
        rng = np.random.default_rng(self.seed + epoch)
        order = rng.permutation(len(samples))
        batches = max(1, -(-len(samples) // self.batch_size))
        losses: list[float] = []
        for number, start in enumerate(range(0, len(order), self.batch_size)):
            if session.cancelled():
                break
            pixels, targets = [], []
            for row in order[start : start + self.batch_size]:
                line, boxes, labels = samples[int(row)]
                mirror = self.engine.mirror and bool(rng.random() < 0.5)
                try:
                    pixels.append(self.pixels(str(line["path"]), mirror))
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    image_id = str(line["image_id"])
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    continue
                centres = to_centres(boxes)
                if mirror:
                    centres[:, 0] = 1.0 - centres[:, 0]
                targets.append((centres, labels))
            if pixels:
                losses.append(self.engine.train_step(np.stack(pixels), targets))
            session.progress(PHASE_TRAIN, (epoch - 1) * batches + number + 1, epochs * batches)
        self.engine.end_epoch()
        return losses

    def find(
        self, items: list[dict[str, Any]], phase: str, session: Any
    ) -> tuple[dict[str, Found], list[str]]:
        """Predict images batch by batch.

        Args:
            items: ``[{id, path}]``.
            phase: the progress phase.
            session: the protocol session.

        Returns:
            Image id to its boxes, classes and scores, and the ids that could not be read.
        """
        found: dict[str, Found] = {}
        skipped: list[str] = []
        for start in range(0, len(items), self.batch_size):
            if session.cancelled():
                break
            ids, pixels = [], []
            for item in items[start : start + self.batch_size]:
                image_id = str(item["id"])
                try:
                    pixels.append(self.pixels(str(item["path"])))
                    ids.append(image_id)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    skipped.append(image_id)
            if pixels:
                found.update(zip(ids, self.engine.predict(np.stack(pixels)), strict=True))
            session.progress(phase, min(len(items), start + self.batch_size), len(items))
        return found, skipped

    def write_boxes(self, name: str, items: list[dict[str, Any]], found: dict[str, Found]) -> int:
        """Write a prediction file, one line per image that was predicted, in the order asked.

        Args:
            name: the file name in the output folder.
            items: the images asked for.
            found: their predictions.

        Returns:
            How many lines were written.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        written = 0
        with (self.out_dir / name).open("w", encoding="utf-8") as out:
            for item in items:
                image_id = str(item["id"])
                if image_id not in found:
                    continue
                boxes, labels, scores = found[image_id]
                lines = [
                    {
                        "bbox": [round(float(value), 6) for value in boxes[row]],
                        "class": self.classes[int(labels[row])],
                        "score": round(float(scores[row]), 6),
                    }
                    for row in range(len(labels))
                    if scores[row] >= MIN_SCORE and boxes[row][2] > 0 and boxes[row][3] > 0
                ]
                out.write(json.dumps({"image_id": image_id, "boxes": lines}) + "\n")
                written += 1
        return written

    def validation_truth(self) -> tuple[list[dict[str, Any]], dict[str, Target]]:
        """Read the validation boxes the core gave (none: the last epoch is kept).

        Returns:
            The validation images as ``[{id, path}]`` and image id to its boxes and class numbers.
        """
        given = self.inputs.get("validation_dataset")
        if not given or not Path(str(given)).is_file():
            return [], {}
        samples = self.samples(read_lines(Path(str(given))))
        items = [{"id": str(line["image_id"]), "path": str(line["path"])} for line, _, _ in samples]
        return items, {str(line["image_id"]): (boxes, labels) for line, boxes, labels in samples}

    def row_examples(
        self, samples: list[tuple[dict[str, Any], np.ndarray, np.ndarray]]
    ) -> list[tuple[np.ndarray, Target]]:
        """Read the first training images with boxes, for the network to pick the pretrained class rows.

        Args:
            samples: the training images and their boxes.

        Returns:
            Up to ``ROW_EXAMPLES`` pairs of the image ``(3, size, size)`` and its relative ``(cx, cy, w, h)``
            boxes with their class numbers; an image that cannot be read is skipped.
        """
        examples: list[tuple[np.ndarray, Target]] = []
        for line, boxes, labels in samples:
            if len(examples) >= ROW_EXAMPLES:
                break
            if not len(boxes):
                continue
            try:
                pixels = self.pixels(str(line["path"]), False)
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            examples.append((pixels, (to_centres(boxes), labels)))
        return examples

    def fit(self, session: Any) -> dict[str, Any]:
        """Fine-tune, keep the best epoch on the validation boxes, write the weights and the predictions.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, epochs_run, best_epoch, history, validation, predicted, skipped, train_seconds,
            predict_seconds, versions}``; ``trained`` is false when the job was cancelled.
        """
        started = time.monotonic()
        samples = self.samples(read_lines(Path(str(self.inputs["dataset"]))))
        check_items, truth = self.validation_truth()
        asked = max(1, int(self.params.get("epochs", 1)))
        patience = int(self.params.get("patience", 0))
        epochs, floor = planned_epochs(asked, len(samples), self.batch_size, self.min_steps)
        self.engine.plan(accumulation(len(samples), self.batch_size), epochs)
        start = self.start_weights(session)
        examples = self.row_examples(samples) if start is None else []
        self.engine.build(self.classes, pretrained=True, start=start, examples=examples)
        history: list[dict[str, Any]] = []
        best: tuple[float, int, Any] | None = None
        session.log(f"{len(samples)} training images, {len(check_items)} validation images, {epochs} epochs")
        if epochs > asked:
            session.log(f"{asked} epochs asked, {epochs} run: at least {self.min_steps} optimiser steps")
        for epoch in range(1, epochs + 1):
            if session.cancelled():
                break
            epoch_start = time.monotonic()
            losses = self.train_epoch(samples, epoch, epochs, session)
            if session.cancelled():
                break
            found, _ = self.find(check_items, PHASE_VALIDATE, session)
            value = map50(truth, found, len(self.classes)) if truth else 0.0
            metrics = {
                "loss": round(float(np.mean(losses)) if losses else 0.0, 5),
                "val_map50": round(value, 5),
                "seconds": round(time.monotonic() - epoch_start, 2),
            }
            history.append({"epoch": epoch, **metrics})
            session.epoch(epoch, epochs, metrics)
            if best is None or value > best[0] or not truth:
                best = (value, epoch, self.engine.state())
            if patience and truth and epoch >= floor and epoch - best[1] >= patience:
                session.log(f"early stop at epoch {epoch}: no better validation mAP50 since epoch {best[1]}")
                break
        if best is None or session.cancelled():
            return {
                "trained": False,
                "epochs_run": len(history),
                "history": history,
                "predicted": 0,
                "skipped": [],
            }
        self.engine.load_state(best[2])
        self.write_model()
        trained = time.monotonic()
        validation_items = list(self.inputs.get("validation") or [])
        checked, skipped = self.find(validation_items, PHASE_VALIDATE, session)
        self.write_boxes(VALIDATION_FILE, validation_items, checked)
        targets = list(self.inputs.get("predict") or [])
        found, missed = self.find(targets, PHASE_PREDICT, session)
        predicted = self.write_boxes(BOXES_FILE, targets, found)
        return {
            "trained": not session.cancelled(),
            "epochs_run": len(history),
            "best_epoch": best[1],
            "history": history,
            "validation": {"map50": round(best[0], 5), "n": len(check_items)},
            "predicted": predicted + len(checked),
            "skipped": skipped + missed,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
            "versions": self.engine.versions(),
        }

    def write_model(self) -> None:
        """Write the weights and ``weights/model.json`` (what a prediction or an export reads)."""
        target = self.out_dir / MODEL_JSON
        target.parent.mkdir(parents=True, exist_ok=True)
        file = self.engine.save(target.parent)
        description = {"classes": self.classes, "size": self.engine.size, "file": file}
        target.write_text(json.dumps(description, indent=2), encoding="utf-8")

    def load_model(self) -> None:
        """Load the version named by ``inputs.weights`` (either file of the artefact)."""
        folder = Path(str(self.inputs["weights"])).parent
        description = json.loads((folder / Path(MODEL_JSON).name).read_text(encoding="utf-8"))
        self.classes = [str(name) for name in description["classes"]]
        self.engine.size = int(description["size"])
        self.engine.load(folder, self.classes, str(description["file"]))

    def start_weights(self, session: Any) -> Path | None:
        """Find the weights of a warm start: the version of ``inputs.start_weights``, with the same classes.

        Args:
            session: the protocol session (a ``warm_start_skipped`` warning when the version does not fit).

        Returns:
            The weights file, or None to start from the pretrained weights.
        """
        given = self.inputs.get("start_weights")
        if not given:
            return None
        folder = Path(str(given)).parent
        try:
            description = json.loads((folder / Path(MODEL_JSON).name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            message = f"cannot read the version to start from: {folder}"
            session.warning("warm_start_skipped", message, {"reason": "unreadable"})
            return None
        if [str(name) for name in description.get("classes") or []] != self.classes:
            message = "the version to start from has other classes; starting from the pretrained weights"
            session.warning("warm_start_skipped", message, {"reason": "classes"})
            return None
        return folder / str(description["file"])

    def export(self, session: Any) -> dict[str, Any]:
        """Write ``model.onnx`` from the version of ``inputs.weights`` and check it with ONNX Runtime.

        Args:
            session: the protocol session.

        Returns:
            ``{file, bytes, opset, size, check, check_reason, max_difference}``; ``check`` is ``passed``,
            ``failed`` or ``skipped``.
        """
        self.load_model()
        size = self.engine.size
        rng = np.random.default_rng(self.seed)
        example = rng.standard_normal((EXPORT_BATCH, 3, size, size)).astype(np.float32)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / "model.onnx"
        session.progress("export", 0, 2)
        expected = self.engine.export(target, example)
        session.progress("export", 1, 2)
        result: dict[str, Any] = {
            "file": target.name,
            "bytes": target.stat().st_size,
            "opset": _rfdetr.ONNX_OPSET,
            "size": size,
        }
        if isinstance(self.engine, FakeEngine):
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "fake engine"}
        if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "onnxruntime is not installed"}
        onnxruntime = importlib.import_module("onnxruntime")
        runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        exported = runtime.run(["scores", "boxes"], {"image": example})
        difference = max(
            float(np.max(np.abs(np.asarray(got) - want)))
            for got, want in zip(exported, expected, strict=True)
        )
        session.progress("export", 2, 2)
        return {
            **result,
            "check": "passed" if difference <= ONNX_TOLERANCE else "failed",
            "check_reason": "",
            "max_difference": difference,
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the version of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, predict_seconds}``.
        """
        started = time.monotonic()
        self.load_model()
        targets = list(self.inputs.get("predict") or [])
        found, skipped = self.find(targets, PHASE_PREDICT, session)
        predicted = self.write_boxes(BOXES_FILE, targets, found)
        return {
            "predicted": predicted,
            "skipped": skipped,
            "predict_seconds": round(time.monotonic() - started, 3),
        }

    def self_check(self, session: Any) -> dict[str, Any]:
        """Train one step on two random images with random weights, then predict them twice.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        if isinstance(self.engine, _rfdetr.RfDetrEngine):
            self.engine.random_weights = True
            self.engine.size = self.engine.check_size()
        self.engine.build(["a", "b"], pretrained=False)
        rng = np.random.default_rng(0)
        size = self.engine.size
        pixels = rng.standard_normal((2, 3, size, size)).astype(np.float32)
        targets = [
            (np.asarray([[0.5, 0.5, 0.4, 0.4]], np.float32), np.asarray([0], np.int64)),
            (np.asarray([[0.3, 0.6, 0.2, 0.3]], np.float32), np.asarray([1], np.int64)),
        ]
        loss = self.engine.train_step(pixels, targets)
        self.engine.end_epoch()
        first, again = self.engine.predict(pixels), self.engine.predict(pixels)
        checks = []
        if np.isfinite(loss):
            checks.append("loss")
        boxes = np.concatenate([item[0] for item in first]).reshape(-1, 4)
        scores = np.concatenate([item[2] for item in first])
        if bool(np.all((boxes >= -1e-6) & (boxes <= 1 + 1e-6))) and bool(
            np.all((scores >= 0) & (scores <= 1))
        ):
            checks.append("range")
        if all(np.allclose(one[2], two[2], atol=1e-5) for one, two in zip(first, again, strict=True)):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
