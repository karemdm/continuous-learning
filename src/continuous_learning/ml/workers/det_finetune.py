"""The worker of the DETR fine-tuning families (``det-finetune-rfdetr``, ``-dfine`` and ``-deimv2``).

A pretrained detector is fine-tuned on the boxes of a project.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.detector`` (the
architecture of the variant, its input size, preprocessing and the cached weights file the server downloaded
with the person's consent; the worker never downloads anything). The network is ``_rfdetr.RfDetrEngine`` or,
for the ``dfine`` component, ``_dfine.DFineEngine``, for ``deimv2``, ``_deimv2.DeimEngine``
(``_det_engine.ENGINES``);
``spec["test"]["fake"]`` (tests only) swaps it for ``_det_engine.FakeEngine``, a tiny NumPy detector with
the same contract, so the loop, the files and the protocol are tested without PyTorch. The box measures
(centre boxes, mAP50) are in ``_det_metrics``.

**fit** (``inputs.dataset``, ``inputs.validation_dataset``, ``inputs.validation``, ``inputs.predict``):

1. The training images (the dataset view: every box a person drew, corrected or confirmed; full replay) are
   decoded batch by batch as random views (``_det_augment``: ``augmentation`` and ``rotations``) and squashed
   to the input size; nothing is kept in memory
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
``boxes``), then runs it in ONNX Runtime, when installed, on a random batch and compares both outputs; a DETR
whose file took near-equal encoder proposals in another order is compared taking the same ones
(``_rfdetr.file_order``).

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
from typing import Any

import _checkpoint
import _common
import _det_augment
import _det_engine
import _det_metrics
import _embedding
import _memory
import _rfdetr
import numpy as np
from _common import ONNX_TOLERANCE
from PIL import Image

MODEL_JSON = "weights/model.json"
BOXES_FILE = "boxes.jsonl"
VALIDATION_FILE = "validation.boxes.jsonl"
PHASE_TRAIN = "train"
PHASE_VALIDATE = "validate"
PHASE_PREDICT = "predict"
MIN_SCORE = 0.01  # boxes below this score are not written
SELF_CHECK_SIZE = (40, 56)
EXPORT_BATCH = 2
EFFECTIVE_BATCH = 16  # images per optimiser step on a large set, accumulating the batches
STEPS_PER_EPOCH = 4  # a small set still gets at least about this many optimiser steps an epoch
MIN_STEPS = 300  # optimiser steps a training makes at least: a new class head needs hundreds
ROW_EXAMPLES = 8  # training images the network reads to pick the pretrained class rows of each class


def largest_difference(exported: list[Any], expected: tuple[np.ndarray, ...]) -> float:
    """Give the largest absolute difference between the outputs of the file and those of the network.

    Args:
        exported: the outputs of ONNX Runtime.
        expected: the outputs of PyTorch, in the same order.

    Returns:
        The difference.
    """
    return max(
        float(np.max(np.abs(np.asarray(got) - want))) for got, want in zip(exported, expected, strict=True)
    )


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
        self.batches = _memory.Batches(self.batch_size, str(spec.get("device") or "cpu"))
        fake = bool((spec.get("test") or {}).get("fake"))
        self.engine: _det_engine.Engine = (
            _det_engine.FakeEngine(spec) if fake else _det_engine.engine_class(spec)(spec)
        )
        # the stand-in needs no minimum of steps; ``test.min_steps`` sets one to test the plan
        self.min_steps = int((spec.get("test") or {}).get("min_steps", 0 if fake else MIN_STEPS))

    def pixels(self, path: str) -> np.ndarray:
        """Decode an image into the input of the network.

        Args:
            path: the file.

        Returns:
            float32 ``(3, size, size)``.

        Raises:
            OSError: if the file cannot be read.
        """
        return self.prepare(_embedding.decode(path))

    def prepare(self, image: Image.Image) -> np.ndarray:
        """Squash a decoded image to the input of the network.

        Args:
            image: the RGB image.

        Returns:
            float32 ``(3, size, size)``.
        """
        engine = self.engine
        pixels: np.ndarray = _embedding.preprocess(
            image, engine.size, engine.mean, engine.std, engine.interpolation
        )
        return pixels

    def training_view(
        self, path: str, boxes: np.ndarray, labels: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode a training image as a random view (``_det_augment``) with its boxes moved along.

        An engine that cannot learn from moved images (the stand-in of the tests) gets the image as it is.

        Args:
            path: the file.
            boxes: relative ``x, y, w, h``.
            labels: the class number of each box.
            rng: the random generator of the epoch.

        Returns:
            The pixels, the kept boxes as relative ``cx, cy, w, h`` and their class numbers.

        Raises:
            OSError: if the file cannot be read.
        """
        image = _embedding.decode(path)
        if not self.engine.mirror:
            return self.prepare(image), _det_metrics.to_centres(boxes), labels
        image, moved, kept = _det_augment.augment_boxes(image, boxes, labels, rng, self.params)
        return self.prepare(image), _det_metrics.to_centres(moved), kept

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
        """Run one epoch over the training images, in a seeded order, each as a random view.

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
        losses: list[float] = []
        for rows in self.batches.of(order):
            if session.cancelled():
                break
            pixels, targets = [], []
            for row in rows:
                line, boxes, labels = samples[int(row)]
                try:
                    one, centres, kept = self.training_view(str(line["path"]), boxes, labels, rng)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    image_id = str(line["image_id"])
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    continue
                pixels.append(one)
                targets.append((centres, kept))
            if pixels:
                losses.extend(self.batches.train(self.engine, session, np.stack(pixels), targets))
            session.progress(PHASE_TRAIN, *self.batches.progress(epoch, epochs), "batches")
        self.engine.end_epoch()
        return losses

    def find(
        self, items: list[dict[str, Any]], phase: str, session: Any
    ) -> tuple[dict[str, _det_metrics.Found], list[str]]:
        """Predict images batch by batch.

        Args:
            items: ``[{id, path}]``.
            phase: the progress phase.
            session: the protocol session.

        Returns:
            Image id to its boxes, classes and scores, and the ids that could not be read.
        """
        found: dict[str, _det_metrics.Found] = {}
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
            session.progress(phase, min(len(items), start + self.batch_size), len(items), "images")
        return found, skipped

    def write_boxes(
        self, name: str, items: list[dict[str, Any]], found: dict[str, _det_metrics.Found]
    ) -> int:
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

    def validation_truth(self) -> tuple[list[dict[str, Any]], dict[str, _det_metrics.Target]]:
        """Read the validation boxes the core gave (none: the last epoch is kept).

        Returns:
            The validation images as ``[{id, path}]`` and image id to its boxes and class numbers.
        """
        given = self.inputs.get("validation_dataset")
        if not given or not Path(str(given)).is_file():
            return [], {}
        samples = self.samples(_common.read_lines(Path(str(given))))
        items = [{"id": str(line["image_id"]), "path": str(line["path"])} for line, _, _ in samples]
        return items, {str(line["image_id"]): (boxes, labels) for line, boxes, labels in samples}

    def row_examples(
        self, samples: list[tuple[dict[str, Any], np.ndarray, np.ndarray]]
    ) -> list[tuple[np.ndarray, _det_metrics.Target]]:
        """Read the first training images with boxes, for the network to pick the pretrained class rows.

        Args:
            samples: the training images and their boxes.

        Returns:
            Up to ``ROW_EXAMPLES`` pairs of the image ``(3, size, size)`` and its relative ``(cx, cy, w, h)``
            boxes with their class numbers; an image that cannot be read is skipped.
        """
        examples: list[tuple[np.ndarray, _det_metrics.Target]] = []
        for line, boxes, labels in samples:
            if len(examples) >= ROW_EXAMPLES:
                break
            if not len(boxes):
                continue
            try:
                pixels = self.pixels(str(line["path"]))
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            examples.append((pixels, (_det_metrics.to_centres(boxes), labels)))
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
        _memory.cap(self.batches.device)
        samples = self.samples(_common.read_lines(Path(str(self.inputs["dataset"]))))
        check_items, truth = self.validation_truth()
        asked = max(1, int(self.params.get("epochs", 1)))
        patience = int(self.params.get("patience", 0))
        epochs, floor = planned_epochs(asked, len(samples), self.batch_size, self.min_steps)
        self.engine.plan(accumulation(len(samples), self.batch_size), epochs)
        start = self.start_weights(session)
        examples = self.row_examples(samples) if start is None else []
        self.engine.build(self.classes, pretrained=True, start=start, examples=examples)
        resumable = _checkpoint.Resumable(
            self.out_dir, engine=self.engine, batches=self.batches, inputs=self.inputs
        )
        saved = resumable.restore(session)
        history: list[dict[str, Any]] = list(saved["history"])
        best: tuple[float, int, Any] | None = saved["best"]
        session.log(f"{len(samples)} training images, {len(check_items)} validation images, {epochs} epochs")
        _common.tell_extended(session, asked, epochs, self.min_steps)
        for epoch in range(epochs + 1 if saved["over"] else saved["epoch"] + 1, epochs + 1):
            if session.cancelled():
                break
            epoch_start = time.monotonic()
            losses = self.train_epoch(samples, epoch, epochs, session)
            if session.cancelled():
                break
            found, _ = self.find(check_items, PHASE_VALIDATE, session)
            value = _det_metrics.map50(truth, found, len(self.classes)) if truth else 0.0
            metrics = {
                "loss": round(float(np.mean(losses)) if losses else 0.0, 5),
                "val_map50": round(value, 5),
                "seconds": round(time.monotonic() - epoch_start, 2),
            }
            history.append({"epoch": epoch, **metrics})
            session.epoch(epoch, epochs, metrics)
            if best is None or value > best[0] or not truth:
                best = (value, epoch, self.engine.state())
            stop = bool(patience and truth and epoch >= floor and epoch - best[1] >= patience)
            resumable.save(epoch, history, best, stop or epoch == epochs)  # the next start goes on from here
            if stop:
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
        resumable.clear()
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
            "train_seconds": round(trained - started + resumable.carried, 3),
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
        if isinstance(self.engine, _det_engine.FakeEngine):
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "fake engine"}
        if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "onnxruntime is not installed"}
        onnxruntime = importlib.import_module("onnxruntime")
        runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        exported = runtime.run(["scores", "boxes"], {"image": example})
        difference = largest_difference(exported, expected)
        reason = ""
        if difference > ONNX_TOLERANCE and hasattr(self.engine, "selected_outputs"):
            again = _rfdetr.file_order(self.engine, target, example)
            if again is not None:  # near-equal proposals taken in another order: compare with the same ones
                difference = largest_difference(exported, again[0])
                reason = _rfdetr.reorder_reason(again[1])
        session.progress("export", 2, 2)
        return {
            **result,
            "check": "passed" if difference <= ONNX_TOLERANCE else "failed",
            "check_reason": reason,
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
