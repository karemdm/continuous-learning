"""The worker of ``sem-finetune-unet``: a U-Net fine-tuned on the masks of a project (torch + smp).

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.dino`` (the
``timm`` encoder of the variant, its preprocessing and the cached weights file the server downloaded with the
person's consent; the worker never downloads anything). The network is ``_unet.UnetEngine``;
``spec["test"]["fake"]`` (tests only) swaps it for ``FakeEngine``, a tiny NumPy colour classifier with the
same contract, so the loop, the files and the protocol are tested without PyTorch.

Spec: ``params`` (``epochs``, ``batch_size``, ``learning_rate``, ``resolution``, ``tile_size``, ``patience``),
``inputs.classes``, ``inputs.dataset`` and ``inputs.validation_dataset`` (dataset views: masks as PNG paths,
polygons also read; every mask a person drew, corrected or confirmed: full replay), ``inputs.validation`` and
``inputs.predict`` (``[{id, path}]``), ``inputs.start_weights``, ``inputs.weights``, ``device``, ``threads``,
``seed``, ``out_dir``.

**Input.** With ``tile_size`` 0 every image is squashed to ``resolution`` pixels (a multiple of 32) and the
probabilities are on that grid, which the core stretches to the image. With ``tile_size`` above 0 the image
keeps its scale: a training sees random crops of ``tile_size`` pixels (padded when the image is smaller),
and a prediction slides the same window with an overlap and averages the planes, so the probabilities are on
the pixels of the image (its longest side is at most ``MAX_SIDE``).

**fit.** After every epoch the validation images are predicted and their mIoU and Dice (pixels, over the
classes that have pixels in the truth or the prediction) go in an ``epoch`` line; the weights of the best
epoch (highest mIoU) are kept, and the training stops after ``patience`` epochs without a better one. The
validation only picks the epoch; the measure is on the reference masks, apart. Then ``weights/model.json``
and the weights, ``validation.regions/`` and ``regions/``. With ``inputs.start_weights`` and the same classes
the training starts from that version (a warm start); otherwise a ``warm_start_skipped`` warning says why.

**predict** loads ``inputs.weights`` and writes ``regions/``. **export** writes ``model.onnx`` (input
``image`` ``(N, 3, size, size)``, output ``probs`` ``(N, classes + 1, size, size)``, plane 0 the background),
checks it in ONNX Runtime when installed and says the side and, in tile mode, how the windows slide.

Each ``regions/<image id>.npz`` has ``classes`` and float16 ``probs`` ``(C, h, w)`` (the background plane is
left out). An unreadable image gives a ``bad_image`` warning and no file; the cancel is checked between
images.
Progress phases: ``train``, ``validate``, ``predict``.
"""

import importlib
import importlib.util
import json
import time
from pathlib import Path
from typing import Any, Protocol

import _checkpoint
import _common
import _embedding
import _mask_view
import _memory
import _unet
import numpy as np
from _common import ONNX_TOLERANCE
from PIL import Image

MODEL_JSON = "weights/model.json"
REGIONS = "regions"
VALIDATION = "validation.regions"
PHASE_TRAIN = "train"
PHASE_VALIDATE = "validate"
PHASE_PREDICT = "predict"
FAKE_SIZE = 32
MAX_SIDE = 4096  # the longest side of an image read in tile mode
OVERLAP = 4  # tiles slide by this many parts of the side minus one
EXPORT_BATCH = 2
MIN_STEPS = 60  # optimiser steps a training makes at least: a small project still gets a real fit


def planned_epochs(asked: int, images: int, batch_size: int, min_steps: int) -> tuple[int, int]:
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
    steps = max(1, -(-images // batch_size))
    floor = -(-min_steps // steps)
    return max(asked, floor), floor


def overlap_scores(
    truth: np.ndarray, found: np.ndarray, count: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Count, per class, the pixels in both maps, in the truth and in the prediction.

    Args:
        truth: int ``(h, w)`` labels, 0 the background.
        found: int ``(h, w)`` labels.
        count: the planes (classes plus the background).

    Returns:
        ``(inter, truth_pixels, found_pixels)`` int64 ``(count,)``.
    """
    inter = np.zeros(count, np.int64)
    for label in range(count):
        inter[label] = int(np.sum((truth == label) & (found == label)))
    return (
        inter,
        np.bincount(truth.ravel(), minlength=count).astype(np.int64),
        np.bincount(found.ravel(), minlength=count).astype(np.int64),
    )


def miou_dice(inter: np.ndarray, truth: np.ndarray, found: np.ndarray) -> tuple[float, float]:
    """Give the mean IoU and Dice of the classes (the background, label 0, is left out).

    Args:
        inter: the pixels in both, per label.
        truth: the pixels of the truth, per label.
        found: the pixels of the prediction, per label.

    Returns:
        ``(mIoU, Dice)`` over the classes that have pixels in the truth or the prediction; 0 for none.
    """
    union = truth + found - inter
    present = union[1:] > 0
    if not present.any():
        return 0.0, 0.0
    iou = inter[1:][present] / union[1:][present]
    dice = 2 * inter[1:][present] / (truth[1:][present] + found[1:][present])
    return float(iou.mean()), float(dice.mean())


class Engine(Protocol):
    """What the loop needs from a network (``_unet.UnetEngine`` or ``FakeEngine``)."""

    size: int
    mirror: bool
    mean: list[float]
    std: list[float]
    interpolation: str

    def plan(self, epochs: int) -> None:
        """Set the epochs of the schedule, before ``build``."""

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Build the network for the classes (from ``start`` on a warm start)."""

    def train_step(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        """Learn from one batch and give its loss."""

    def end_epoch(self) -> None:
        """Close an epoch."""

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        """Give the class probabilities (with the background plane first) of each image of a batch."""

    def state(self) -> Any:
        """Copy the weights."""

    def load_state(self, state: Any) -> None:
        """Put back the weights ``state`` copied."""

    def save(self, folder: Path) -> str:
        """Write the weights in the folder and give the file name."""

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights."""

    def export(self, target: Path, example: np.ndarray) -> np.ndarray:
        """Write the ONNX file and give what the network answers to the example."""

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries."""


class FakeEngine:
    """A tiny colour classifier with the contract of the network: the mean colour of each label.

    Args:
        spec: the spec of the job (``params.resolution``).
    """

    mirror = False
    mean = [0.0, 0.0, 0.0]
    std = [1.0, 1.0, 1.0]
    interpolation = "bilinear"

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.size = FAKE_SIZE if not params.get("resolution") else _unet.snap(int(params["resolution"]))
        self.size = int(params.get("tile_size") or 0) or self.size
        self.colours = np.zeros((1, 3), np.float32)
        self.sums = np.zeros((1, 3), np.float64)
        self.counts = np.zeros(1, np.float64)

    def plan(self, epochs: int) -> None:
        """Nothing to schedule.

        Args:
            epochs: the epochs (unused).
        """

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Start the means at zero, or from the means of an earlier version.

        Args:
            classes: the class ids.
            pretrained: unused.
            start: the ``.npz`` of an earlier version.
        """
        count = len(classes) + 1
        self.colours = np.zeros((count, 3), np.float32)
        self.sums = np.zeros((count, 3), np.float64)
        self.counts = np.zeros(count, np.float64)
        if start is not None:
            with np.load(start) as stored:
                self.colours = stored["colours"].astype(np.float32)

    def train_step(self, pixels: np.ndarray, masks: np.ndarray) -> float:
        """Add the colours of the batch to the means of their labels.

        Args:
            pixels: float32 ``(N, 3, s, s)``.
            masks: int ``(N, s, s)``.

        Returns:
            The mean distance of a pixel to the mean of its label.
        """
        flat = pixels.transpose(0, 2, 3, 1).reshape(-1, 3)
        labels = masks.reshape(-1)
        for label in range(len(self.counts)):
            chosen = flat[labels == label]
            if len(chosen):
                self.sums[label] += chosen.sum(axis=0)
                self.counts[label] += len(chosen)
        seen = self.counts > 0
        self.colours[seen] = (self.sums[seen] / self.counts[seen, None]).astype(np.float32)
        return float(np.linalg.norm(flat - self.colours[labels], axis=1).mean())

    def end_epoch(self) -> None:
        """Nothing to close."""

    def predict(self, pixels: np.ndarray) -> np.ndarray:
        """Give a softmax over the distance to each mean colour.

        Args:
            pixels: float32 ``(N, 3, s, s)``.

        Returns:
            float32 ``(N, labels, s, s)``.
        """
        distance = np.linalg.norm(pixels[:, None] - self.colours[None, :, :, None, None], axis=2)
        scaled = np.exp(-8.0 * (distance - distance.min(axis=1, keepdims=True)))
        probs: np.ndarray = (scaled / scaled.sum(axis=1, keepdims=True)).astype(np.float32)
        return probs

    def state(self) -> np.ndarray:
        """Copy the means.

        Returns:
            float32 ``(labels, 3)``.
        """
        return self.colours.copy()

    def load_state(self, state: np.ndarray) -> None:
        """Put back means.

        Args:
            state: what ``state`` returned.
        """
        self.colours = state.copy()

    def save(self, folder: Path) -> str:
        """Write the means.

        Args:
            folder: the folder of the artefact.

        Returns:
            The file name.
        """
        np.savez(folder / "model.npz", colours=self.colours)
        return "model.npz"

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Read the means of a version.

        Args:
            folder: the folder of the artefact.
            classes: the classes of the version.
            file: the file name.
        """
        self.build(classes, pretrained=False, start=folder / file)

    def export(self, target: Path, example: np.ndarray) -> np.ndarray:
        """Write a placeholder file and give what the stand-in answers.

        Args:
            target: the file.
            example: float32 ``(N, 3, s, s)``.

        Returns:
            The probabilities of the example.
        """
        target.write_bytes(b"fake-onnx")
        return self.predict(example)

    def versions(self) -> dict[str, str]:
        """Give no library versions.

        Returns:
            An empty dict.
        """
        return {}


class Family:
    """The worker of ``sem-finetune-unet``.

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
        self.tile = int(params.get("tile_size") or 0)
        fake = bool((spec.get("test") or {}).get("fake"))
        self.engine: Engine = FakeEngine(spec) if fake else _unet.UnetEngine(spec)
        self.min_steps = int((spec.get("test") or {}).get("min_steps", 0 if fake else MIN_STEPS))

    def normalise(self, image: Image.Image) -> np.ndarray:
        """Turn an RGB image of any size into float32 ``(3, h, w)`` with the mean and std of the encoder.

        Args:
            image: the decoded image.

        Returns:
            The pixels, channels first.
        """
        engine = self.engine
        pixels = np.asarray(image, dtype=np.float32) / np.float32(255.0)
        scaled = (pixels - np.asarray(engine.mean, np.float32)) / np.asarray(engine.std, np.float32)
        result: np.ndarray = np.ascontiguousarray(scaled.transpose(2, 0, 1), dtype=np.float32)
        return result

    def sample(self, line: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
        """Read one training image and its labels, mirrored at random, as one input of the network.

        Args:
            line: a line of the dataset view.
            rng: the random generator of the epoch.

        Returns:
            ``(pixels float32 (3, size, size), labels int64 (size, size))``.

        Raises:
            OSError: if the image or a mask cannot be read.
        """
        image = _embedding.decode(str(line["path"]))
        labels = Image.fromarray(_mask_view.class_map(line, self.classes, image.size))
        size = self.engine.size
        if self.tile:
            image, labels = self.crop(image, labels, size, rng)
        else:
            image = image.resize((size, size), Image.Resampling.BILINEAR)
            labels = labels.resize((size, size), Image.Resampling.NEAREST)
        if self.engine.mirror and rng.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            labels = labels.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        return self.normalise(image), np.asarray(labels, dtype=np.int64)

    def crop(
        self, image: Image.Image, labels: Image.Image, size: int, rng: np.random.Generator
    ) -> tuple[Image.Image, Image.Image]:
        """Cut a random window of ``size`` pixels at the scale of the image, padding a smaller one.

        Args:
            image: the RGB image.
            labels: its labels.
            size: the side of the window.
            rng: the random generator.

        Returns:
            The window of the image (padded with the mean colour) and of the labels (padded with 0).
        """
        width, height = image.size
        left = int(rng.integers(0, max(1, width - size + 1)))
        top = int(rng.integers(0, max(1, height - size + 1)))
        box = (left, top, left + size, top + size)
        mean = tuple(int(round(value * 255)) for value in self.engine.mean)
        window = Image.new("RGB", (size, size), mean)
        window.paste(image.crop(box), (0, 0))
        flat = Image.new("L", (size, size), 0)
        flat.paste(labels.crop(box), (0, 0))
        return window, flat

    def train_epoch(self, lines: list[dict[str, Any]], epoch: int, epochs: int, session: Any) -> list[float]:
        """Run one epoch over the training images, in a seeded order.

        Args:
            lines: the training images (the dataset view).
            epoch: the epoch, from 1.
            epochs: how many at most.
            session: the protocol session.

        Returns:
            The loss of every batch (empty after a cancel before the first one).
        """
        rng = np.random.default_rng(self.seed + epoch)
        order = rng.permutation(len(lines))
        losses: list[float] = []
        for rows in self.batches.of(order):
            if session.cancelled():
                break
            pixels, masks = [], []
            for row in rows:
                line = lines[int(row)]
                try:
                    one, labels = self.sample(line, rng)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    image_id = str(line["image_id"])
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    continue
                pixels.append(one)
                masks.append(labels)
            if pixels:
                losses.extend(self.batches.train(self.engine, session, np.stack(pixels), np.stack(masks)))
            session.progress(PHASE_TRAIN, *self.batches.progress(epoch, epochs))
        self.engine.end_epoch()
        return losses

    def probs_of(self, image: Image.Image) -> np.ndarray:
        """Give the probabilities of one image, the background plane first.

        Args:
            image: the decoded RGB image.

        Returns:
            float32 ``(classes + 1, h, w)``: on the grid of the input (squash) or on the pixels (tile mode).
        """
        size = self.engine.size
        if not self.tile:
            squashed = self.normalise(image.resize((size, size), Image.Resampling.BILINEAR))
            return np.asarray(self.engine.predict(squashed[None])[0], dtype=np.float32)
        if max(image.size) > MAX_SIDE:
            ratio = MAX_SIDE / max(image.size)
            image = image.resize(
                (max(1, round(image.width * ratio)), max(1, round(image.height * ratio))),
                Image.Resampling.BILINEAR,
            )
        return self.slide(self.normalise(image))

    def slide(self, pixels: np.ndarray) -> np.ndarray:
        """Predict a large image with overlapping windows and average them.

        Args:
            pixels: float32 ``(3, h, w)``, normalised.

        Returns:
            float32 ``(classes + 1, h, w)``.
        """
        size = self.engine.size
        height, width = pixels.shape[1:]
        padded = np.zeros((3, max(height, size), max(width, size)), np.float32)
        padded[:, :height, :width] = pixels
        step = max(1, size - size // OVERLAP)
        tops = sorted({*range(0, padded.shape[1] - size + 1, step), padded.shape[1] - size})
        lefts = sorted({*range(0, padded.shape[2] - size + 1, step), padded.shape[2] - size})
        total = np.zeros((len(self.classes) + 1, *padded.shape[1:]), np.float32)
        weight = np.zeros(padded.shape[1:], np.float32)
        for top in tops:
            for left in lefts:
                window = padded[None, :, top : top + size, left : left + size]
                total[:, top : top + size, left : left + size] += self.engine.predict(window)[0]
                weight[top : top + size, left : left + size] += 1
        average: np.ndarray = (total / weight)[:, :height, :width]
        return average

    def find(
        self, items: list[dict[str, Any]], phase: str, session: Any
    ) -> tuple[dict[str, np.ndarray], list[str]]:
        """Predict images one at a time.

        Args:
            items: ``[{id, path}]``.
            phase: the progress phase.
            session: the protocol session.

        Returns:
            Image id to its probabilities ``(classes + 1, h, w)``, and the ids that could not be read.
        """
        found: dict[str, np.ndarray] = {}
        skipped: list[str] = []
        for number, item in enumerate(items):
            if session.cancelled():
                break
            image_id = str(item["id"])
            try:
                found[image_id] = self.probs_of(_embedding.decode(str(item["path"])))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                skipped.append(image_id)
            session.progress(phase, number + 1, len(items))
        return found, skipped

    def write_regions(self, name: str, items: list[dict[str, Any]], found: dict[str, np.ndarray]) -> int:
        """Write one ``<id>.npz`` per image that was predicted.

        Args:
            name: the folder in the output folder.
            items: the images asked for.
            found: their probabilities.

        Returns:
            How many files were written.
        """
        target = self.out_dir / name
        _common.kept_outputs(target, found)  # a file an earlier attempt left for another image goes
        written = 0
        for item in items:
            image_id = str(item["id"])
            if image_id not in found:
                continue
            probs = np.clip(found[image_id][1:], 0.0, 1.0).astype(np.float16)
            _common.save_npz(
                target / f"{image_id}.npz", classes=np.array(self.classes, dtype="U32"), probs=probs
            )
            written += 1
        return written

    def validation_score(self, lines: list[dict[str, Any]], session: Any) -> tuple[float, float]:
        """Predict the validation images and give their mIoU and Dice, over all their pixels.

        Args:
            lines: the validation view.
            session: the protocol session.

        Returns:
            ``(mIoU, Dice)``; ``(0, 0)`` without images.
        """
        count = len(self.classes) + 1
        inter, truth, found = (np.zeros(count, np.int64) for _ in range(3))
        items = [{"id": str(line["image_id"]), "path": str(line["path"])} for line in lines]
        probs, _ = self.find(items, PHASE_VALIDATE, session)
        for line in lines:
            plane = probs.get(str(line["image_id"]))
            if plane is None:
                continue
            labels = Image.fromarray(
                _mask_view.class_map(line, self.classes, _embedding.decode(str(line["path"])).size)
            )
            height, width = plane.shape[1:]
            truth_map = np.asarray(labels.resize((width, height), Image.Resampling.NEAREST), dtype=np.int64)
            counted = overlap_scores(truth_map, plane.argmax(axis=0), count)
            inter, truth, found = inter + counted[0], truth + counted[1], found + counted[2]
        return miou_dice(inter, truth, found)

    def validation_lines(self) -> list[dict[str, Any]]:
        """Read the validation view the core gave (none: the last epoch is kept).

        Returns:
            Its lines.
        """
        given = self.inputs.get("validation_dataset")
        if not given or not Path(str(given)).is_file():
            return []
        lines: list[dict[str, Any]] = _common.read_lines(Path(str(given)))
        return lines

    def fit(self, session: Any) -> dict[str, Any]:
        """Fine-tune, keep the best epoch on the validation images, write the weights and the predictions.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, epochs_run, best_epoch, history, validation, predicted, skipped,
            train_seconds, predict_seconds, versions}``; ``trained`` is false when the job was cancelled.
        """
        started = time.monotonic()
        _memory.cap(self.batches.device)
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        check = self.validation_lines()
        objects = sum(
            1
            for line in lines
            for item in line.get("objects") or []
            if str(item.get("class")) in self.classes
        )
        asked = max(1, int(self.params.get("epochs", 1)))
        patience = int(self.params.get("patience", 0))
        epochs, floor = planned_epochs(asked, len(lines), self.batch_size, self.min_steps)
        self.engine.plan(epochs)
        start = self.start_weights(session)
        self.engine.build(self.classes, pretrained=True, start=start)
        resumable = _checkpoint.Resumable(
            self.out_dir, engine=self.engine, batches=self.batches, inputs=self.inputs
        )
        saved = resumable.restore(session)
        history: list[dict[str, Any]] = list(saved["history"])
        best: tuple[float, int, Any] | None = saved["best"]
        session.log(f"{len(lines)} training images, {len(check)} validation images, {epochs} epochs")
        if epochs > asked:
            session.log(f"{asked} epochs asked, {epochs} run: at least {self.min_steps} optimiser steps")
        for epoch in range(epochs + 1 if saved["over"] else saved["epoch"] + 1, epochs + 1):
            if session.cancelled():
                break
            epoch_start = time.monotonic()
            losses = self.train_epoch(lines, epoch, epochs, session)
            if session.cancelled():
                break
            miou, dice = self.validation_score(check, session) if check else (0.0, 0.0)
            metrics = {
                "loss": round(float(np.mean(losses)) if losses else 0.0, 5),
                "val_miou": round(miou, 5),
                "val_dice": round(dice, 5),
                "seconds": round(time.monotonic() - epoch_start, 2),
            }
            history.append({"epoch": epoch, **metrics})
            session.epoch(epoch, epochs, metrics)
            if best is None or miou > best[0] or not check:
                best = (miou, epoch, self.engine.state())
            stop = bool(patience and check and epoch >= floor and epoch - best[1] >= patience)
            resumable.save(epoch, history, best, stop or epoch == epochs)  # the next start goes on from here
            if stop:
                session.log(f"early stop at epoch {epoch}: no better validation mIoU since epoch {best[1]}")
                break
        if best is None or session.cancelled():
            return {
                "trained": False,
                "objects": objects,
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
        self.write_regions(VALIDATION, validation_items, checked)
        targets = list(self.inputs.get("predict") or [])
        found, missed = self.find(targets, PHASE_PREDICT, session)
        predicted = self.write_regions(REGIONS, targets, found)
        return {
            "trained": not session.cancelled(),
            "objects": objects,
            "epochs_run": len(history),
            "best_epoch": best[1],
            "history": history,
            "validation": {"miou": round(best[0], 5), "n": len(check)},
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
        description = {"classes": self.classes, "size": self.engine.size, "tile": self.tile, "file": file}
        target.write_text(json.dumps(description, indent=2), encoding="utf-8")

    def load_model(self) -> None:
        """Load the version named by ``inputs.weights`` (either file of the artefact)."""
        folder = Path(str(self.inputs["weights"])).parent
        description = json.loads((folder / Path(MODEL_JSON).name).read_text(encoding="utf-8"))
        self.classes = [str(name) for name in description["classes"]]
        self.engine.size = int(description["size"])
        self.tile = int(description.get("tile", 0))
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
            ``{file, bytes, opset, size, tiles, check, check_reason, max_difference}``; ``tiles`` is None,
            or in tile mode the ``step`` of the windows and the ``max_side`` of an image (as ``slide`` and
            ``probs_of``); ``check`` is ``passed``, ``failed`` or ``skipped``.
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
            "opset": _unet.ONNX_OPSET,
            "size": size,
            "tiles": {"step": max(1, size - size // OVERLAP), "max_side": MAX_SIDE} if self.tile else None,
        }
        if isinstance(self.engine, FakeEngine):
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "fake engine"}
        if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "onnxruntime is not installed"}
        onnxruntime = importlib.import_module("onnxruntime")
        runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        exported = runtime.run(["probs"], {"image": example})[0]
        difference = float(np.max(np.abs(np.asarray(exported) - expected)))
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
        predicted = self.write_regions(REGIONS, targets, found)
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
        if isinstance(self.engine, _unet.UnetEngine):
            self.engine.random_weights = True
            self.engine.size = self.engine.check_size()
        self.engine.build(["a", "b"], pretrained=False)
        rng = np.random.default_rng(0)
        size = self.engine.size
        pixels = rng.standard_normal((2, 3, size, size)).astype(np.float32)
        masks = rng.integers(0, 3, (2, size, size)).astype(np.int64)
        loss = self.engine.train_step(pixels, masks)
        self.engine.end_epoch()
        first, again = self.engine.predict(pixels), self.engine.predict(pixels)
        checks = []
        if np.isfinite(loss):
            checks.append("loss")
        if first.shape == (2, 3, size, size) and np.allclose(first.sum(axis=1), 1.0, atol=1e-4):
            checks.append("range")
        if np.allclose(first, again, atol=1e-5):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
