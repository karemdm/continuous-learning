"""The worker of ``ins-finetune-rfdetr``: RF-DETR instance segmentation fine-tuned on the masks of a project.

It follows ``det_finetune.py`` (the same fit loop, plan, warm start, weights files and ``epoch`` lines) with
masks instead of boxes. ``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds
``component.detector`` (the architecture of the variant, its input size, preprocessing and the cached weights
file the server downloaded with the person's consent; the worker never downloads anything). The network is
``_rfdetr_seg.RfDetrSegEngine``; ``spec["test"]["fake"]`` (tests only) swaps it for ``FakeEngine``, a tiny
NumPy stand-in with the same contract, so the loop, the files and the protocol are tested without PyTorch.

Spec: ``params`` (``epochs``, ``batch_size``, ``learning_rate``, ``freeze_backbone``, ``resolution``,
``patience``), ``inputs.classes``, ``inputs.dataset`` and ``inputs.validation_dataset`` (dataset views, the
polygons already rasterised: every mask a person drew, corrected or confirmed, one object each),
``inputs.validation`` and ``inputs.predict`` (``[{id, path}]``), ``inputs.start_weights``, ``inputs.weights``,
``device``, ``threads``, ``seed``, ``out_dir``.

**fit.** The images are squashed to the input size (as random views, ``_det_augment``) and each object goes in
with its mask on the grid of the mask logits and the box that surrounds it. After every epoch the validation
images are predicted and their mask mAP50 (mask IoU 0.5, on that grid, every class with an object) goes in an
``epoch`` line; the weights of the best epoch are kept, and the training stops after ``patience`` epochs
without a better one. The validation only picks the epoch; the measure is on the reference masks, apart. Then
``weights/model.json`` and the weights, ``validation.instances/`` and ``instances/``.

**predict** loads ``inputs.weights`` and writes ``instances/``. **export** (``_ins_export.export_rfdetr``)
writes ``model.onnx`` with the scores, boxes and mask logits of every query, checked against PyTorch in ONNX
Runtime.

Each ``instances/<image id>.npz`` is the file of the ``instance_masks`` output
(``_instances.write_instances``):
the masks stretched to the image, their classes and scores. An unreadable image gives a ``bad_image`` warning
and no file; the cancel is checked between batches. Progress phases: ``train``, ``validate``, ``predict``.
"""

import time
from pathlib import Path
from typing import Any

import _checkpoint
import _common
import _det_augment
import _det_metrics
import _embedding
import _ins_export
import _instances
import _mask_view
import _memory
import _rfdetr_seg
import det_finetune
import numpy as np
from PIL import Image

INSTANCES = "instances"
VALIDATION = "validation.instances"
MIN_SCORE = 0.01  # objects below this score are not written
MATCH_IOU = 0.5  # the mask IoU of a true object in the validation mAP50
FAKE_GRID = 16  # side of the mask logits of the stand-in
FAKE_LOGIT = 8.0
SELF_CHECK_CLASSES = ["a", "b"]
Sample = tuple[dict[str, Any], list[dict[str, Any]]]
Truth = tuple[np.ndarray, np.ndarray]  # masks (n, grid, grid) and class numbers (n,)
Found = tuple[np.ndarray, np.ndarray, np.ndarray]  # class numbers, scores, mask logits (n, grid, grid)


def surround(masks: np.ndarray) -> np.ndarray:
    """Give the relative ``cx, cy, w, h`` box around each mask.

    Args:
        masks: booleans ``(n, height, width)``, each with at least one pixel.

    Returns:
        float32 ``(n, 4)``.
    """
    boxes = np.zeros((len(masks), 4), np.float32)
    for row, mask in enumerate(masks):
        rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        height, width = mask.shape
        top, bottom, left, right = rows[0], rows[-1] + 1, columns[0], columns[-1] + 1
        boxes[row] = [
            (left + right) / 2 / width,
            (top + bottom) / 2 / height,
            (right - left) / width,
            (bottom - top) / height,
        ]
    return boxes


def mask_map50(truth: dict[str, Truth], found: dict[str, Found], classes: int) -> float:
    """Give the mask mAP50 of predictions: the mean AP at mask IoU 0.5 of the classes with a true object.

    Args:
        truth: image id to its true masks and class numbers.
        found: image id to its predicted classes, scores and mask logits (on the same grid).
        classes: the number of classes.

    Returns:
        The mAP50, 0 when no class has a true object.
    """
    values = []
    for number in range(classes):
        hits: list[tuple[float, bool]] = []
        positives = 0
        for image_id, (masks, labels) in truth.items():
            true = masks[labels == number]
            positives += len(true)
            predicted_labels, scores, logits = found.get(
                image_id, (np.zeros(0), np.zeros(0), np.zeros((0, *masks.shape[1:])))
            )
            mine = np.flatnonzero(predicted_labels == number)
            taken = np.zeros(len(true), bool)
            for row in mine[np.argsort(-scores[mine], kind="stable")]:
                overlap = _instances.mask_iou((logits[row] > 0)[None], true)[0] if len(true) else np.zeros(0)
                best = int(np.argmax(overlap)) if len(overlap) else -1
                hit = best >= 0 and overlap[best] >= MATCH_IOU and not taken[best]
                if hit:
                    taken[best] = True
                hits.append((float(scores[row]), bool(hit)))
        if positives:
            values.append(_det_metrics.average_precision(hits, positives))
    return float(np.mean(values)) if values else 0.0


class FakeEngine:
    """A tiny NumPy stand-in for RF-DETR segmentation: one mask per class, the mean mask of that class.

    The score of a class is near 1 when the mean colour of an image is near the mean colour of the training
    images of that class. Training moves the means towards each batch, so the epochs, the best epoch and the
    files behave as with the network.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.size = FAKE_GRID
        self.mirror = False  # its masks are the mean of the class: a mirror would move them
        self.mean = [0.0, 0.0, 0.0]
        self.std = [1.0, 1.0, 1.0]
        self.interpolation = "bilinear"
        self.rate = 0.5
        self.masks = np.zeros((0, FAKE_GRID, FAKE_GRID), np.float32)
        self.colours = np.zeros((0, 3), np.float32)
        self.seen = np.zeros(0, np.float32)

    def grid(self) -> int:
        """Give the side of the grid of the mask logits.

        Returns:
            The side.
        """
        return FAKE_GRID

    def plan(self, accumulate: int, epochs: int) -> None:
        """Do nothing: the stand-in steps at every batch.

        Args:
            accumulate: the batches per optimiser step.
            epochs: the epochs of the schedule.
        """

    def build(
        self,
        classes: list[str],
        pretrained: bool,
        start: Path | None = None,
        examples: list[tuple[np.ndarray, Any]] | None = None,
    ) -> None:
        """Start with no knowledge of the classes, or with the means of an earlier version.

        Args:
            classes: the class ids.
            pretrained: ignored.
            start: the ``model.npz`` of an earlier version with the same classes (a warm start).
            examples: ignored.
        """
        count = len(classes)
        self.masks = np.zeros((count, FAKE_GRID, FAKE_GRID), np.float32)
        self.colours = np.full((count, 3), 0.5, np.float32)
        self.seen = np.zeros(count, np.float32)
        if start is not None:
            with np.load(start, allow_pickle=False) as stored:
                self.load_state({key: stored[key] for key in ("masks", "colours", "seen")})

    def train_step(
        self, pixels: np.ndarray, targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]]
    ) -> float:
        """Move the means of the classes of a batch towards it.

        Args:
            pixels: ``(N, 3, size, size)``.
            targets: per image, its boxes, class numbers and masks ``(n, grid, grid)``.

        Returns:
            The mean distance before the step.
        """
        losses = []
        for image, (_, classes, masks) in zip(pixels, targets, strict=True):
            colour = image.reshape(3, -1).mean(axis=1)
            for mask, number in zip(masks, classes, strict=True):
                losses.append(float(np.abs(self.masks[number] - mask).mean()))
                self.masks[number] += self.rate * (mask.astype(np.float32) - self.masks[number])
                self.colours[number] += self.rate * (colour - self.colours[number])
                self.seen[number] = 1.0
        return float(np.mean(losses)) if losses else 0.0

    def end_epoch(self) -> None:
        """Slow the learning down, like a schedule."""
        self.rate *= 0.8

    def predict(self, pixels: np.ndarray) -> list[Found]:
        """Give one mask per learnt class.

        Args:
            pixels: ``(N, 3, size, size)``.

        Returns:
            Per image: class numbers, scores and mask logits.
        """
        learnt = np.flatnonzero(self.seen > 0)
        found = []
        for image in pixels:
            colour = image.reshape(3, -1).mean(axis=1)
            distance = np.abs(self.colours[learnt] - colour).mean(axis=1)
            scores = np.exp(-4.0 * distance).astype(np.float32)
            logits = np.where(self.masks[learnt] > 0.5, FAKE_LOGIT, -FAKE_LOGIT).astype(np.float32)
            found.append((learnt.astype(np.int64), scores, logits))
        return found

    def state(self) -> dict[str, np.ndarray]:
        """Copy the means.

        Returns:
            The arrays.
        """
        return {"masks": self.masks.copy(), "colours": self.colours.copy(), "seen": self.seen.copy()}

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Put the means back.

        Args:
            state: a copy from ``state``.
        """
        self.masks, self.colours, self.seen = state["masks"], state["colours"], state["seen"]

    def save(self, folder: Path) -> str:
        """Write the means.

        Args:
            folder: the ``weights`` folder.

        Returns:
            The file name.
        """
        name = "model.npz"
        with (folder / name).open("wb") as handle:
            np.savez(handle, masks=self.masks, colours=self.colours, seen=self.seen)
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
            self.load_state({key: stored[key] for key in ("masks", "colours", "seen")})

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries.

        Returns:
            ``{numpy}``.
        """
        return {"numpy": np.__version__}


class Family(det_finetune.Family):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The worker of ``ins-finetune-rfdetr``.

    Args:
        spec: the content of ``spec.json``.
    """

    export = _ins_export.export_rfdetr

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        fake = bool((spec.get("test") or {}).get("fake"))
        self.engine = FakeEngine(spec) if fake else _rfdetr_seg.RfDetrSegEngine(spec)
        self.min_steps = int((spec.get("test") or {}).get("min_steps", 0 if fake else det_finetune.MIN_STEPS))

    def objects_of(self, line: dict[str, Any]) -> list[dict[str, Any]]:
        """Keep the masks and polygons of the job's classes of a line of a dataset view.

        Args:
            line: the line of an image.

        Returns:
            The objects of kind ``mask`` or ``polygon`` whose class is one of the job.
        """
        return [
            item
            for item in line.get("objects") or []
            if item.get("kind") in ("mask", "polygon") and str(item.get("class")) in self.classes
        ]

    def truth_of(
        self, line: dict[str, Any], view: _det_augment.View | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Paint the objects of an image on the grid of the mask logits.

        Args:
            line: the line of an image (``w``, ``h`` and ``objects``).
            view: the random view of the image the objects follow (``_det_augment``), or None.

        Returns:
            Booleans ``(n, grid, grid)`` and class numbers ``(n,)``; an object with no pixel on the grid, or
            mostly out of the crop of the view, is left out.
        """
        grid = self.engine.grid()
        size = (int(line["w"]), int(line["h"]))
        found = [(item, _mask_view.object_pixels(item, size)) for item in self.objects_of(line)]
        found = [(item, pixels) for item, pixels in found if pixels is not None]
        full = np.asarray([pixels for _, pixels in found], dtype=bool).reshape(-1, size[1], size[0])
        numbers = [self.classes.index(str(item["class"])) for item, _ in found]
        if view is not None:
            full, keep = _det_augment.apply_masks(full, view)
            numbers = [number for number, kept in zip(numbers, keep, strict=True) if kept]
        masks, labels = [], []
        for pixels, number in zip(full, numbers, strict=True):
            small = Image.fromarray(pixels.astype(np.uint8) * 255).resize((grid, grid), Image.Resampling.BOX)
            mask = np.asarray(small) >= 128
            if mask.any():
                masks.append(mask)
                labels.append(number)
        return np.asarray(masks, dtype=bool).reshape(-1, grid, grid), np.asarray(labels, np.int64)

    def training_view(
        self, line: dict[str, Any], rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Decode a training image as a random view (``_det_augment``) with its objects moved along.

        An engine that cannot learn from moved images (the stand-in of the tests) gets the image as it is.

        Args:
            line: the line of the image.
            rng: the random generator of the epoch.

        Returns:
            The pixels, the masks on the grid and their class numbers.

        Raises:
            OSError: if the image or a mask cannot be read.
        """
        image = _embedding.decode(str(line["path"]))
        if not self.engine.mirror:
            return self.prepare(image), *self.truth_of(line)
        view = _det_augment.draw(rng, _det_augment.level_of(self.params), bool(self.params.get("rotations")))
        masks, labels = self.truth_of(line, view)
        if not len(labels):
            view = _det_augment.uncropped(view)
            masks, labels = self.truth_of(line, view)
        return self.prepare(_det_augment.apply_image(image, view)), masks, labels

    def samples(self, lines: list[dict[str, Any]]) -> list[Sample]:
        """Pair each line of a dataset view with its objects of the job's classes.

        Args:
            lines: the view.

        Returns:
            ``(line, objects)`` per image.
        """
        return [(line, self.objects_of(line)) for line in lines]

    def train_epoch(self, samples: list[Sample], epoch: int, epochs: int, session: Any) -> list[float]:
        """Run one epoch over the training images, in a seeded order, each as a random view.

        Args:
            samples: the training images and their objects.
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
            pixels: list[np.ndarray] = []
            targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
            for row in rows:
                line, _ = samples[int(row)]
                try:
                    one, masks, labels = self.training_view(line, rng)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    image_id = str(line["image_id"])
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    continue
                pixels.append(one)
                targets.append((surround(masks), labels, masks))
            if pixels:
                losses.extend(self.batches.train(self.engine, session, np.stack(pixels), targets))
            session.progress(det_finetune.PHASE_TRAIN, *self.batches.progress(epoch, epochs))
        self.engine.end_epoch()
        return losses

    def find_objects(
        self, items: list[dict[str, Any]], phase: str, session: Any
    ) -> tuple[dict[str, Found], dict[str, tuple[int, int]], list[str]]:
        """Predict images batch by batch.

        Args:
            items: ``[{id, path}]``.
            phase: the progress phase.
            session: the protocol session.

        Returns:
            Image id to its classes, scores and mask logits; image id to its width and height; the ids that
            could not be read.
        """
        found: dict[str, Found] = {}
        sizes: dict[str, tuple[int, int]] = {}
        skipped: list[str] = []
        for start in range(0, len(items), self.batch_size):
            if session.cancelled():
                break
            ids, pixels = [], []
            for item in items[start : start + self.batch_size]:
                image_id = str(item["id"])
                try:
                    pixels.append(self.pixels(str(item["path"])))
                    sizes[image_id] = _embedding.decode(str(item["path"])).size
                    ids.append(image_id)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    skipped.append(image_id)
            if pixels:
                found.update(zip(ids, self.engine.predict(np.stack(pixels)), strict=True))
            session.progress(phase, min(len(items), start + self.batch_size), len(items))
        return found, sizes, skipped

    def write_files(
        self,
        folder: str,
        items: list[dict[str, Any]],
        found: dict[str, Found],
        sizes: dict[str, tuple[int, int]],
    ) -> int:
        """Write the ``instances/<image id>.npz`` file of each predicted image.

        Args:
            folder: the folder in the output folder.
            items: the images asked for.
            found: their predictions.
            sizes: their width and height.

        Returns:
            How many files were written.
        """
        target = self.out_dir / folder
        _common.kept_outputs(target, found)  # a file an earlier attempt left for another image goes
        written = 0
        for item in items:
            image_id = str(item["id"])
            if image_id not in found:
                continue
            width, height = sizes[image_id]
            labels, scores, logits = found[image_id]
            objects: _instances.Found = []
            for row in range(len(labels)):
                if scores[row] < MIN_SCORE:
                    continue
                stretched = Image.fromarray(logits[row].astype(np.float32), mode="F").resize(
                    (width, height), Image.Resampling.BILINEAR
                )
                mask = np.asarray(stretched) > 0
                if mask.any():
                    objects.append((self.classes[int(labels[row])], mask, round(float(scores[row]), 6)))
            _instances.write_instances(target / f"{image_id}.npz", (width, height), objects)
            written += 1
        return written

    def validation_masks(self) -> tuple[list[dict[str, Any]], dict[str, Truth]]:
        """Read the validation masks the core gave (none: the last epoch is kept).

        Returns:
            The validation images as ``[{id, path}]`` and image id to its masks and class numbers.
        """
        given = self.inputs.get("validation_dataset")
        if not given or not Path(str(given)).is_file():
            return [], {}
        lines = _common.read_lines(Path(str(given)))
        items = [{"id": str(line["image_id"]), "path": str(line["path"])} for line in lines]
        return items, {str(line["image_id"]): self.truth_of(line) for line in lines}

    def row_examples(self, samples: list[Sample]) -> list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]]:
        """Read the first training images with objects, for the network to pick the pretrained class rows.

        Args:
            samples: the training images and their objects.

        Returns:
            Up to ``ROW_EXAMPLES`` pairs of the image ``(3, size, size)`` and its relative ``(cx, cy, w, h)``
            boxes with their class numbers; an image that cannot be read is skipped.
        """
        examples: list[tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]] = []
        for line, _ in samples:
            if len(examples) >= det_finetune.ROW_EXAMPLES:
                break
            try:
                masks, labels = self.truth_of(line)
                if not len(labels):
                    continue
                pixels = self.pixels(str(line["path"]))
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            examples.append((pixels, (surround(masks), labels)))
        return examples

    def fit(self, session: Any) -> dict[str, Any]:
        """Fine-tune, keep the best epoch on the validation masks, write the weights and the predictions.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, epochs_run, best_epoch, history, validation, predicted, skipped,
            train_seconds, predict_seconds, versions}``; ``trained`` is false when the job was cancelled.
        """
        started = time.monotonic()
        _memory.cap(self.batches.device)
        samples = self.samples(_common.read_lines(Path(str(self.inputs["dataset"]))))
        check_items, truth = self.validation_masks()
        asked = max(1, int(self.params.get("epochs", 1)))
        patience = int(self.params.get("patience", 0))
        epochs, floor = det_finetune.planned_epochs(asked, len(samples), self.batch_size, self.min_steps)
        self.engine.plan(det_finetune.accumulation(len(samples), self.batch_size), epochs)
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
            found, _, _ = self.find_objects(check_items, det_finetune.PHASE_VALIDATE, session)
            value = mask_map50(truth, found, len(self.classes)) if truth else 0.0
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
        checked, check_sizes, skipped = self.find_objects(
            validation_items, det_finetune.PHASE_VALIDATE, session
        )
        self.write_files(VALIDATION, validation_items, checked, check_sizes)
        targets = list(self.inputs.get("predict") or [])
        found, sizes, missed = self.find_objects(targets, det_finetune.PHASE_PREDICT, session)
        predicted = self.write_files(INSTANCES, targets, found, sizes)
        return {
            "trained": not session.cancelled(),
            "objects": sum(len(objects) for _, objects in samples),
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
        found, sizes, skipped = self.find_objects(targets, det_finetune.PHASE_PREDICT, session)
        predicted = self.write_files(INSTANCES, targets, found, sizes)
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
        if isinstance(self.engine, _rfdetr_seg.RfDetrSegEngine):
            self.engine.random_weights = True
            self.engine.size = self.engine.check_size()
        self.engine.build(SELF_CHECK_CLASSES, pretrained=False)
        rng = np.random.default_rng(0)
        size = self.engine.size
        grid = self.engine.grid()
        pixels = rng.standard_normal((2, 3, size, size)).astype(np.float32)
        targets: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for number, (top, left) in enumerate(((grid // 4, grid // 4), (grid // 2, grid // 8))):
            mask = np.zeros((1, grid, grid), bool)
            mask[0, top : top + grid // 3, left : left + grid // 3] = True
            targets.append((surround(mask), np.asarray([number], np.int64), mask))
        loss = self.engine.train_step(pixels, targets)
        self.engine.end_epoch()
        first, again = self.engine.predict(pixels), self.engine.predict(pixels)
        checks = []
        if np.isfinite(loss):
            checks.append("loss")
        scores = np.concatenate([item[1] for item in first])
        if bool(np.all((scores >= 0) & (scores <= 1))) and all(
            item[2].shape[1:] == (grid, grid) for item in first
        ):
            checks.append("range")
        if all(np.allclose(one[1], two[1], atol=1e-5) for one, two in zip(first, again, strict=True)):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
