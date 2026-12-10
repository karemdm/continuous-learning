"""The worker of ``ins-finetune-maskrcnn``: Mask R-CNN fine-tuned on the objects of a project (torchvision).

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.detector`` (the
cached COCO weights file the server downloaded with the person's consent; the worker never downloads
anything). The network is ``_maskrcnn.MaskRcnnEngine``; ``spec["test"]["fake"]`` (tests only) swaps it for
``FakeEngine``, a tiny NumPy colour matcher with the same contract, so the loop, the files and the protocol
are tested without PyTorch.

Spec: ``params`` (``epochs``, ``batch_size``, ``learning_rate``, ``resolution``, ``patience``),
``inputs.classes``, ``inputs.dataset`` and ``inputs.validation_dataset`` (dataset views: one mask or
polygon per object; every object a person drew, corrected or confirmed: full replay),
``inputs.validation`` and
``inputs.predict`` (``[{id, path}]``), ``inputs.start_weights``, ``inputs.weights``, ``device``, ``threads``,
``seed``, ``out_dir``.

**fit.** Every image keeps its size (the network resizes it inside to ``resolution`` on the short side); a
batch is decoded when it is used, mirrored at random, with the box of each object taken from its mask. After
every epoch the validation images are predicted and their mask AP50 (IoU 0.5 between masks, every class that
has an object) goes in an ``epoch`` line; the weights of the best epoch are kept and the training stops after
``patience`` epochs without a better one. The validation only picks the epoch; the measure is on the reference
masks, apart. Then ``weights/model.json`` and the weights, ``validation.instances/`` and ``instances/``. With
``inputs.start_weights`` and the same classes the training starts from that version (a warm start);
otherwise a
``warm_start_skipped`` warning says why.

**predict** loads ``inputs.weights`` and writes ``instances/``. There is no ``export``: the detection heads of
Mask R-CNN (the region proposals, the non-maximum suppression and the pasting of the masks) are not a plain
graph, so the model stays in its own weights file.

Each ``instances/<image id>.npz`` is the format of the core (run-lengths, one score per object, the size of
the image). An unreadable image gives a ``bad_image`` warning and no file; the cancel is checked between
images.
Progress phases: ``train``, ``validate``, ``predict``.
"""

import json
import time
from pathlib import Path
from typing import Any, Protocol

import _checkpoint
import _common
import _embedding
import _instances
import _mask_view
import _maskrcnn
import _memory
import numpy as np
from PIL import Image
from sem_finetune import planned_epochs

MODEL_JSON = "weights/model.json"
INSTANCES = "instances"
VALIDATION = "validation.instances"
PHASE_TRAIN = "train"
PHASE_VALIDATE = "validate"
PHASE_PREDICT = "predict"
MATCH_IOU = 0.5  # the mask IoU of a true object in the validation AP50
MIN_STEPS = 100  # optimiser steps a training makes at least: new heads need a few hundred images seen
MIN_AREA = 4  # smaller masks are not written
Found = tuple[np.ndarray, np.ndarray, np.ndarray]
Target = tuple[np.ndarray, np.ndarray, np.ndarray]


def mask_iou(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """Give the IoU of every pair of masks.

    Args:
        first: booleans ``(N, h, w)``.
        second: booleans ``(M, h, w)``.

    Returns:
        float64 ``(N, M)``.
    """
    one = first.reshape(len(first), -1).astype(np.float64)
    two = second.reshape(len(second), -1).astype(np.float64)
    inter = one @ two.T
    union = one.sum(axis=1)[:, None] + two.sum(axis=1)[None, :] - inter
    result: np.ndarray = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
    return result


def average_precision(hits: list[tuple[float, bool]], positives: int) -> float:
    """Give the area under the precision-recall curve of ranked detections.

    Args:
        hits: ``(score, is a true object)`` of every detection of a class.
        positives: the true objects of the class.

    Returns:
        The all-point average precision, 0 without objects or detections.
    """
    if not positives or not hits:
        return 0.0
    ranked = sorted(hits, key=lambda item: -item[0])
    flags = np.array([flag for _, flag in ranked], dtype=np.float64)
    recall = np.cumsum(flags) / positives
    precision = np.cumsum(flags) / np.arange(1, len(flags) + 1)
    for index in range(len(precision) - 2, -1, -1):
        precision[index] = max(precision[index], precision[index + 1])
    steps = np.diff(np.concatenate(([0.0], recall)))
    return float(np.sum(steps * precision))


def ap50(truth: dict[str, Target], found: dict[str, Found], classes: int) -> float:
    """Give the mean over the classes of the mask AP50 on the validation images.

    Args:
        truth: image id to its boxes, labels (from 1) and masks.
        found: image id to the labels (from 1), scores and masks predicted.
        classes: how many classes the job has.

    Returns:
        The mean AP50 over the classes that have an object in the truth; 0 for none.
    """
    values: list[float] = []
    for label in range(1, classes + 1):
        hits: list[tuple[float, bool]] = []
        positives = 0
        for image_id, (_, true_labels, true_masks) in truth.items():
            wanted = true_masks[true_labels == label]
            positives += len(wanted)
            if image_id not in found:
                continue
            labels, scores, masks = found[image_id]
            chosen = labels == label
            masks, scores = masks[chosen], scores[chosen]
            overlap = mask_iou(masks, wanted) if len(masks) and len(wanted) else np.zeros((len(masks), 0))
            taken: set[int] = set()
            for row in np.argsort(-scores):
                best = -1
                if overlap.shape[1]:
                    ranked = [int(col) for col in np.argsort(-overlap[row]) if int(col) not in taken]
                    best = ranked[0] if ranked and overlap[row, ranked[0]] >= MATCH_IOU else -1
                if best >= 0:
                    taken.add(best)
                hits.append((float(scores[row]), best >= 0))
        if positives:
            values.append(average_precision(hits, positives))
    return float(np.mean(values)) if values else 0.0


class Engine(Protocol):
    """What the loop needs from a network (``_maskrcnn.MaskRcnnEngine`` or ``FakeEngine``)."""

    size: int
    mirror: bool

    def plan(self, epochs: int) -> None:
        """Set the epochs of the schedule, before ``build``."""

    def build(self, classes: list[str], pretrained: bool, start: Path | None = None) -> None:
        """Build the network for the classes (from ``start`` on a warm start)."""

    def train_step(self, images: list[np.ndarray], targets: list[Target]) -> float:
        """Learn from one batch and give its loss."""

    def end_epoch(self) -> None:
        """Close an epoch."""

    def predict(self, images: list[np.ndarray]) -> list[Found]:
        """Give the labels, scores and masks of each image."""

    def state(self) -> Any:
        """Copy the weights."""

    def load_state(self, state: Any) -> None:
        """Put back the weights ``state`` copied."""

    def save(self, folder: Path) -> str:
        """Write the weights in the folder and give the file name."""

    def load(self, folder: Path, classes: list[str], file: str) -> None:
        """Build the network of a version and load its weights."""

    def versions(self) -> dict[str, str]:
        """Give the versions of the libraries."""


class FakeEngine:
    """A tiny colour matcher with the contract of the network: one object per class, where its colour is.

    Args:
        spec: the spec of the job (unused).
    """

    mirror = False
    size = 0
    TOLERANCE = 0.3

    def __init__(self, spec: dict[str, Any]) -> None:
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

    def train_step(self, images: list[np.ndarray], targets: list[Target]) -> float:
        """Add the colours of the objects to the mean of their class.

        Args:
            images: float32 ``(3, h, w)``.
            targets: boxes, labels from 1 and masks per image.

        Returns:
            The mean distance of an object pixel to the mean of its class.
        """
        distances: list[float] = []
        for image, (_, labels, masks) in zip(images, targets, strict=True):
            for label, mask in zip(labels, masks, strict=True):
                pixels = image[:, mask].T
                self.sums[label] += pixels.sum(axis=0)
                self.counts[label] += len(pixels)
                self.colours[label] = (self.sums[label] / self.counts[label]).astype(np.float32)
                distances.append(float(np.linalg.norm(pixels - self.colours[label], axis=1).mean()))
        return float(np.mean(distances)) if distances else 0.0

    def end_epoch(self) -> None:
        """Nothing to close."""

    def predict(self, images: list[np.ndarray]) -> list[Found]:
        """Give, per class seen, the pixels close to its colour as one object.

        Args:
            images: float32 ``(3, h, w)``.

        Returns:
            Per image the labels, scores and masks.
        """
        found: list[Found] = []
        for image in images:
            labels, scores, masks = [], [], []
            for label in range(1, len(self.colours)):
                if not self.counts[label]:
                    continue
                close = np.linalg.norm(image - self.colours[label][:, None, None], axis=0) < self.TOLERANCE
                if close.any():
                    labels.append(label)
                    scores.append(float(close.mean()) * 0.5 + 0.5)
                    masks.append(close)
            shape = image.shape[1:]
            found.append(
                (
                    np.array(labels, np.int64),
                    np.array(scores, np.float32),
                    np.stack(masks) if masks else np.zeros((0, *shape), bool),
                )
            )
        return found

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
        self.counts[1:] = 1

    def versions(self) -> dict[str, str]:
        """Give no library versions.

        Returns:
            An empty dict.
        """
        return {}


class Family:
    """The worker of ``ins-finetune-maskrcnn``.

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
        self.batch_size = max(1, int(params.get("batch_size", 2)))
        self.batches = _memory.Batches(self.batch_size, str(spec.get("device") or "cpu"))
        fake = bool((spec.get("test") or {}).get("fake"))
        self.engine: Engine = FakeEngine(spec) if fake else _maskrcnn.MaskRcnnEngine(spec)
        self.min_steps = int((spec.get("test") or {}).get("min_steps", 0 if fake else MIN_STEPS))

    def pixels(self, image: Image.Image) -> np.ndarray:
        """Turn an RGB image into float32 ``(3, h, w)`` in 0 to 1.

        Args:
            image: the decoded image.

        Returns:
            The pixels, channels first.
        """
        result: np.ndarray = np.ascontiguousarray(
            np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / np.float32(255.0)
        )
        return result

    def sample(self, line: dict[str, Any], rng: np.random.Generator) -> tuple[np.ndarray, Target] | None:
        """Read one training image and its objects, mirrored at random.

        Args:
            line: a line of the dataset view.
            rng: the random generator of the epoch.

        Returns:
            The pixels and the target, or None when the image has no object of the job.

        Raises:
            OSError: if the image or a mask cannot be read.
        """
        image = _embedding.decode(str(line["path"]))
        found = _mask_view.instances(line, self.classes, image.size)
        if not found:
            return None
        masks = np.stack([mask for _, mask in found])
        labels = np.array([index + 1 for index, _ in found], np.int64)
        pixels = self.pixels(image)
        if self.engine.mirror and rng.random() < 0.5:
            pixels, masks = pixels[:, :, ::-1], masks[:, :, ::-1]
        masks = np.ascontiguousarray(masks)
        return np.ascontiguousarray(pixels), (_maskrcnn.boxes_of(masks), labels, masks)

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
            images, targets = [], []
            for row in rows:
                line = lines[int(row)]
                try:
                    one = self.sample(line, rng)
                except (OSError, ValueError, Image.DecompressionBombError) as error:
                    image_id = str(line["image_id"])
                    session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                    continue
                if one is not None:
                    images.append(one[0])
                    targets.append(one[1])
            if images:
                losses.extend(self.batches.train(self.engine, session, images, targets))
            session.progress(PHASE_TRAIN, *self.batches.progress(epoch, epochs))
        self.engine.end_epoch()
        return losses

    def find(
        self, items: list[dict[str, Any]], phase: str, session: Any
    ) -> tuple[dict[str, Found], list[str]]:
        """Predict images one at a time.

        Args:
            items: ``[{id, path}]``.
            phase: the progress phase.
            session: the protocol session.

        Returns:
            Image id to its labels, scores and masks, and the ids that could not be read.
        """
        found: dict[str, Found] = {}
        skipped: list[str] = []
        for number, item in enumerate(items):
            if session.cancelled():
                break
            image_id = str(item["id"])
            try:
                image = _embedding.decode(str(item["path"]))
            except (OSError, ValueError, Image.DecompressionBombError) as error:
                session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
                skipped.append(image_id)
                continue
            found[image_id] = self.engine.predict([self.pixels(image)])[0]
            session.progress(phase, number + 1, len(items))
        return found, skipped

    def write_instances(self, name: str, items: list[dict[str, Any]], found: dict[str, Found]) -> int:
        """Write one ``<id>.npz`` per image that was predicted.

        Args:
            name: the folder in the output folder.
            items: the images asked for.
            found: their objects.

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
            labels, scores, masks = found[image_id]
            height, width = masks.shape[1:] if len(masks) else _embedding.decode(str(item["path"])).size[::-1]
            objects = [
                (self.classes[int(label) - 1], mask, float(min(1.0, max(0.0, score))))
                for label, score, mask in zip(labels, scores, masks, strict=True)
                if 1 <= int(label) <= len(self.classes) and int(mask.sum()) >= MIN_AREA
            ]
            _instances.write_instances(target / f"{image_id}.npz", (int(width), int(height)), objects)
            written += 1
        return written

    def validation_truth(self) -> tuple[list[dict[str, Any]], dict[str, Target]]:
        """Read the validation view the core gave (none: the last epoch is kept).

        Returns:
            The validation images as ``[{id, path}]`` and image id to their objects.
        """
        given = self.inputs.get("validation_dataset")
        if not given or not Path(str(given)).is_file():
            return [], {}
        items: list[dict[str, Any]] = []
        truth: dict[str, Target] = {}
        for line in _common.read_lines(Path(str(given))):
            try:
                size = _embedding.decode(str(line["path"])).size
                found = _mask_view.instances(line, self.classes, size)
            except (OSError, ValueError, Image.DecompressionBombError):
                continue
            if not found:
                continue
            masks = np.stack([mask for _, mask in found])
            labels = np.array([index + 1 for index, _ in found], np.int64)
            image_id = str(line["image_id"])
            items.append({"id": image_id, "path": str(line["path"])})
            truth[image_id] = (_maskrcnn.boxes_of(masks), labels, masks)
        return items, truth

    def fit(self, session: Any) -> dict[str, Any]:
        """Fine-tune, keep the best epoch on the validation objects, write the weights and the predictions.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, epochs_run, best_epoch, history, validation, predicted, skipped,
            train_seconds, predict_seconds, versions}``; ``trained`` is false when the job was cancelled.
        """
        started = time.monotonic()
        _memory.cap(self.batches.device)
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        objects = sum(
            1
            for line in lines
            for item in line.get("objects") or []
            if str(item.get("class")) in self.classes
        )
        check, truth = self.validation_truth()
        asked = max(1, int(self.params.get("epochs", 1)))
        patience = int(self.params.get("patience", 0))
        epochs, floor = planned_epochs(asked, len(lines), self.batch_size, self.min_steps)
        self.engine.plan(epochs)
        self.engine.build(self.classes, pretrained=True, start=self.start_weights(session))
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
            found, _ = self.find(check, PHASE_VALIDATE, session)
            value = ap50(truth, found, len(self.classes)) if truth else 0.0
            metrics = {
                "loss": round(float(np.mean(losses)) if losses else 0.0, 5),
                "val_ap50": round(value, 5),
                "seconds": round(time.monotonic() - epoch_start, 2),
            }
            history.append({"epoch": epoch, **metrics})
            session.epoch(epoch, epochs, metrics)
            if best is None or value > best[0] or not truth:
                best = (value, epoch, self.engine.state())
            stop = bool(patience and truth and epoch >= floor and epoch - best[1] >= patience)
            resumable.save(epoch, history, best, stop or epoch == epochs)  # the next start goes on from here
            if stop:
                session.log(f"early stop at epoch {epoch}: no better validation AP50 since epoch {best[1]}")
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
        self.write_instances(VALIDATION, validation_items, checked)
        targets = list(self.inputs.get("predict") or [])
        found, missed = self.find(targets, PHASE_PREDICT, session)
        predicted = self.write_instances(INSTANCES, targets, found)
        return {
            "trained": not session.cancelled(),
            "objects": objects,
            "epochs_run": len(history),
            "best_epoch": best[1],
            "history": history,
            "validation": {"ap50": round(best[0], 5), "n": len(check)},
            "predicted": predicted + len(checked),
            "skipped": skipped + missed,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
            "versions": self.engine.versions(),
        }

    def write_model(self) -> None:
        """Write the weights and ``weights/model.json`` (what a prediction reads)."""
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
        predicted = self.write_instances(INSTANCES, targets, found)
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
        if isinstance(self.engine, _maskrcnn.MaskRcnnEngine):
            self.engine.random_weights = True
            self.engine.size = self.engine.check_size()
        self.engine.build(["a", "b"], pretrained=False)
        rng = np.random.default_rng(0)
        side = 64
        images = [rng.random((3, side, side)).astype(np.float32) for _ in range(2)]
        masks = np.zeros((1, side, side), bool)
        masks[0, 8:40, 8:40] = True
        targets = [(_maskrcnn.boxes_of(masks), np.array([1], np.int64), masks)] * 2
        loss = self.engine.train_step(images, targets)
        self.engine.end_epoch()
        first, again = self.engine.predict(images), self.engine.predict(images)
        checks = []
        if np.isfinite(loss):
            checks.append("loss")
        if all(
            bool(np.all((scores >= 0) & (scores <= 1))) and masks.shape[1:] == (side, side)
            for _, scores, masks in first
        ):
            checks.append("range")
        if all(
            np.array_equal(one[0], two[0]) and np.allclose(one[1], two[1], atol=1e-5)
            for one, two in zip(first, again, strict=True)
        ):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
