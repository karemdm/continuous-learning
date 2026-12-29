"""What the test families ``fake-instance`` and ``fake-semantic`` share: a mean box and a folder of files.

Both follow the segmentation contract like a real family (docs/models/README.md 2.3), so the dataset view of
masks, the prediction files (``instances/<id>.npz``, ``regions/<id>.npz``), the suggestions, the model
card and the measure can be exercised without PyTorch. They learn nothing about the pixels:

- ``fit`` reads the dataset view (``inputs.dataset``, masks as PNG paths) and keeps, per class, the mean
  bounding box of its objects relative to the image and how many objects it had (``weights/fake.json``);
  it then predicts ``inputs.validation`` into ``validation.<folder>/`` and ``inputs.predict`` into
  ``<folder>/``.
- ``predict`` loads ``inputs.weights`` and predicts ``inputs.predict``.
- A prediction is a function of the SHA-256 of the image bytes and the seed, so the same bytes always give the
  same files. An image that cannot be read gives a ``bad_image`` warning and no file; the job goes on, and the
  cancel request is checked between images.

A subclass sets ``folder`` and ``write_image`` (the one thing the two families do differently).
"""

import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import _common
import numpy as np
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError

WEIGHTS_FILE = "weights/fake.json"
SELF_CHECK_IMAGES = 4
MIDDLE = [0.25, 0.25, 0.5, 0.5]  # the box of a class with no object in the dataset: the middle of the image


def bounding_box(mask: NDArray[np.bool_]) -> list[float] | None:
    """Give the box around a mask, relative to the image.

    Args:
        mask: ``(height, width)`` booleans.

    Returns:
        ``[x, y, w, h]`` in 0 to 1, or None for an empty mask.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    columns = np.flatnonzero(mask.any(axis=0))
    if not rows.size:
        return None
    height, width = mask.shape
    return [
        float(columns[0]) / width,
        float(rows[0]) / height,
        float(columns[-1] + 1 - columns[0]) / width,
        float(rows[-1] + 1 - rows[0]) / height,
    ]


def learn(lines: list[dict[str, Any]], classes: list[str]) -> dict[str, dict[str, Any]]:
    """Average the bounding boxes of the objects of each class of the dataset view.

    A polygon is read from its points; a mask from its PNG.

    Args:
        lines: the lines of the dataset view.
        classes: the class ids of the job.

    Returns:
        Class id to ``{bbox, n}``: the mean ``x, y, w, h`` and the number of objects (a class with none gets
        a box in the middle of the image and ``n`` 0).
    """
    found: dict[str, list[list[float]]] = {name: [] for name in classes}
    for line in lines:
        for item in line.get("objects") or []:
            name = str(item.get("class"))
            if name not in found:
                continue
            box = None
            if item.get("kind") == "mask":
                with Image.open(str(item["png"])) as image:
                    box = bounding_box(np.array(image.convert("L")) > 0)
            elif item.get("kind") == "polygon" and item.get("points"):
                points = np.array(item["points"], dtype=float)
                low, high = points.min(axis=0), points.max(axis=0)
                box = [float(low[0]), float(low[1]), float(high[0] - low[0]), float(high[1] - low[1])]
            if box is not None:
                found[name].append(box)
    model: dict[str, dict[str, Any]] = {}
    for name, boxes in found.items():
        bbox = np.mean(np.array(boxes), axis=0) if boxes else np.array(MIDDLE)
        model[name] = {"bbox": [round(float(value), 6) for value in bbox], "n": len(boxes)}
    return model


def image_rng(data: bytes, seed: int) -> np.random.Generator:
    """Give the random generator of one image: the SHA-256 of its bytes and the seed.

    Args:
        data: the bytes of the image file.
        seed: the seed of the job.

    Returns:
        A generator that is the same for the same bytes and seed.
    """
    digest = hashlib.sha256(data + seed.to_bytes(8, "little", signed=True)).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], "little"))


def image_size(data: bytes) -> tuple[int, int] | None:
    """Read the width and height of an image from its bytes.

    Args:
        data: the bytes of the image file.

    Returns:
        ``(width, height)``, or None when the bytes are not an image.
    """
    try:
        with Image.open(io.BytesIO(data)) as image:
            return image.size
    except (UnidentifiedImageError, OSError):
        return None


class FakeMasks:
    """The worker of a fake segmentation family; a subclass sets ``folder`` and ``write_image``.

    Args:
        spec: the content of ``spec.json``.
    """

    folder = ""  # the folder of the predictions in the output folder: ``instances`` or ``regions``

    def __init__(self, spec: dict[str, Any]) -> None:
        self.stamp = _common.inputs_stamp(spec)  # the files of an earlier attempt are kept only for it
        params = spec.get("params") or {}
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.params = params
        self.delay = int(params.get("delay_ms", 0)) / 1000.0
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))

    def write_image(
        self, path: Path, data: bytes, size: tuple[int, int], model: dict[str, dict[str, Any]]
    ) -> None:
        """Write the prediction file of one image.

        Args:
            path: the ``.npz`` file to write.
            data: the bytes of the image.
            size: its width and height in pixels.
            model: class id to its mean box.
        """
        raise NotImplementedError

    def check_image(self, model: dict[str, dict[str, Any]], data: bytes, size: tuple[int, int]) -> None:
        """Check that two predictions of the same image are the same, for ``self_check``.

        Args:
            model: class id to its mean box.
            data: the bytes of an image.
            size: its width and height.

        Raises:
            ValueError: if the files differ or one is not valid.
        """
        raise NotImplementedError

    def fit(self, session: Any) -> dict[str, Any]:
        """Keep the mean box of each class, then predict the validation and the images to suggest for.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, predicted, skipped, train_seconds, predict_seconds}``; ``trained`` is false
            when the job was cancelled.
        """
        started = time.monotonic()
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        model = learn(lines, self.classes)
        weights = self.out_dir / WEIGHTS_FILE
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_text(json.dumps({"classes": model}), encoding="utf-8")
        session.log(f"learned the mean box of {len(model)} classes from {len(lines)} images")
        trained = time.monotonic()
        validation = self.predict_folder(
            model, list(self.inputs.get("validation") or []), f"validation.{self.folder}", session
        )
        predicted = self.predict_folder(model, list(self.inputs.get("predict") or []), self.folder, session)
        return {
            "trained": not session.cancelled(),
            "objects": sum(int(item["n"]) for item in model.values()),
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
        result = self.predict_folder(model, list(self.inputs.get("predict") or []), self.folder, session)
        return {**result, "predict_seconds": round(time.monotonic() - started, 3)}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on tiny inputs: valid files and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, steps, checks}``.
        """
        model = learn(
            [{"objects": [{"kind": "polygon", "class": "a", "points": [[0.1, 0.2], [0.5, 0.6]]}]}], ["a"]
        )
        steps = 0
        for step in range(SELF_CHECK_IMAGES):
            if session.cancelled():
                break
            buffer = np.full((12, 16, 3), step, dtype=np.uint8)
            raw = io.BytesIO()
            Image.fromarray(buffer).save(raw, format="PNG")
            self.check_image(model, raw.getvalue(), (16, 12))
            steps = step + 1
            session.progress("self_check", steps, SELF_CHECK_IMAGES)
        ok = steps == SELF_CHECK_IMAGES
        return {"ok": ok, "steps": steps, "checks": ["shape", "range", "determinism"] if ok else []}

    def predict_folder(
        self, model: dict[str, dict[str, Any]], items: list[dict[str, Any]], name: str, session: Any
    ) -> dict[str, Any]:
        """Predict images into one folder, one ``<id>.npz`` per image that could be read.

        Args:
            model: class id to its mean box.
            items: ``[{id, path}]``.
            name: the folder in the output folder.
            session: the protocol session.

        Returns:
            ``{predicted, skipped}``: how many images got a file (those an earlier attempt finished
            included), and the ids of the unreadable ones.
        """
        target = self.out_dir / name
        kept = _common.kept_outputs(target, [str(item["id"]) for item in items], self.stamp)
        skipped: list[str] = []
        predicted = 0
        for number, item in enumerate(items):
            if session.cancelled():
                break
            if str(item["id"]) in kept:
                predicted += 1
                session.progress("predict", number + 1, len(items))
                continue
            try:
                data = Path(str(item["path"])).read_bytes()
            except OSError:
                data = b""
            size = image_size(data) if data else None
            if size is None:
                skipped.append(str(item["id"]))
                _common.warn_unreadable(session, item["id"])
                continue
            self.write_image(target / f"{item['id']}.npz", data, size, model)
            predicted += 1
            session.progress("predict", number + 1, len(items))
            if self.delay:
                time.sleep(self.delay)
        return {"predicted": predicted, "skipped": skipped}
