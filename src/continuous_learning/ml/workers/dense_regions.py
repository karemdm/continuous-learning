"""The worker of ``sem-memory-dense``: regions by example on frozen DINOv2 patch tokens (torch + timm).

Every image is squashed to ``resolution`` pixels and DINOv2 gives its grid of patch tokens (32 x 32 at 448,
48 x 48 at 672); the network is never trained. A small head (``_dense_head.py``, NumPy) learns the class of
each patch from the masks of the support and gives each patch of a new image a probability per class, which
the core stretches to the image (docs/models/README.md 2.3.2). Nothing is downloaded: the server verified the
DINOv2 weights file of the component and passes it in ``component.dino.weights``.

Spec (written by the server): ``component.dino`` (timm ``model``, ``weights``, ``mean``, ``std``,
``interpolation``), ``params`` (``resolution``, ``head``, ``patch_label_threshold``, ``refine_edges``),
``inputs.classes``, ``inputs.dataset`` (``fit``: the dataset view, masks as PNG paths, polygons also read),
``inputs.validation`` and ``inputs.predict`` (``[{id, path}]``), ``inputs.weights`` (``predict``: the
``head.npz`` of a ``fit``), ``inputs.cache`` (optional: the folder of the patch grids, one
``<image id>.npz`` of float16 tokens each), ``device``, ``threads``, ``seed``, ``out_dir``.
``spec["test"]["random_weights"]`` (tests only) builds the network with random weights.

- ``fit``: the patch labels of every support image, the head and the threshold of each class (chosen on the
  support only), saved in ``out/weights/head.npz``; then ``validation.regions/`` and ``regions/``.
- ``predict``: ``regions/<image id>.npz`` for every image of ``inputs.predict`` with the head of
  ``inputs.weights``.

The tokens are kept in half precision whether they come from the cache or not, so a cached image gives the
same file. With a cache folder, a second learning on the same images only fits the head again: the network
is built only when an image is not in the cache.
"""

import json
import os
import time
from pathlib import Path
from typing import Any

import _dense_head
import _embedding
import numpy as np
import timm
import torch
from PIL import Image, ImageDraw, UnidentifiedImageError

DEFAULT_RESOLUTION = 448
DEFAULT_MODEL = "vit_small_patch14_dinov2.lvd142m"
HEAD_FILE = "weights/head.npz"
REGIONS = "regions"
SELF_CHECK_SIZE = 56  # four patches a side
PATCH = 14  # the side of a DINOv2 patch in pixels
SELF_CHECK_CLASSES = ["a"]


def read_lines(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file.

    Args:
        path: the file.

    Returns:
        One object per non-empty line.
    """
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]


def class_map(line: dict[str, Any], classes: list[str], size: tuple[int, int]) -> np.ndarray:
    """Paint the objects of one image of the dataset view into a map of labels.

    Args:
        line: the line of the image (``objects`` with ``kind`` ``mask`` or ``polygon``).
        classes: the class ids of the job; label ``i + 1`` is ``classes[i]``, 0 the background.
        size: the width and height of the image.

    Returns:
        uint8 ``(height, width)``; the later object wins where two overlap, an object of another class is
        skipped.
    """
    width, height = size
    found = np.zeros((height, width), dtype=np.uint8)
    for item in line.get("objects") or []:
        name = str(item.get("class"))
        if name not in classes:
            continue
        pixels = object_pixels(item, size)
        if pixels is not None:
            found[pixels] = classes.index(name) + 1
    return found


def object_pixels(item: dict[str, Any], size: tuple[int, int]) -> np.ndarray | None:
    """Give the pixels of one object.

    Args:
        item: ``{kind: mask, png}`` or ``{kind: polygon, points, holes}``.
        size: the width and height of the image.

    Returns:
        Booleans ``(height, width)``, or None for another kind.
    """
    width, height = size
    if item.get("kind") == "mask":
        with Image.open(str(item["png"])) as image:
            grey = image.convert("L")
            if grey.size != size:
                grey = grey.resize(size, Image.Resampling.NEAREST)
            return np.asarray(grey) > 0
    if item.get("kind") == "polygon" and item.get("points"):
        canvas = Image.new("L", size, 0)
        draw = ImageDraw.Draw(canvas)
        draw.polygon([(x * width, y * height) for x, y in item["points"]], fill=1)
        for hole in item.get("holes") or []:
            draw.polygon([(x * width, y * height) for x, y in hole], fill=0)
        return np.asarray(canvas) > 0
    return None


class Family:
    """The ``sem-memory-dense`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component.get("model", DEFAULT_MODEL))
        self.weights = component.get("weights")
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bicubic"))
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        self.kind = str(params.get("head", _dense_head.LOGISTIC))
        self.label_threshold = float(params.get("patch_label_threshold", 0.5))
        self.refine_edges = bool(params.get("refine_edges", False))
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.cache = Path(str(self.inputs["cache"])) if self.inputs.get("cache") else None
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.model: Any = None
        self.hits = 0

    def load(self) -> None:
        """Build the network on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        if self.device == "cpu" and self.threads > 0:
            torch.set_num_threads(self.threads)
        torch.manual_seed(self.seed)
        options: dict[str, Any] = {"num_classes": 0, "img_size": self.size, "pretrained": False}
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)

    def grid(self) -> tuple[int, int]:
        """Give the patch grid of the input size.

        Returns:
            ``(h, w)`` in patches (DINOv2 has patches of 14 pixels).
        """
        return self.size // PATCH, self.size // PATCH

    def encode(self, image: Image.Image) -> np.ndarray:
        """Give the patch tokens of one image, rounded to half precision.

        Args:
            image: the RGB image.

        Returns:
            float32 ``(h, w, dim)``.
        """
        pixels = _embedding.preprocess(image, self.size, self.mean, self.std, self.interpolation)
        with torch.inference_mode():
            features = self.model.forward_features(torch.from_numpy(pixels[None]).to(self.device))
        prefix = int(getattr(self.model, "num_prefix_tokens", 1))
        tokens = features[0, prefix:].float().cpu().numpy()
        height, width = self.grid()
        result: np.ndarray = tokens.reshape(height, width, -1).astype(np.float16).astype(np.float32)
        return result

    def tokens_of(self, image_id: str, image: Image.Image) -> np.ndarray:
        """Give the patch tokens of an image, from the cache folder when it has them.

        Args:
            image_id: the image (the name of its cache file).
            image: the decoded image.

        Returns:
            float32 ``(h, w, dim)``.
        """
        target = None if self.cache is None else self.cache / f"{image_id}.npz"
        if target is not None and target.is_file():
            try:
                with np.load(target, allow_pickle=False) as stored:
                    tokens: np.ndarray = stored["tokens"].astype(np.float32)
                if tokens.shape[:2] == self.grid():
                    os.utime(target)
                    self.hits += 1
                    return tokens
            except (OSError, ValueError, KeyError):
                pass
        if self.model is None:  # the network is built on the first image the cache does not have
            self.load()
        tokens = self.encode(image)
        if target is not None:
            target.parent.mkdir(parents=True, exist_ok=True)
            partial = target.with_name(f"{target.stem}.part.npz")
            np.savez(partial, tokens=tokens.astype(np.float16))
            os.replace(partial, target)
        return tokens

    def open_image(self, item: dict[str, Any], session: Any) -> Image.Image | None:
        """Decode one image, with a ``bad_image`` warning when it cannot be read.

        Args:
            item: ``{id, path}`` or a line of the dataset view (``image_id``, ``path``).
            session: the protocol session.

        Returns:
            The RGB image, or None.
        """
        image_id = str(item.get("id") or item.get("image_id"))
        try:
            image: Image.Image = _embedding.decode(str(item["path"]))
            return image
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
            return None

    def training_patches(
        self, lines: list[dict[str, Any]], session: Any
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Give the labelled patches of the support.

        Args:
            lines: the dataset view.
            session: the protocol session.

        Returns:
            ``(tokens float32 (N, dim), labels int (N,), owners int (N,))``; patches left out (mixed) are not
            in them.
        """
        tokens: list[np.ndarray] = []
        labels: list[np.ndarray] = []
        owners: list[np.ndarray] = []
        count = len(self.classes) + 1
        for number, line in enumerate(lines):
            if session.cancelled():
                break
            image = self.open_image(line, session)
            if image is None:
                continue
            grid = self.tokens_of(str(line["image_id"]), image)
            fractions = _dense_head.patch_fractions(
                class_map(line, self.classes, image.size), grid.shape[:2], count
            )
            found = _dense_head.patch_labels(fractions, self.label_threshold).reshape(-1)
            keep = found >= 0
            tokens.append(grid.reshape(-1, grid.shape[2])[keep])
            labels.append(found[keep])
            owners.append(np.full(int(keep.sum()), number, dtype=np.int64))
            session.progress("patches", number + 1, len(lines))
        if not tokens:
            return np.zeros((0, 0), np.float32), np.zeros(0, np.int64), np.zeros(0, np.int64)
        return np.concatenate(tokens), np.concatenate(labels), np.concatenate(owners)

    def fit(self, session: Any) -> dict[str, Any]:
        """Fit the head on the support patches, then predict the validation and the images to suggest for.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, patches, thresholds, predicted, skipped, cache_hits, train_seconds,
            predict_seconds}``; ``trained`` is false when the job was cancelled.

        Raises:
            ValueError: when no patch of the support has a label.
        """
        started = time.monotonic()
        lines = read_lines(Path(str(self.inputs["dataset"])))
        objects = sum(
            1
            for line in lines
            for item in line.get("objects") or []
            if str(item.get("class")) in self.classes
        )
        tokens, labels, owners = self.training_patches(lines, session)
        if session.cancelled():
            return {"trained": False, "objects": objects}
        if not labels.size:
            raise ValueError("no patch of the examples has a label")
        head = _dense_head.fit_head(tokens, labels, len(self.classes) + 1, self.kind, self.seed, owners)
        target = self.out_dir / HEAD_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target,
            classes=np.array(self.classes, dtype="U32"),
            resolution=np.asarray(self.size),
            **_dense_head.head_arrays(head),
        )
        session.log(f"fitted a {head.kind} head on {labels.size} patches of {len(lines)} images")
        trained = time.monotonic()
        validation = self.predict_folder(
            head, list(self.inputs.get("validation") or []), f"validation.{REGIONS}", session
        )
        predicted = self.predict_folder(head, list(self.inputs.get("predict") or []), REGIONS, session)
        return {
            "trained": not session.cancelled(),
            "objects": objects,
            "patches": int(labels.size),
            "thresholds": dict(
                zip(self.classes, [round(float(value), 2) for value in head.thresholds], strict=True)
            ),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "cache_hits": self.hits,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the head of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        with np.load(str(self.inputs["weights"]), allow_pickle=False) as stored:
            arrays = {name: stored[name] for name in stored.files}
        self.classes = [str(name) for name in arrays["classes"]]
        self.size = int(arrays["resolution"])
        head = _dense_head.head_of(arrays)
        result = self.predict_folder(head, list(self.inputs.get("predict") or []), REGIONS, session)
        return {**result, "cache_hits": self.hits, "predict_seconds": round(time.monotonic() - started, 3)}

    def image_probs(self, head: _dense_head.Head, image_id: str, image: Image.Image) -> np.ndarray:
        """Give the class probabilities of one image.

        Args:
            head: the head.
            image_id: the image.
            image: the decoded image.

        Returns:
            float16 ``(C, h, w)`` in 0 to 1, on the patch grid or ``EDGE_SCALE`` times finer with
            ``refine_edges``.
        """
        tokens = self.tokens_of(image_id, image)
        height, width = tokens.shape[:2]
        probs = _dense_head.head_probs(head, tokens.reshape(-1, tokens.shape[2]))
        planes = probs.T.reshape(-1, height, width)
        if self.refine_edges:
            scale = _dense_head.EDGE_SCALE
            grey = image.convert("L").resize((width * scale, height * scale), Image.Resampling.BILINEAR)
            planes = _dense_head.refine(planes, np.asarray(grey, dtype=np.float32) / 255.0)
        result: np.ndarray = np.clip(planes, 0.0, 1.0).astype(np.float16)
        return result

    def predict_folder(
        self, head: _dense_head.Head, items: list[dict[str, Any]], name: str, session: Any
    ) -> dict[str, Any]:
        """Predict images into one folder, one ``<id>.npz`` per image that could be read.

        Args:
            head: the head.
            items: ``[{id, path}]``.
            name: the folder in the output folder.
            session: the protocol session.

        Returns:
            ``{predicted, skipped}``: how many images got a file, and the ids of the unreadable ones.
        """
        target = self.out_dir / name
        target.mkdir(parents=True, exist_ok=True)
        skipped: list[str] = []
        predicted = 0
        for number, item in enumerate(items):
            if session.cancelled():
                break
            image = self.open_image(item, session)
            if image is None:
                skipped.append(str(item["id"]))
                continue
            np.savez(
                target / f"{item['id']}.npz",
                classes=np.array(self.classes, dtype="U32"),
                probs=self.image_probs(head, str(item["id"]), image),
            )
            predicted += 1
            session.progress("predict", number + 1, len(items))
        return {"predicted": predicted, "skipped": skipped}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: grid shape, probability range and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.size = SELF_CHECK_SIZE
        self.classes = list(SELF_CHECK_CLASSES)
        self.cache = None
        self.load()
        generator = np.random.default_rng(0)
        image = Image.fromarray(generator.integers(0, 255, (40, 40, 3), dtype=np.uint8))
        tokens = self.encode(image)
        flat = tokens.reshape(-1, tokens.shape[2])
        labels = (np.arange(len(flat)) % 2).astype(np.int64)
        head = _dense_head.fit_head(flat, labels, 2, self.kind, self.seed)
        first = self.image_probs(head, "a", image)
        second = self.image_probs(head, "a", image)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if tokens.shape[:2] == self.grid() and first.shape[0] == 1:
            checks.append("shape")
        if bool(np.isfinite(first).all()) and float(first.min()) >= 0 and float(first.max()) <= 1:
            checks.append("range")
        if np.array_equal(first, second):
            checks.append("determinism")
        return {"ok": len(checks) == 3, "checks": checks}
