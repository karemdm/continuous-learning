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
  support only), saved in ``out/weights/head.npz``; then ``validation.regions/`` and ``regions/``. This head
  is fitted, so it scores no support image; a family by example built on this worker (``support_heads``)
  also scores each support image the levels can count with a head built without that image
  (``predict_support``) into ``support.regions/``, in the format of ``regions/``.
- ``predict``: ``regions/<image id>.npz`` for every image of ``inputs.predict`` with the head of
  ``inputs.weights``.
- ``export``: ``out/model.onnx``, the network and the head of ``inputs.weights`` as one graph
  (``RegionModel``): input ``image`` float32 ``(N, 3, size, size)``, output ``probs`` float32 ``(N, C, h, w)``
  on the patch grid, the background left out, as ``image_probs`` computes it without ``refine_edges`` (the
  tokens rounded to half precision, the standardisation, the layers, the softmax and the remap of the
  threshold of each class). When ``onnxruntime`` is installed the file is run once on random inputs and
  compared with that NumPy path; otherwise the check is skipped and the result says why.

The tokens are kept in half precision whether they come from the cache or not, so a cached image gives the
same file. With a cache folder, a second learning on the same images only fits the head again: the network
is built only when an image is not in the cache.
"""

import importlib
import importlib.util
import os
import re
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _common
import _dense_head
import _embedding
import _mask_view
import numpy as np
import timm
import torch
from _common import ONNX_OPSET, ONNX_TOLERANCE
from PIL import Image, UnidentifiedImageError

DEFAULT_RESOLUTION = 448
DEFAULT_MODEL = "vit_small_patch14_dinov2.lvd142m"
HEAD_FILE = "weights/head.npz"
REGIONS = "regions"
SUPPORT = f"support.{REGIONS}"  # the support images, each scored leaving itself out
PHASE_SUPPORT = "support"
SELF_CHECK_SIZE = 56  # four patches a side
PATCH = 14  # the side of a DINOv2 patch in pixels (the default: DINOv3 has 16, read from the model name)
SELF_CHECK_CELLS = 4  # patches a side of the self-check image
PATCH_NAME = re.compile(r"patch(\d+)")
SELF_CHECK_CLASSES = ["a"]
EXPORT_FILE = "model.onnx"
EXPORT_BATCH = 2  # random images of the check of the exported file


class RegionHead(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """The dense head as a network, the same steps as ``_dense_head.head_probs`` on the patch grid.

    Args:
        head: the fitted head.
        grid: the patch grid ``(h, w)``.
    """

    mean: Any
    scale: Any
    thresholds: Any
    w0: Any
    w1: Any
    w2: Any
    w3: Any

    def __init__(self, head: _dense_head.Head, grid: tuple[int, int]) -> None:
        super().__init__()
        self.grid = grid
        self.classes = int(head.thresholds.shape[0])
        self.layers = len(head.weights)
        arrays = {"mean": head.mean, "scale": head.scale, "thresholds": head.thresholds}
        arrays.update({f"w{index}": value for index, value in enumerate(head.weights)})
        for name, value in arrays.items():
            self.register_buffer(name, torch.from_numpy(np.ascontiguousarray(value, dtype=np.float32)))

    def forward(self, tokens: Any) -> Any:
        """Give the probability of each class on the patch grid.

        Args:
            tokens: float32 ``(N, h * w, D)``, the patch tokens in the order of the grid (row by row).

        Returns:
            float32 ``(N, C, h, w)`` in 0 to 1, the background left out, each threshold moved to 0.5.
        """
        x = (tokens.half().float() - self.mean) / self.scale  # the half precision of the cached tokens
        logits = x @ self.w0 + self.w1
        if self.layers == 4:  # the MLP: a hidden layer with ReLU
            logits = torch.relu(logits) @ self.w2 + self.w3
        probs = torch.softmax(logits, dim=-1)[..., 1:]
        low = 0.5 * probs / self.thresholds
        high = 0.5 + 0.5 * (probs - self.thresholds) / (1.0 - self.thresholds)
        mapped = torch.clamp(torch.where(probs < self.thresholds, low, high), 0.0, 1.0)
        return mapped.transpose(1, 2).reshape(-1, self.classes, self.grid[0], self.grid[1])


class RegionModel(torch.nn.Module):  # type: ignore[misc,unused-ignore]  # torch is Any where it is not installed
    """A version of regions as one network: the patch tokens of the backbone, then the dense head.

    Args:
        backbone: the timm model (``num_classes=0``).
        prefix: the tokens before the patches (the class token and the registers).
        head: the ``RegionHead``.
    """

    def __init__(self, backbone: Any, prefix: int, head: RegionHead) -> None:
        super().__init__()
        self.backbone = backbone
        self.prefix = prefix
        self.head = head

    def forward(self, image: Any) -> Any:
        """Give the probability of each class of a batch on the patch grid.

        Args:
            image: float32 ``(N, 3, size, size)``, after the squash resize, the scale and the mean and std.

        Returns:
            float32 ``(N, C, h, w)`` in 0 to 1.
        """
        features = self.backbone.forward_features(image)
        return self.head(features[:, self.prefix :].float())


class Family:
    """The ``sem-memory-dense`` worker.

    Args:
        spec: the content of ``spec.json``.
    """

    default_model = DEFAULT_MODEL  # the network when the spec names none (tests, self-check)

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.model_name = str(component.get("model", self.default_model))
        self.weights = component.get("weights")
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bicubic"))
        self.size = int(params.get("resolution", DEFAULT_RESOLUTION))
        found = PATCH_NAME.search(self.model_name)
        self.patch = int(found.group(1)) if found else PATCH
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
            ``(h, w)`` in patches (14 pixels for DINOv2, 16 for DINOv3).
        """
        return self.size // self.patch, self.size // self.patch

    def encode(self, image: Image.Image) -> np.ndarray:
        """Give the patch tokens of one image, rounded to half precision.

        Args:
            image: the RGB image.

        Returns:
            float32 ``(h, w, dim)``.
        """
        pixels = _embedding.preprocess(image, self.size, self.mean, self.std, self.interpolation)
        return self.encode_pixels(pixels)

    def prefix(self) -> int:
        """Give the number of tokens of the network before the patches.

        Returns:
            1 for the class token, more with registers.
        """
        return int(getattr(self.model, "num_prefix_tokens", 1))

    def encode_pixels(self, pixels: np.ndarray) -> np.ndarray:
        """Give the patch tokens of one preprocessed image, rounded to half precision.

        Args:
            pixels: float32 ``(3, size, size)``.

        Returns:
            float32 ``(h, w, dim)``.
        """
        with torch.inference_mode():
            features = self.model.forward_features(torch.from_numpy(pixels[None]).to(self.device))
        tokens = features[0, self.prefix() :].float().cpu().numpy()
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

    def open_image(self, item: dict[str, Any], session: Any, warn: bool = True) -> Image.Image | None:
        """Decode one image, with a ``bad_image`` warning when it cannot be read.

        Args:
            item: ``{id, path}`` or a line of the dataset view (``image_id``, ``path``).
            session: the protocol session.
            warn: give the warning (False for an image that was already reported).

        Returns:
            The RGB image, or None.
        """
        image_id = str(item.get("id") or item.get("image_id"))
        try:
            image: Image.Image = _embedding.decode(str(item["path"]))
            return image
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            if warn:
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
                _mask_view.class_map(line, self.classes, image.size), grid.shape[:2], count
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
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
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
        session.log(f"fitted a {self.kind} head on {labels.size} patches of {len(lines)} images")
        left_out = self.support_heads(head, tokens, labels, owners)
        if left_out is not None:
            self.predict_support(left_out, lines, session)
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

    def support_heads(
        self, head: _dense_head.Head, tokens: np.ndarray, labels: np.ndarray, owners: np.ndarray
    ) -> Callable[[int], Any] | None:
        """Tell how to build the head without one support image; a fitted head scores no support image.

        Args:
            head: the head of the whole support.
            tokens: float32 ``(N, dim)``, the labelled patches of the support.
            labels: int ``(N,)``.
            owners: int ``(N,)``, the support image of each patch (its position in the dataset view).

        Returns:
            None: leaving an image out would mean fitting the head again for every support image.
        """
        return None

    def predict_support(
        self, left_out: Callable[[int], Any], lines: list[dict[str, Any]], session: Any
    ) -> None:
        """Score each support image the levels can count with a head built without that image.

        Only the images marked complete or with a class marked absent are scored
        (``_common.counts_in_levels``): the core counts a guess nowhere else. Each gets
        ``support.regions/<image id>.npz``, the format of ``regions/``. An image that cannot be read was
        already reported while its patches were read.

        Args:
            left_out: gives the head without the patches of one support image (its position in ``lines``), or
                None when nothing of the other images is left to score it with (then it gets no file).
            lines: the dataset view.
            session: the protocol session.
        """
        target = self.out_dir / SUPPORT
        chosen = [number for number, line in enumerate(lines) if _common.counts_in_levels(line)]
        kept = _common.kept_outputs(target, [str(lines[number]["image_id"]) for number in chosen])
        for done, number in enumerate(chosen):
            if session.cancelled():
                break
            line = lines[number]
            image_id = str(line["image_id"])
            image = None if image_id in kept else self.open_image(line, session, warn=False)
            head = None if image is None else left_out(number)
            if image is not None and head is not None:
                _common.save_npz(
                    target / f"{image_id}.npz",
                    classes=np.array(self.classes, dtype="U32"),
                    probs=self.image_probs(head, image_id, image),
                )
            session.progress(PHASE_SUPPORT, done + 1, len(chosen))

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the head of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        head = self.read_head()
        result = self.predict_folder(head, list(self.inputs.get("predict") or []), REGIONS, session)
        return {**result, "cache_hits": self.hits, "predict_seconds": round(time.monotonic() - started, 3)}

    def read_head(self) -> _dense_head.Head:
        """Read the head of ``inputs.weights``, with the classes and the input size it was fitted for.

        Returns:
            The head; ``classes`` and ``size`` are those of the file.
        """
        with np.load(str(self.inputs["weights"]), allow_pickle=False) as stored:
            arrays = {name: stored[name] for name in stored.files}
        self.classes = [str(name) for name in arrays["classes"]]
        self.size = int(arrays["resolution"])
        return _dense_head.head_of(arrays)

    def export(self, session: Any) -> dict[str, Any]:
        """Write ``model.onnx``: the network and the head of ``inputs.weights`` as one graph, and check it.

        Args:
            session: the protocol session.

        Returns:
            ``{file, bytes, opset, classes, size, grid, check, check_reason, max_difference}``; ``check`` is
            ``passed``, ``failed`` or ``skipped``.
        """
        head = self.read_head()
        self.load()
        model = RegionModel(self.model, self.prefix(), RegionHead(head, self.grid())).eval()
        rng = np.random.default_rng(self.seed)
        example = rng.standard_normal((EXPORT_BATCH, 3, self.size, self.size)).astype(np.float32)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        target = self.out_dir / EXPORT_FILE
        session.progress("export", 0, 2)
        torch.onnx.export(
            model,
            (torch.from_numpy(example).to(self.device),),
            str(target),
            input_names=["image"],
            output_names=["probs"],
            dynamic_axes={"image": {0: "batch"}, "probs": {0: "batch"}},
            opset_version=ONNX_OPSET,
            dynamo=False,
        )
        session.progress("export", 1, 2)
        result: dict[str, Any] = {
            "file": target.name,
            "bytes": target.stat().st_size,
            "opset": ONNX_OPSET,
            "classes": list(self.classes),
            "size": self.size,
            "grid": list(self.grid()),
        }
        if importlib.util.find_spec("onnxruntime") is None:  # optional: the check is skipped without it
            session.progress("export", 2, 2)
            return {**result, "check": "skipped", "check_reason": "onnxruntime is not installed"}
        onnxruntime = importlib.import_module("onnxruntime")
        runtime = onnxruntime.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        exported = np.asarray(runtime.run(["probs"], {"image": example})[0])
        expected = np.stack([self.planes(head, self.encode_pixels(pixels)) for pixels in example])
        difference = float(np.max(np.abs(exported - expected)))
        session.progress("export", 2, 2)
        return {
            **result,
            "check": "passed" if difference <= ONNX_TOLERANCE else "failed",
            "check_reason": "",
            "max_difference": difference,
        }

    def planes(self, head: _dense_head.Head, tokens: np.ndarray) -> np.ndarray:
        """Give the class probabilities of one patch grid, one plane per class.

        Args:
            head: the head.
            tokens: float32 ``(h, w, dim)``.

        Returns:
            float32 ``(C, h, w)`` in 0 to 1.
        """
        height, width = tokens.shape[:2]
        probs = _dense_head.head_probs(head, tokens.reshape(-1, tokens.shape[2]))
        result: np.ndarray = probs.T.reshape(-1, height, width)
        return result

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
        planes = self.planes(head, tokens)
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
            ``{predicted, skipped}``: how many images got a file (those an earlier attempt finished
            included), and the ids of the unreadable ones.
        """
        target = self.out_dir / name
        kept = _common.kept_outputs(target, [str(item["id"]) for item in items])
        skipped: list[str] = []
        predicted = 0
        for number, item in enumerate(items):
            if session.cancelled():
                break
            if str(item["id"]) not in kept:
                image = self.open_image(item, session)
                if image is None:
                    skipped.append(str(item["id"]))
                    continue
                _common.save_npz(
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
        self.size = SELF_CHECK_CELLS * self.patch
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
