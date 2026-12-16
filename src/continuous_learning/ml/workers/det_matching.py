"""The worker of ``det-matching-ntt``: detection by example, SAM 2.1 automatic masks and DINOv2, no training.

``run.py`` loads this module by path and builds ``Family(spec)``. The spec holds ``component.sam`` (the config
of the SAM 2.1 variant and its cached weights file) and ``component.dino`` (the timm model of the DINOv2
variant, its input size, preprocessing and cached weights file); the server downloaded both with the person's
consent, the worker never downloads anything. ``spec["test"]["fake"]`` (tests only) swaps both networks for
tiny NumPy ones with the same contract; ``spec["test"]["random_weights"]`` builds the real networks without
weights.

**Regions of an image.** SAM 2.1 encodes the image once and a grid of ``points_per_side`` points gives its
automatic masks (``_sam_masks.generate``). DINOv2 gives the dense patch tokens of the image at
``component.dino.size`` pixels; each mask becomes the mean of the tokens under it (``_matching.pool``). The
boxes of the masks and their embeddings are kept in ``inputs.cache/<image id>.npz`` when the server gives a
cache folder (its name carries the SAM variant, the points and the DINOv2 variant), so an image is never
processed twice: a new box only scores again.

**fit** (``inputs.dataset``, ``inputs.validation``, ``inputs.predict``):

1. Every support image (the dataset view) gives its regions and its **exemplars**: each box is decoded by SAM
   with the box as prompt and its mask pooled on the tokens (an empty mask falls back to the rectangle). The
   SAM embedding of a support image is kept in ``inputs.sam_cache``, so a new box on it
   only decodes.
2. The regions of the images marked complete that touch no box are the **negatives**, except the doubtful
   ones that look like the exemplars as much as they look like each other (an object nobody drew,
   ``_matching.doubtful_negatives``).
3. ``score_threshold`` and ``nms_iou`` are tuned by leave-one-image-out on the support (``_matching.tune``);
   the check set is never seen.
4. The references (exemplars, negatives, classes, tuned values, extractor) go to ``weights/references.json``
   and ``weights/references.npz``; the boxes of every support image, scored without its own exemplars and
   negatives (the leave-one-image-out of the tuning), go to ``support.boxes.jsonl`` (the core calibrates the
   levels on them too); then ``inputs.validation`` is predicted into ``validation.boxes.jsonl`` and
   ``inputs.predict`` into ``boxes.jsonl``.

**predict** loads ``inputs.weights`` (the ``references.json``) and predicts ``inputs.predict``.

**Guided regions.** The automatic masks of an image are found once and never change, so an object SAM did not
cut there could never be suggested, by any version. Each predicted image (validation and targets) also gets
the masks of SAM prompted at the patches that look most like the exemplars (``_matching.guided_points``; of
the three masks of a prompt, the most alike). They depend on the exemplars of the run, so they are not cached;
the SAM embedding of the image is computed again for them.

Each region gives one box, its best class with a score from 0 to 1 (``_matching.class_scores``); the core
applies the threshold and the suppression. Progress phases: ``masks`` (SAM), ``embeddings`` (DINOv2),
``matching``. An unreadable image gives a ``bad_image`` warning and no line; the cancel is checked between
images. The same seed and inputs always give the same boxes.
"""

import importlib
import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import _common
import _embedding
import _matching
import _sam_adapters
import _sam_masks
import numpy as np
from PIL import Image

REFERENCES_JSON = "weights/references.json"
BOXES_FILE = "boxes.jsonl"
VALIDATION_FILE = "validation.boxes.jsonl"
SUPPORT_FILE = "support.boxes.jsonl"
PHASE_MASKS = "masks"
PHASE_EMBEDDINGS = "embeddings"
PHASE_MATCHING = "matching"
DEFAULT_DINO_SIZE = 448
FAKE_GRID = 8
MAX_NEGATIVES = 4000  # negatives kept in the references (a seeded sample beyond)
MIN_SCORE = 0.01  # boxes below this score are not written
SELF_CHECK_SIZE = (48, 64)
AUTO = "auto"


class FakeDino:
    """A tiny NumPy stand-in for DINOv2: the tokens of a patch are its mean colour and a constant.

    Args:
        spec: the content of ``spec.json`` (unused).
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    def load(self) -> None:
        """Do nothing: there are no weights."""

    def patches(self, rgb: np.ndarray) -> np.ndarray:
        """Give the token grid of an image.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            float32 ``(8, 8, 4)``.
        """
        small = Image.fromarray(rgb).resize((FAKE_GRID, FAKE_GRID), Image.Resampling.BILINEAR)
        colour = np.asarray(small, dtype=np.float32) / 255.0
        return np.concatenate([colour, np.full((FAKE_GRID, FAKE_GRID, 1), 0.2, np.float32)], axis=2)


class DinoAdapter:
    """DINOv2 through timm: the patch tokens of the last block, after its norm.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get("dino") or {}
        self.model_name = str(component.get("model", "vit_small_patch14_dinov2.lvd142m"))
        self.weights = component.get("weights")
        self.size = int(component.get("size", DEFAULT_DINO_SIZE))
        self.mean = [float(value) for value in component.get("mean", [0.485, 0.456, 0.406])]
        self.std = [float(value) for value in component.get("std", [0.229, 0.224, 0.225])]
        self.interpolation = str(component.get("interpolation", "bicubic"))
        self.device = str(spec.get("device") or "cpu")
        self.seed = int(spec.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.torch: Any = None
        self.model: Any = None

    def load(self) -> None:
        """Build the network on the device.

        Raises:
            FileNotFoundError: if the weights file is missing.
        """
        self.torch = importlib.import_module("torch")
        timm = importlib.import_module("timm")
        self.torch.manual_seed(self.seed)
        options: dict[str, Any] = {"num_classes": 0, "img_size": self.size, "pretrained": False}
        if not self.random_weights:
            if not self.weights or not Path(str(self.weights)).is_file():
                raise FileNotFoundError(f"weights file not found: {self.weights}")
            options["pretrained"] = True
            options["pretrained_cfg_overlay"] = {"file": str(self.weights)}
        self.model = timm.create_model(self.model_name, **options).eval().to(self.device)

    def patches(self, rgb: np.ndarray) -> np.ndarray:
        """Give the token grid of an image.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            float32 ``(size / 14, size / 14, D)``.
        """
        pixels = _embedding.preprocess(
            Image.fromarray(rgb), self.size, self.mean, self.std, self.interpolation
        )
        torch = self.torch
        with torch.inference_mode():
            tokens = self.model.forward_features(torch.from_numpy(pixels[None]).to(self.device)).float()
        grid = tokens[0, int(getattr(self.model, "num_prefix_tokens", 1)) :].cpu().numpy()
        side = int(round(np.sqrt(grid.shape[0])))
        result: np.ndarray = grid.reshape(side, side, -1).astype(np.float32)
        return result


def relative_box(box: np.ndarray, height: int, width: int) -> list[float]:
    """Turn a pixel box ``[x0, y0, x1, y1]`` into a relative ``x, y, w, h``.

    Args:
        box: the pixel box.
        height: image height.
        width: image width.

    Returns:
        Four numbers from 0 to 1.
    """
    x0, y0, x1, y1 = (float(value) for value in box)
    return [x0 / width, y0 / height, (x1 - x0) / width, (y1 - y0) / height]


class Family:
    """The worker of ``det-matching-ntt``; ``ins_matching_ntt`` extends it to keep the masks of the regions.

    Args:
        spec: the content of ``spec.json``.
    """

    keep_masks = False  # True: ``compute_regions`` and ``guided`` also give the ``masks`` of the regions

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.points_per_side = int(params.get("points_per_side", _sam_masks.DEFAULT_POINTS_PER_SIDE))
        self.top_k = int(params.get("top_k_exemplars", 5))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.cache = Path(str(self.inputs["cache"])) if self.inputs.get("cache") else None
        self.sam_cache = Path(str(self.inputs["sam_cache"])) if self.inputs.get("sam_cache") else None
        components: dict[str, Any] = spec.get("component") or {}
        fake = bool((spec.get("test") or {}).get("fake"))
        sam_spec = {**spec, "component": components.get("sam") or {}}
        self.sam: _sam_adapters.FakeAdapter | _sam_adapters.Sam2Adapter = (
            _sam_adapters.FakeAdapter(sam_spec) if fake else _sam_adapters.Sam2Adapter(sam_spec)
        )
        self.dino: FakeDino | DinoAdapter = FakeDino(spec) if fake else DinoAdapter(spec)
        self.hits = 0
        self.doubtful = 0
        self.loaded = False

    def load(self) -> None:
        """Build both networks once."""
        if not self.loaded:
            self.sam.load()
            self.dino.load()
            self.loaded = True

    def cache_path(self, image_id: str) -> Path | None:
        """Give where the regions of an image are kept.

        Args:
            image_id: the image.

        Returns:
            The file, or None without a cache folder.
        """
        return None if self.cache is None else self.cache / f"{image_id}.npz"

    def features(self, image_id: str, rgb: np.ndarray, keep: bool) -> dict[str, np.ndarray]:
        """Give the SAM embedding of an image, from the SAM cache when it is there.

        Args:
            image_id: the image.
            rgb: uint8 ``(H, W, 3)``.
            keep: write it to the SAM cache (support images, decoded again when a box is added).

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
        if keep and target is not None:
            _sam_adapters.write_embedding(
                target, arrays, (int(rgb.shape[0]), int(rgb.shape[1])), _sam_adapters.HALF
            )
        return arrays

    def compute_regions(
        self, rgb: np.ndarray, found: dict[str, np.ndarray], grid: np.ndarray, session: Any
    ) -> dict[str, np.ndarray]:
        """Find the masks of an image and pool the tokens under each one.

        Args:
            rgb: uint8 ``(H, W, 3)``.
            found: the SAM embedding.
            grid: the DINOv2 tokens ``(rows, cols, D)``.
            session: the protocol session.

        Returns:
            ``{boxes (R, 4) relative, vectors (R, D)}``.
        """
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        masks = _sam_masks.generate(
            partial(self.sam.decode_points, found, (height, width)),
            height,
            width,
            self.points_per_side,
            cancelled=session.cancelled,
        )
        shape = (int(grid.shape[0]), int(grid.shape[1]))
        vectors = [_matching.pool(grid, _matching.mask_weights(mask, shape)) for mask in masks["masks"]]
        boxes = [relative_box(box, height, width) for box in masks["boxes"]]
        result: dict[str, np.ndarray] = {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 4),
            # kept in half precision, as the cache keeps them, so a cached image scores the same
            "vectors": np.asarray(vectors, dtype=np.float16)
            .astype(np.float32)
            .reshape(len(vectors), grid.shape[2]),
        }
        if self.keep_masks:
            result["masks"] = masks["masks"]
        return result

    def regions(
        self,
        item: dict[str, Any],
        session: Any,
        boxes: list[list[float]] | None = None,
        masks: list[np.ndarray | None] | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray] | None:
        """Give the regions of an image (cached when possible) and the embeddings of its exemplar boxes.

        Args:
            item: ``{id, path}``.
            session: the protocol session.
            boxes: the relative boxes of a support image whose exemplars are needed; None for other images.
            masks: for each of those boxes the pixels of its object, or None to decode the box with SAM.

        Returns:
            The regions and the exemplar embeddings ``(B, D)``, or None for an unreadable image (warned).
        """
        image_id = str(item["id"] if "id" in item else item["image_id"])
        target = self.cache_path(image_id)
        if boxes is None and target is not None and target.is_file():
            try:
                with np.load(target, allow_pickle=False) as stored:
                    self.hits += 1
                    kept = {"boxes": stored["boxes"], "vectors": stored["vectors"].astype(np.float32)}
                    return kept, np.zeros((0, kept["vectors"].shape[1]), dtype=np.float32)
            except (OSError, ValueError, KeyError):
                pass
        try:
            rgb = np.asarray(_embedding.decode(str(item["path"])))
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
            return None
        self.load()
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        found = self.features(image_id, rgb, boxes is not None)
        grid = self.dino.patches(rgb)
        cached = target is not None and target.is_file()
        if cached:
            assert target is not None
            with np.load(target, allow_pickle=False) as stored:
                self.hits += 1
                result = {"boxes": stored["boxes"], "vectors": stored["vectors"].astype(np.float32)}
        else:
            result = self.compute_regions(rgb, found, grid, session)
            self.store(target, result, session)
        exemplars = [
            self.exemplar(found, grid, box, height, width, None if masks is None else masks[number])
            for number, box in enumerate(boxes or [])
        ]
        vectors = np.asarray(exemplars, dtype=np.float32).reshape(len(exemplars), grid.shape[2])
        return result, vectors

    @staticmethod
    def store(target: Path | None, result: dict[str, np.ndarray], session: Any) -> None:
        """Keep the regions of an image in the cache, unless there is no cache folder or the job is cancelled.

        Args:
            target: the cache file, or None.
            result: ``{boxes, vectors}``.
            session: the protocol session.
        """
        if target is None or session.cancelled():
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        part = target.with_name(target.name + ".part")
        with part.open("wb") as handle:
            np.savez(handle, boxes=result["boxes"], vectors=result["vectors"].astype(np.float16))
        part.replace(target)

    def exemplar(
        self,
        found: dict[str, np.ndarray],
        grid: np.ndarray,
        box: list[float],
        height: int,
        width: int,
        mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Embed one exemplar: the tokens under its mask are pooled (SAM decodes a box prompt).

        Args:
            found: the SAM embedding of the image.
            grid: the DINOv2 tokens.
            box: relative ``x, y, w, h``.
            height: image height.
            width: image width.
            mask: the pixels of the object when a person drew them; None decodes the box.

        Returns:
            float32 ``(D,)``.
        """
        if mask is not None and mask.any():
            shape = (int(grid.shape[0]), int(grid.shape[1]))
            drawn: np.ndarray = _matching.pool(grid, _matching.mask_weights(mask, shape))
            return drawn
        x, y, w, h = box
        pixels = np.asarray([x * width, y * height, (x + w) * width, (y + h) * height], dtype=np.float32)
        masks, _ = self.sam.decode(
            found, (height, width), np.zeros((0, 2), np.float32), np.zeros(0, np.int32), pixels, False
        )
        mask = masks[0] if masks.shape[0] and masks[0].any() else _matching.box_mask(pixels, height, width)
        shape = (int(grid.shape[0]), int(grid.shape[1]))
        vector: np.ndarray = _matching.pool(grid, _matching.mask_weights(mask, shape))
        return vector

    def support_objects(
        self, line: dict[str, Any], index: dict[str, int]
    ) -> tuple[list[dict[str, Any]], list[list[float]], list[np.ndarray | None] | None]:
        """Read the exemplar objects of one support image.

        Args:
            line: a line of the dataset view.
            index: class id to its number.

        Returns:
            The objects of a class of the job, their relative boxes and the pixels each one has (None: boxes
            only, which SAM decodes).
        """
        objects = [
            item for item in line.get("objects") or [] if item.get("kind") == "box" and item["class"] in index
        ]
        return objects, [[float(value) for value in item["bbox"]] for item in objects], None

    def build_bank(self, session: Any) -> tuple[_matching.Bank, list[_matching.SupportImage]] | None:
        """Read the support: regions, exemplars and negatives of every image of the dataset view.

        Args:
            session: the protocol session.

        Returns:
            The bank and the support images (their regions not scored yet), or None after a cancel.
        """
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        index = {name: number for number, name in enumerate(self.classes)}
        vectors: list[np.ndarray] = []
        labels: list[int] = []
        sources: list[str] = []
        negatives: list[np.ndarray] = []
        negative_sources: list[str] = []
        support: list[tuple[dict[str, Any], dict[str, np.ndarray], np.ndarray, np.ndarray, bool]] = []
        for number, line in enumerate(lines):
            if session.cancelled():
                return None
            objects, boxes, drawn = self.support_objects(line, index)
            found = self.regions(line, session, boxes, drawn)
            session.progress(PHASE_EMBEDDINGS, number + 1, len(lines))
            if found is None:
                continue
            regions, exemplars = found
            image_id = str(line["image_id"])
            truth = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
            truth_labels = np.asarray([index[item["class"]] for item in objects], dtype=np.int64)
            for vector, label in zip(exemplars, truth_labels, strict=True):
                vectors.append(vector)
                labels.append(int(label))
                sources.append(image_id)
            complete = bool(line.get("complete"))
            if complete:
                negative = _matching.negatives_of(regions["boxes"], truth)
                negatives.extend(regions["vectors"][negative])
                negative_sources.extend([image_id] * int(negative.sum()))
            support.append((line, regions, truth, truth_labels, complete))
        dim = next((vector.shape[0] for vector in [*vectors, *negatives]), 0)
        stacked_vectors = np.asarray(vectors, dtype=np.float32).reshape(len(vectors), dim)
        stacked_neg = np.asarray(negatives, dtype=np.float32).reshape(len(negatives), dim)
        trusted = ~_matching.doubtful_negatives(stacked_neg, stacked_vectors)
        self.doubtful = int((~trusted).sum())
        stacked_neg = stacked_neg[trusted]
        negative_sources = [source for source, keep in zip(negative_sources, trusted, strict=True) if keep]
        if stacked_neg.shape[0] > MAX_NEGATIVES:
            picked = np.sort(
                np.random.default_rng(self.seed).choice(stacked_neg.shape[0], MAX_NEGATIVES, False)
            )
            stacked_neg = stacked_neg[picked]
            negative_sources = [negative_sources[item] for item in picked]
        bank = _matching.Bank(
            self.classes,
            stacked_vectors,
            np.asarray(labels, dtype=np.int64),
            sources,
            stacked_neg,
            negative_sources,
        )
        scored = []
        for line, regions, truth, truth_labels, complete in support:
            image_id = str(line["image_id"])
            best, scores = _matching.class_scores(regions["vectors"], bank.without(image_id), self.top_k)
            scored.append(
                _matching.SupportImage(
                    image_id,
                    regions["boxes"],
                    best,
                    scores,
                    truth,
                    truth_labels,
                    complete,
                    regions.get("masks"),
                )
            )
        return bank, scored

    def fit(self, session: Any) -> dict[str, Any]:
        """Build the references from the support, tune on it, then predict the validation and the targets.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, exemplars, negatives, doubtful_negatives, tuned, predicted, skipped, cache_hits,
            train_seconds, predict_seconds}``; ``trained`` is false when the job was cancelled.
        """
        started = time.monotonic()
        built = self.build_bank(session)
        if built is None:
            return {"trained": False, "predicted": 0, "skipped": []}
        bank, support = built
        tuned = _matching.tune(support)
        self.write_references(bank, tuned)
        self.write_support(bank, support)
        support.clear()  # the regions of the support images (and their masks) are not needed to predict
        session.log(
            f"{bank.vectors.shape[0]} exemplars, {bank.negatives.shape[0]} negatives; tuned threshold "
            f"{tuned['score_threshold']} and NMS IoU {tuned['nms_iou']} (F1 {tuned['f1']}); "
            f"{self.doubtful} doubtful negatives left out"
        )
        trained = time.monotonic()
        validation = self.predict_file(
            bank, list(self.inputs.get("validation") or []), VALIDATION_FILE, session
        )
        predicted = self.predict_file(bank, list(self.inputs.get("predict") or []), BOXES_FILE, session)
        return {
            "trained": not session.cancelled(),
            "exemplars": int(bank.vectors.shape[0]),
            "negatives": int(bank.negatives.shape[0]),
            "doubtful_negatives": self.doubtful,
            "tuned": tuned,
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "cache_hits": self.hits,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def write_support(self, bank: _matching.Bank, support: list[_matching.SupportImage]) -> None:
        """Write the boxes of the support images, each scored without itself, into ``support.boxes.jsonl``.

        Args:
            bank: the references (their class ids).
            support: the support images, scored leaving each one out.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with (self.out_dir / SUPPORT_FILE).open("w", encoding="utf-8") as out:
            for item in support:
                out.write(json.dumps({"image_id": item.image_id, "boxes": self.box_lines(bank, item)}) + "\n")

    @staticmethod
    def box_lines(bank: _matching.Bank, item: _matching.SupportImage) -> list[dict[str, Any]]:
        """Give the boxes of one scored support image in the format of ``boxes.jsonl``.

        Args:
            bank: the references (their class ids).
            item: the support image, scored without itself.

        Returns:
            ``[{bbox, class, score}]`` of the regions with a class, a score of at least ``MIN_SCORE`` and a
            width.
        """
        return [
            {
                "bbox": [round(float(value), 6) for value in item.boxes[row]],
                "class": bank.classes[int(item.labels[row])],
                "score": round(float(item.scores[row]), 6),
            }
            for row in range(len(item.labels))
            if item.labels[row] >= 0 and item.scores[row] >= MIN_SCORE and item.boxes[row][2] > 0
        ]

    def write_references(self, bank: _matching.Bank, tuned: dict[str, float]) -> None:
        """Write the artefact: ``references.json`` (readable) and ``references.npz`` (the vectors).

        Args:
            bank: the exemplars and negatives.
            tuned: the tuned threshold and NMS IoU.
        """
        target = self.out_dir / REFERENCES_JSON
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            target.with_suffix(".npz"),
            vectors=bank.vectors,
            labels=bank.labels,
            negatives=bank.negatives,
        )
        counts = {name: int((bank.labels == number).sum()) for number, name in enumerate(bank.classes)}
        description = {
            "classes": bank.classes,
            "exemplars": counts,
            "negatives": int(bank.negatives.shape[0]),
            "tuned": tuned,
            **self.settings(),
        }
        target.write_text(json.dumps(description, indent=2), encoding="utf-8")

    def settings(self) -> dict[str, int]:
        """Give the settings the references record besides the tuned values.

        Returns:
            ``{points_per_side, top_k_exemplars}``.
        """
        return {"points_per_side": self.points_per_side, "top_k_exemplars": self.top_k}

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the references of ``inputs.weights`` (its ``.json`` or ``.npz``).

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        weights = Path(str(self.inputs["weights"]))  # either file of the artefact names it
        description = json.loads(weights.with_suffix(".json").read_text(encoding="utf-8"))
        with np.load(weights.with_suffix(".npz"), allow_pickle=False) as stored:
            bank = _matching.Bank(
                [str(name) for name in description["classes"]],
                stored["vectors"].astype(np.float32),
                stored["labels"].astype(np.int64),
                negatives=stored["negatives"].astype(np.float32),
            )
        result = self.predict_file(bank, list(self.inputs.get("predict") or []), BOXES_FILE, session)
        return {**result, "cache_hits": self.hits, "predict_seconds": round(time.monotonic() - started, 3)}

    def guided(self, item: dict[str, Any], exemplars: np.ndarray) -> dict[str, np.ndarray]:
        """Find the masks of SAM prompted where the patches of an image look most like the exemplars.

        Args:
            item: ``{id, path}``.
            exemplars: the exemplar embeddings ``(E, D)``.

        Returns:
            ``{boxes (G, 4) relative, vectors (G, D)}``; empty when nothing is prompted or the image cannot be
            read (``regions`` already warned about it).
        """
        empty = {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "vectors": np.zeros((0, int(exemplars.shape[1])), dtype=np.float32),
        }
        if exemplars.shape[0] == 0:
            return empty
        try:
            rgb = np.asarray(_embedding.decode(str(item["path"])))
        except (OSError, ValueError, Image.DecompressionBombError):
            return empty
        self.load()
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        grid = self.dino.patches(rgb)
        points = _matching.guided_points(grid, exemplars)
        if not points.shape[0]:
            return empty
        found = self.features(str(item["id"]), rgb, False)
        shape = (int(grid.shape[0]), int(grid.shape[1]))
        boxes: list[list[float]] = []
        vectors: list[np.ndarray] = []
        chosen: list[np.ndarray] = []
        for row, col in points:
            pixel = np.asarray(
                [[(col + 0.5) / shape[1] * width, (row + 0.5) / shape[0] * height]], dtype=np.float32
            )
            masks, _ = self.sam.decode(found, (height, width), pixel, np.ones(1, np.int32), None, True)
            kept = [mask for mask in masks if mask.any()]
            if not kept:
                continue
            pooled = np.stack([_matching.pool(grid, _matching.mask_weights(mask, shape)) for mask in kept])
            best = int(
                np.argmax((pooled @ exemplars.T).max(axis=1))
            )  # of the part and the whole, the most alike
            box = np.asarray(_sam_masks.mask_box(kept[best]), dtype=np.float32)
            boxes.append(relative_box(box, height, width))
            vectors.append(pooled[best])
            chosen.append(kept[best])
        found_regions: dict[str, np.ndarray] = {
            "boxes": np.asarray(boxes, dtype=np.float32).reshape(len(boxes), 4),
            # half precision, as the cached automatic regions, so both kinds score alike
            "vectors": np.asarray(vectors, dtype=np.float16)
            .astype(np.float32)
            .reshape(len(vectors), int(grid.shape[2])),
        }
        if self.keep_masks:
            found_regions["masks"] = np.asarray(chosen, dtype=bool).reshape(len(chosen), height, width)
        return found_regions

    def with_guided(
        self, item: dict[str, Any], regions: dict[str, np.ndarray], exemplars: np.ndarray
    ) -> dict[str, np.ndarray]:
        """Add the guided regions of an image after its automatic ones.

        Args:
            item: ``{id, path}``.
            regions: the automatic regions ``{boxes, vectors}``.
            exemplars: the exemplar embeddings that place the prompts.

        Returns:
            ``{boxes, vectors}`` of both kinds.
        """
        extra = self.guided(item, exemplars)
        if not extra["boxes"].shape[0]:
            return regions
        dim = int(extra["vectors"].shape[1])
        both = {
            "boxes": np.concatenate([regions["boxes"].reshape(-1, 4), extra["boxes"]]),
            "vectors": np.concatenate([regions["vectors"].reshape(-1, dim), extra["vectors"]]),
        }
        if self.keep_masks:
            both["masks"] = np.concatenate([regions["masks"], extra["masks"]])
        return both

    def predict_file(
        self, bank: _matching.Bank, items: list[dict[str, Any]], name: str, session: Any
    ) -> dict[str, Any]:
        """Predict images into one ``boxes.jsonl`` file, one line per image that could be read.

        Args:
            bank: the references.
            items: ``[{id, path}]``.
            name: the file name in the output folder.
            session: the protocol session.

        Returns:
            ``{predicted, skipped}``.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        skipped: list[str] = []
        predicted = 0
        with (self.out_dir / name).open("w", encoding="utf-8") as out:
            for number, item in enumerate(items):
                if session.cancelled():
                    break
                found = self.regions(item, session)
                session.progress(PHASE_MASKS, number + 1, len(items))
                if found is None:
                    skipped.append(str(item["id"]))
                    continue
                regions = self.with_guided(item, found[0], bank.vectors)
                best, scores = _matching.class_scores(regions["vectors"], bank, self.top_k)
                boxes = [
                    {
                        "bbox": [round(float(value), 6) for value in regions["boxes"][row]],
                        "class": bank.classes[int(best[row])],
                        "score": round(float(scores[row]), 6),
                    }
                    for row in range(len(best))
                    if best[row] >= 0 and scores[row] >= MIN_SCORE and regions["boxes"][row][2] > 0
                ]
                out.write(json.dumps({"image_id": item["id"], "boxes": boxes}) + "\n")
                predicted += 1
                session.progress(PHASE_MATCHING, number + 1, len(items))
        return {"predicted": predicted, "skipped": skipped}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the regions of a random image: shapes, ranges and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.load()
        height, width = SELF_CHECK_SIZE
        rgb = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
        runs = []
        for _ in range(2):
            found = self.sam.encode(rgb)
            runs.append(self.compute_regions(rgb, found, self.dino.patches(rgb), session))
        first, again = runs
        checks = []
        boxes = first["boxes"]
        if boxes.ndim == 2 and boxes.shape[1] == 4 and first["vectors"].shape[0] == boxes.shape[0]:
            checks.append("shape")
        if bool(np.all((boxes >= -1e-6) & (boxes <= 1.0 + 1e-6))):
            checks.append("range")
        if np.allclose(first["vectors"], again["vectors"], atol=1e-4) and np.array_equal(
            boxes, again["boxes"]
        ):
            checks.append("determinism")
        session.progress("self_check", 1, 1)
        return {"ok": len(checks) == 3, "checks": checks}
