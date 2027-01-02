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

**Guided regions.** Each predicted image (validation and targets) also gets the masks of SAM prompted where
its patches look most like the exemplars (``_det_guided``). They reuse the decoded image, the DINOv2 tokens
and the SAM embedding its automatic regions were found with (``Family.current``), so each network reads the
image once; only an image whose regions came from the cache is read again for them.

Each region gives one box, its best class with a score from 0 to 1 (``_matching.class_scores``); a region
that is a part of a larger one of its class at the tuned threshold is left out (``_matching_nested``); the
core applies the threshold and the suppression. Progress phases: ``masks`` (SAM), ``embeddings`` (DINOv2),
``matching``. An unreadable image gives a ``bad_image`` warning and no line; the cancel is checked between
images. The same seed and inputs always give the same boxes, so a job that resumes after a restart keeps the
lines it had written for the same examples and settings and predicts only the other images
(``_common.kept_lines``).
"""

import json
import time
from functools import partial
from pathlib import Path
from typing import Any

import _common
import _det_guided
import _det_references
import _embedding
import _matching
import _matching_nested
import _sam_dino
import _sam_masks
import numpy as np

REFERENCES_JSON = "weights/references.json"
BOXES_FILE = "boxes.jsonl"
VALIDATION_FILE = "validation.boxes.jsonl"
SUPPORT_FILE = "support.boxes.jsonl"
PHASE_MASKS = "masks"
PHASE_EMBEDDINGS = "embeddings"
PHASE_MATCHING = "matching"
PHASE_PREDICT = "predict"  # the images to suggest for and those kept to measure, after the examples are read
PREDICT_PHASES = (PHASE_PREDICT, PHASE_PREDICT)
# a box family reads an image with its shorter side at the input of SAM (shares of the sides do not move)
READ_SIDE = _sam_masks.WORK_SIDE // _embedding.DRAFT_MARGIN
MAX_NEGATIVES = 4000  # negatives kept in the references (a seeded sample beyond)
MIN_SCORE = 0.01  # boxes below this score are not written
SELF_CHECK_SIZE = (48, 64)
AUTO = "auto"


def _number(value: Any) -> float | None:
    """Read a threshold parameter: a number, or None when it was left to the model (empty, None or ``auto``).

    Args:
        value: the parameter as the job spec holds it (an older run wrote ``auto`` or a number as text).

    Returns:
        The number, or None.
    """
    try:
        return None if value in (None, "", AUTO) else float(value)
    except (TypeError, ValueError):
        return None


class Family(_sam_dino.SamDino):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """The worker of ``det-matching-ntt``; ``ins_matching_ntt`` extends it to keep the masks of the regions.

    Args:
        spec: the content of ``spec.json``.
    """

    keep_masks = False  # True: ``compute_regions`` and ``guided`` also give the ``masks`` of the regions
    # the image ``regions`` read last for a prediction: ``{id, rgb, grid, found}``, taken by ``guided``
    current: dict[str, Any] | None = None

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        params: dict[str, Any] = spec.get("params") or {}
        self.points_per_side = int(params.get("points_per_side", _sam_masks.DEFAULT_POINTS_PER_SIDE))
        self.read_matching(spec)

    def read_matching(self, spec: dict[str, Any]) -> None:
        """Read what a family that matches regions with references takes from the spec (``det_owl`` too).

        Args:
            spec: the content of ``spec.json``.
        """
        params: dict[str, Any] = spec.get("params") or {}
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.top_k = int(params.get("top_k_exemplars", 5))
        self.fixed_threshold = _number(params.get("score_threshold"))
        self.fixed_nms = _number(params.get("nms_iou"))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.cache = Path(str(self.inputs["cache"])) if self.inputs.get("cache") else None
        self.stamp = _common.inputs_stamp(spec)  # the lines of an earlier attempt are kept only for it
        self.hits = 0
        self.doubtful = 0

    def cache_path(self, image_id: str) -> Path | None:
        """Give where the regions of an image are kept.

        Args:
            image_id: the image.

        Returns:
            The file, or None without a cache folder.
        """
        return None if self.cache is None else self.cache / f"{image_id}.npz"

    def cached(self, image_id: str) -> bool:
        """Tell whether the regions of an image are in the cache (an earlier attempt or job found them).

        Args:
            image_id: the image.

        Returns:
            True when its file is there.
        """
        target = self.cache_path(image_id)
        return target is not None and target.is_file()

    def picture(self, path: str) -> np.ndarray:
        """Decode an image for the networks, at a reduced scale when only boxes come out of it.

        SAM and DINOv2 squash the image to their input, and every box is kept as shares of the sides, so a
        large photo is read at a draft scale and shrunk until its shorter side is ``WORK_SIDE``
        (``_embedding.shrink``): the masks found on it cost what they cost on a small photo. A family that
        keeps the masks of the regions (``keep_masks``) reads every pixel, as its masks have the size of the
        image.

        Args:
            path: the file.

        Returns:
            uint8 ``(H, W, 3)``.

        Raises:
            OSError: if the file cannot be read.
        """
        if self.keep_masks:
            return np.asarray(_embedding.decode(path))
        return np.asarray(_embedding.shrink(_embedding.decode(path, READ_SIDE), READ_SIDE))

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
            max_side=None if self.keep_masks else _sam_masks.WORK_SIDE,  # the boxes and tokens need no more
        )
        shape = (int(grid.shape[0]), int(grid.shape[1]))
        vectors = [_matching.pool(grid, _matching.mask_weights(mask, shape)) for mask in masks["masks"]]
        boxes = [_det_guided.relative_box(box, height, width) for box in masks["boxes"]]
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
        self.current = None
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
            rgb = self.picture(str(item["path"]))
        except _embedding.UNREADABLE as error:
            _common.warn_unreadable(session, image_id, error)
            return None
        self.load()
        height, width = int(rgb.shape[0]), int(rgb.shape[1])
        found = self.embedding(image_id, rgb, boxes is not None)
        grid = self.dino.patches(rgb)
        if boxes is None:  # a predicted image: its guided regions take what was read here
            self.current = {"id": image_id, "rgb": rgb, "grid": grid, "found": found}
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
        kept = sum(self.cached(str(line["image_id"])) for line in lines)  # their masks are not found again
        session.progress(PHASE_EMBEDDINGS, 0, len(lines), kept=kept)  # shown while the first is read
        for number, line in enumerate(lines):
            if session.cancelled():
                return None
            objects, boxes, drawn = self.support_objects(line, index)
            found = self.regions(line, session, boxes, drawn)
            session.progress(PHASE_EMBEDDINGS, number + 1, len(lines), kept=kept)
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
        tuned = _matching.tune(support, self.fixed_threshold, self.fixed_nms)
        bank.threshold = float(tuned["score_threshold"])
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
        predicted = self.predict_file(
            bank, list(self.inputs.get("predict") or []), BOXES_FILE, session, PREDICT_PHASES
        )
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
        _det_references.write_support(self.out_dir / SUPPORT_FILE, bank, support, MIN_SCORE)

    def write_references(self, bank: _matching.Bank, tuned: dict[str, float]) -> None:
        """Write the artefact: ``references.json`` (readable) and ``references.npz`` (the vectors).

        Args:
            bank: the exemplars and negatives.
            tuned: the tuned threshold and NMS IoU.
        """
        _det_references.write_references(self.out_dir / REFERENCES_JSON, bank, tuned, self.settings())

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
        bank = _det_references.read_bank(weights)
        result = self.predict_file(
            bank, list(self.inputs.get("predict") or []), BOXES_FILE, session, PREDICT_PHASES
        )
        return {**result, "cache_hits": self.hits, "predict_seconds": round(time.monotonic() - started, 3)}

    def guided(self, item: dict[str, Any], exemplars: np.ndarray) -> dict[str, np.ndarray]:
        """Find the masks of SAM prompted where the patches of an image look most like the exemplars.

        Args:
            item: ``{id, path}``.
            exemplars: the exemplar embeddings ``(E, D)``.

        Returns:
            ``{boxes (G, 4) relative, vectors (G, D)}``; empty when nothing is prompted or the image cannot be
            read (``regions`` already warned about it). The image, tokens and SAM embedding that ``regions``
            kept for the same image are used (and let go) instead of being computed again.
        """
        empty: dict[str, np.ndarray] = _det_guided.empty_regions(int(exemplars.shape[1]))
        read, self.current = self.current, None
        if exemplars.shape[0] == 0:
            return empty
        if read is None or read["id"] != str(item["id"]):
            try:
                rgb = self.picture(str(item["path"]))
            except _embedding.UNREADABLE:
                return empty
            self.load()
            read = {"rgb": rgb, "grid": self.dino.patches(rgb), "found": None}
        rgb, grid = read["rgb"], read["grid"]
        points = _matching.guided_points(grid, exemplars)
        if not points.shape[0]:
            return empty
        found = read["found"] if read["found"] is not None else self.embedding(str(item["id"]), rgb, False)
        size = (int(rgb.shape[0]), int(rgb.shape[1]))
        prompted: dict[str, np.ndarray] = _det_guided.prompted_regions(
            self.sam, found, grid, points, exemplars, size, self.keep_masks
        )
        return prompted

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
        both: dict[str, np.ndarray] = _det_guided.joined(
            regions, self.guided(item, exemplars), self.keep_masks
        )
        return both

    def predict_file(
        self,
        bank: _matching.Bank,
        items: list[dict[str, Any]],
        name: str,
        session: Any,
        phases: tuple[str, str] = (PHASE_MASKS, PHASE_MATCHING),
    ) -> dict[str, Any]:
        """Predict images into one ``boxes.jsonl`` file, one line per image that could be read.

        The lines an earlier attempt of the job wrote for the same references are kept
        (``_common.kept_lines``) and their images are not predicted again; each line goes to the disk as soon
        as it is written.

        Args:
            bank: the references.
            items: ``[{id, path}]``.
            name: the file name in the output folder.
            session: the protocol session.
            phases: the phases its progress names, once the masks of an image are found and once it is
                matched (the checking pass of a fit names both steps; the images to suggest for: ``predict``).

        Returns:
            ``{predicted, skipped}``; ``predicted`` counts the lines an earlier attempt finished.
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
                    session.progress(phases[1], number + 1, len(items), kept=len(kept))
                    continue
                found = self.regions(item, session)
                session.progress(phases[0], number + 1, len(items), kept=len(kept))
                if found is None:
                    skipped.append(str(item["id"]))
                    continue
                regions = self.with_guided(item, found[0], bank.vectors)
                best, scores = _matching.class_scores(regions["vectors"], bank, self.top_k)
                parts = _matching_nested.left_out(regions["boxes"], best, scores, bank.threshold)
                boxes = [
                    {
                        "bbox": [round(float(value), 6) for value in regions["boxes"][row]],
                        "class": bank.classes[int(best[row])],
                        "score": round(float(scores[row]), 6),
                    }
                    for row in range(len(best))
                    if best[row] >= 0
                    and scores[row] >= MIN_SCORE
                    and regions["boxes"][row][2] > 0
                    and row not in parts
                ]
                out.write(json.dumps({"image_id": item["id"], "boxes": boxes}) + "\n")
                out.flush()  # a stop keeps this image done
                predicted += 1
                session.progress(phases[1], number + 1, len(items), kept=len(kept))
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
