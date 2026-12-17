"""The worker of the region families that prompt SAM 2.1 from DINOv2 matches (GF-SAM and Matcher).

Nothing is trained. ``fit`` chooses the shots of every class (``shots`` support images with the class, a large
region first, then the most unlike, ``_shots``), keeps their DINOv2 patch tokens and the share of each patch
their mask covers in ``out/weights/prompts.npz``, scores each support image the levels can count (marked
complete or with a class marked absent) into ``support.regions/`` with shots that never hold that image, then
predicts ``validation.regions/`` and ``regions/``. ``predict`` predicts ``regions/`` with the shots of
``inputs.weights``.

For each image SAM 2.1 encodes it once and DINOv2 gives its patch tokens before the last norm (as the method
reads them) at ``RESOLUTION`` pixels; then each class is found on its own from its shots (``_gfsam.segment``,
or ``_matcher.segment`` for ``sem-matching-matcher``), so the cost grows with the number of classes. The
region of a class is written as ``region_probs`` on a ``_gfsam.WORK`` square grid: inside the region ``0.5 +
0.5 * score`` (the mean similarity to the shots of the masks that cover the pixel, for Matcher the score of
the best mask that covers it), outside it below 0.5 (``OUTSIDE`` times the positive mean similarity), so the
threshold of every class is 0.5.

Spec (written by the server): ``component.sam`` and ``component.dino`` (the variant and its cached weights,
downloaded with consent: the worker never downloads), ``family``, ``params`` (``shots``; ``max_points`` for
GF-SAM; ``merge`` and ``merge_threshold`` for Matcher), ``inputs.classes``, ``inputs.dataset`` (``fit``: the
dataset view, masks as PNG paths, polygons also read), ``inputs.validation`` and ``inputs.predict`` (``[{id,
path}]``), ``inputs.weights`` (``predict``), ``inputs.sam_cache`` (the SAM embeddings of the support images),
``device``, ``seed``, ``out_dir``. ``spec["test"]["fake"]`` (tests only) swaps both networks for the tiny
NumPy ones of ``sam`` and ``det_matching``; ``spec["test"]["random_weights"]`` builds the real networks
without weights.
"""

import time
import zlib
from functools import partial
from pathlib import Path
from typing import Any

import _common
import _dino_patches
import _embedding
import _gfsam
import _mask_view
import _matcher
import _sam_adapters
import _shots
import numpy as np
from PIL import Image, UnidentifiedImageError

PROMPTS_FILE = "weights/prompts.npz"
REGIONS = "regions"
SUPPORT = f"support.{REGIONS}"
PHASE_SUPPORT = "support"
PHASE_PREDICT = "predict"
RESOLUTION = 518  # the DINOv2 input of the method: a 37 x 37 grid of patches
DEFAULT_SHOTS = 1
THRESHOLD = 0.5
OUTSIDE = 0.49  # the most a pixel outside the region scores, so it stays below the threshold
SELF_CHECK_SIZE = (48, 64)
DECODE_BATCH = 32  # prompts SAM decodes at once
MATCHER = "sem-matching-matcher"

Prompts = dict[int, list[tuple[Any, np.ndarray]]]


class PrenormDino(_dino_patches.DinoAdapter):  # type: ignore[misc]  # a neighbour module, not on the path of mypy
    """DINOv2 through timm, giving the patch tokens before the last norm (``x_prenorm`` upstream).

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        super().__init__(spec)
        self.size = RESOLUTION
        self.kept: list[Any] = []

    def keep(self, module: Any, inputs: tuple[Any, ...], output: Any) -> None:
        """Keep the input of the last norm (a forward hook).

        Args:
            module: the norm.
            inputs: its inputs.
            output: its output (unused).
        """
        self.kept.append(inputs[0])

    def load(self) -> None:
        """Build the network and hook its last norm."""
        super().load()
        self.model.norm.register_forward_hook(self.keep)

    def patches(self, rgb: np.ndarray) -> np.ndarray:
        """Give the token grid of an image, before the last norm.

        Args:
            rgb: uint8 ``(H, W, 3)``.

        Returns:
            float32 ``(RESOLUTION / 14, RESOLUTION / 14, D)``.
        """
        self.kept.clear()
        super().patches(rgb)
        tokens = self.kept[-1].float()
        self.kept.clear()
        grid = tokens[0, int(getattr(self.model, "num_prefix_tokens", 1)) :].cpu().numpy()
        side = int(round(np.sqrt(grid.shape[0])))
        result: np.ndarray = grid.reshape(side, side, -1).astype(np.float32)
        return result


def work_mask(mask: np.ndarray) -> np.ndarray:
    """Bring a mask of the image to the working grid (the image squashed).

    Args:
        mask: bool ``(H, W)``.

    Returns:
        bool ``(WORK, WORK)``.
    """
    result: np.ndarray = _gfsam.centres(mask, _gfsam.WORK)
    return result


def plane(found: _gfsam.Found) -> np.ndarray:
    """Turn the region of a class into its probability plane.

    Args:
        found: what the method found.

    Returns:
        float32 ``(WORK, WORK)``: at least 0.5 inside the region, below 0.5 outside.
    """
    inside = 0.5 + 0.5 * np.clip(found.score, 0.0, 1.0)
    outside = OUTSIDE * np.clip(found.prior, 0.0, 1.0)
    result: np.ndarray = np.where(found.mask, inside, outside).astype(np.float32)
    return result


class Family:
    """The worker of the region families that prompt SAM from DINOv2 matches.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        params: dict[str, Any] = spec.get("params") or {}
        self.shots = int(params.get("shots", DEFAULT_SHOTS))
        self.max_points = int(params.get("max_points", _gfsam.MAX_POINTS))
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.matcher = spec.get("family") == MATCHER
        defaults = _matcher.Settings()
        self.settings = _matcher.Settings(
            merge=int(params.get("merge", defaults.merge)),
            merge_threshold=float(params.get("merge_threshold", defaults.merge_threshold)),
        )
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.sam_cache = Path(str(self.inputs["sam_cache"])) if self.inputs.get("sam_cache") else None
        components: dict[str, Any] = spec.get("component") or {}
        fake = bool((spec.get("test") or {}).get("fake"))
        sam_spec = {**spec, "component": components.get("sam") or {}}
        self.sam: _sam_adapters.FakeAdapter | _sam_adapters.Sam2Adapter = (
            _sam_adapters.FakeAdapter(sam_spec) if fake else _sam_adapters.Sam2Adapter(sam_spec)
        )
        self.dino: _dino_patches.FakeDino | PrenormDino = (
            _dino_patches.FakeDino(spec) if fake else PrenormDino(spec)
        )
        self.paths: dict[str, str] = {}
        self.tokens: dict[str, np.ndarray] = {}
        self.loaded = False

    def load(self) -> None:
        """Build both networks once."""
        if not self.loaded:
            self.sam.load()
            self.dino.load()
            self.loaded = True

    def open_rgb(self, item: dict[str, Any], session: Any, warn: bool = True) -> np.ndarray | None:
        """Decode one image, with a ``bad_image`` warning when it cannot be read.

        Args:
            item: ``{id, path}`` or a line of the dataset view (``image_id``, ``path``).
            session: the protocol session.
            warn: give the warning (False for an image already reported).

        Returns:
            uint8 ``(H, W, 3)``, or None.
        """
        image_id = str(item.get("id") or item.get("image_id"))
        try:
            return np.asarray(_embedding.decode(str(item["path"])))
        except (OSError, ValueError, UnidentifiedImageError, Image.DecompressionBombError) as error:
            if warn:
                session.warning("bad_image", f"cannot read {image_id}: {error}", {"image": image_id})
            return None

    def candidates(self, lines: list[dict[str, Any]], session: Any) -> _shots.Candidates:
        """Read the support images that can be a shot of each class.

        Args:
            lines: the dataset view.
            session: the protocol session.

        Returns:
            Class position to its candidates (the images with pixels of the class), each holding the image id
            and its mask on the working grid.
        """
        found: _shots.Candidates = {}
        for number, line in enumerate(lines):
            if session.cancelled():
                break
            rgb = self.open_rgb(line, session)
            if rgb is None:
                continue
            image_id = str(line["image_id"])
            self.paths[image_id] = str(line["path"])
            picture = Image.fromarray(rgb)
            labels = _mask_view.class_map(line, self.classes, picture.size)
            look = _shots.thumbnail(picture)
            for position in range(len(self.classes)):
                pool = found.setdefault(position, [])
                mask = work_mask(labels == position + 1)
                if mask.any() and len(pool) <= _shots.MAX_CANDIDATES:
                    pool.append(_shots.Candidate(image_id, image_id, mask, look, float(mask.mean())))
            session.progress("prompts", number + 1, len(lines))
        return found

    def shot_tokens(self, shot: Any) -> np.ndarray:
        """Give the patch tokens of a shot: kept in the artefact, or computed once per support image.

        Args:
            shot: the tokens themselves, or the id of a support image.

        Returns:
            float32 ``(g, g, D)``.
        """
        if isinstance(shot, np.ndarray):
            return shot.astype(np.float32)
        if shot not in self.tokens:
            self.load()
            tokens = self.dino.patches(np.asarray(_embedding.decode(self.paths[shot])))
            self.tokens[shot] = tokens.astype(np.float16).astype(np.float32)  # as the artefact keeps them
        return self.tokens[shot]

    def shot_weights(self, mask: np.ndarray, side: int) -> np.ndarray:
        """Give the share of each patch the mask of a shot covers.

        Args:
            mask: bool ``(WORK, WORK)``, or already the float shares ``(side, side)`` of the artefact.
            side: the side of the patch grid.

        Returns:
            float32 ``(side, side)``.
        """
        if mask.dtype != bool and mask.shape == (side, side):
            return mask.astype(np.float32)
        result: np.ndarray = _gfsam.shares(mask, side)
        return result

    def embedding(self, image_id: str, rgb: np.ndarray, keep: bool) -> dict[str, np.ndarray]:
        """Give the SAM embedding of an image, from the SAM cache when it is there.

        Args:
            image_id: the image.
            rgb: uint8 ``(H, W, 3)``.
            keep: write it to the SAM cache (a support image, scored again on the next learning).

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

    def decode(self, found: dict[str, np.ndarray], hw: tuple[int, int], prompts: np.ndarray) -> np.ndarray:
        """Decode prompts of positive relative points into one mask each, on the working grid.

        The low resolution logits of SAM 2.1 (256 x 256 over the squashed image) are the working grid itself.

        Args:
            found: the SAM embedding of the image.
            hw: image height and width.
            prompts: float ``(K, P, 2)`` relative ``(x, y)``.

        Returns:
            bool ``(K, WORK, WORK)``.
        """
        height, width = hw
        pixels = (prompts * np.asarray([width, height], dtype=np.float32)).astype(np.float32)
        masks = np.zeros((len(prompts), _gfsam.WORK, _gfsam.WORK), dtype=bool)
        for start in range(0, len(prompts), DECODE_BATCH):
            logits = self.sam.decode_prompts(found, hw, pixels[start : start + DECODE_BATCH])
            for offset, low in enumerate(logits):
                masks[start + offset] = work_mask(low > 0)
        return masks

    def image_probs(self, prompts: Prompts, image_id: str, rgb: np.ndarray, keep: bool) -> np.ndarray:
        """Give the class probabilities of one image.

        Args:
            prompts: class position to its shots.
            image_id: the image.
            rgb: uint8 ``(H, W, 3)``.
            keep: keep its SAM embedding (a support image).

        Returns:
            float16 ``(C, WORK, WORK)`` in 0 to 1; zeros for a class without a shot.
        """
        self.load()
        planes = np.zeros((len(self.classes), _gfsam.WORK, _gfsam.WORK), dtype=np.float32)
        if not prompts:
            return planes.astype(np.float16)
        query = self.dino.patches(rgb)
        side = int(query.shape[0])
        decode = partial(
            self.decode, self.embedding(image_id, rgb, keep), (int(rgb.shape[0]), int(rgb.shape[1]))
        )
        for position, shots in sorted(prompts.items()):
            tokens = [self.shot_tokens(shot) for shot, _ in shots]
            weights = [self.shot_weights(mask, side) for _, mask in shots]
            planes[position] = plane(self.find(position, image_id, query, tokens, weights, decode))
        result: np.ndarray = np.clip(planes, 0.0, 1.0).astype(np.float16)
        return result

    def find(
        self,
        position: int,
        image_id: str,
        query: np.ndarray,
        tokens: list[np.ndarray],
        weights: list[np.ndarray],
        decode: _gfsam.Decode,
    ) -> _gfsam.Found:
        """Find the region of one class on one image with the method of the family.

        Matcher draws its centres and prompts from a generator seeded by the seed, the class and the image, so
        an image gets the same region in ``fit`` and in ``predict``.

        Args:
            position: the class.
            image_id: the image.
            query: the patch tokens of the image.
            tokens: per shot, its patch tokens.
            weights: per shot, the share of each patch its mask covers.
            decode: SAM on this image.

        Returns:
            What the method found.
        """
        if not self.matcher:
            found: _gfsam.Found = _gfsam.segment(query, tokens, weights, decode, self.max_points)
            return found
        rng = np.random.default_rng([self.seed, position, zlib.crc32(image_id.encode("utf-8"))])
        matched: _gfsam.Found = _matcher.segment(query, tokens, weights, decode, rng, self.settings)
        return matched

    def save_prompts(self, prompts: Prompts) -> None:
        """Write the shots, the artefact: their tokens and the share of each patch their mask covers.

        Args:
            prompts: class position to its shots.
        """
        target = self.out_dir / PROMPTS_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {"classes": np.array(self.classes, dtype="U32")}
        for position, shots in prompts.items():
            tokens = np.stack([self.shot_tokens(shot) for shot, _ in shots])
            arrays[f"tokens_{position}"] = tokens.astype(np.float16)
            arrays[f"weights_{position}"] = np.stack(
                [self.shot_weights(mask, int(tokens.shape[1])) for _, mask in shots]
            )
        _common.save_npz(target, **arrays)

    def load_prompts(self, path: Path) -> Prompts:
        """Read the shots of an artefact.

        Args:
            path: the ``prompts.npz`` of a ``fit``.

        Returns:
            Class position to its shots (the tokens and the shares, as arrays).
        """
        with np.load(path, allow_pickle=False) as stored:
            self.classes = [str(name) for name in stored["classes"]]
            return {
                position: list(zip(stored[f"tokens_{position}"], stored[f"weights_{position}"], strict=True))
                for position in range(len(self.classes))
                if f"tokens_{position}" in stored.files
            }

    def predict_support(
        self, prompts: Prompts, left_out: dict[str, Prompts], lines: list[dict[str, Any]], session: Any
    ) -> None:
        """Score each support image the levels can count with shots that never hold that image.

        Args:
            prompts: the shots of the version.
            left_out: each support image whose leaving out changes the shots, to the shots chosen without it.
            lines: the dataset view.
            session: the protocol session.
        """
        target = self.out_dir / SUPPORT
        chosen = [line for line in lines if _common.counts_in_levels(line)]
        kept = _common.kept_outputs(target, [str(line["image_id"]) for line in chosen])
        for number, line in enumerate(chosen):
            if session.cancelled():
                break
            image_id = str(line["image_id"])
            rgb = None if image_id in kept else self.open_rgb(line, session, warn=False)
            if rgb is not None:
                _common.save_npz(
                    target / f"{image_id}.npz",
                    classes=np.array(self.classes, dtype="U32"),
                    probs=self.image_probs(left_out.get(image_id, prompts), image_id, rgb, True),
                )
            session.progress(PHASE_SUPPORT, number + 1, len(chosen))

    def predict_folder(
        self, prompts: Prompts, items: list[dict[str, Any]], name: str, session: Any
    ) -> dict[str, Any]:
        """Predict images into one folder, one ``<id>.npz`` per image that could be read.

        Args:
            prompts: class position to its shots.
            items: ``[{id, path}]``.
            name: the folder in the output folder.
            session: the protocol session.

        Returns:
            ``{predicted, skipped}``: the images with a file (those an earlier attempt finished included) and
            the ids of the unreadable ones.
        """
        target = self.out_dir / name
        kept = _common.kept_outputs(target, [str(item["id"]) for item in items])
        skipped: list[str] = []
        predicted = 0
        for number, item in enumerate(items):
            if session.cancelled():
                break
            if str(item["id"]) not in kept:
                rgb = self.open_rgb(item, session)
                if rgb is None:
                    skipped.append(str(item["id"]))
                    continue
                _common.save_npz(
                    target / f"{item['id']}.npz",
                    classes=np.array(self.classes, dtype="U32"),
                    probs=self.image_probs(prompts, str(item["id"]), rgb, False),
                )
            predicted += 1
            session.progress(PHASE_PREDICT, number + 1, len(items))
        return {"predicted": predicted, "skipped": skipped}

    def fit(self, session: Any) -> dict[str, Any]:
        """Choose the shots, score the support leaving each image out, then the validation and the targets.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, objects, prompts, thresholds, predicted, skipped, cache_hits, train_seconds,
            predict_seconds}``; ``trained`` is false when the job was cancelled.

        Raises:
            ValueError: when no support image has a mask of any class.
        """
        started = time.monotonic()
        lines = _common.read_lines(Path(str(self.inputs["dataset"])))
        objects = sum(
            1
            for line in lines
            for item in line.get("objects") or []
            if str(item.get("class")) in self.classes
        )
        found = self.candidates(lines, session)
        if session.cancelled():
            return {"trained": False, "objects": objects}
        prompts: Prompts = _shots.pick_prompts(found, self.shots)
        if not prompts:
            raise ValueError("no image of the examples has a mask")
        left_out: dict[str, Prompts] = _shots.left_out_prompts(found, self.shots, prompts)
        found.clear()
        self.save_prompts(prompts)
        session.log(f"{sum(len(shots) for shots in prompts.values())} shots for {len(prompts)} classes")
        self.predict_support(prompts, left_out, lines, session)
        trained = time.monotonic()
        validation = self.predict_folder(
            prompts, list(self.inputs.get("validation") or []), f"validation.{REGIONS}", session
        )
        predicted = self.predict_folder(prompts, list(self.inputs.get("predict") or []), REGIONS, session)
        return {
            "trained": not session.cancelled(),
            "objects": objects,
            "prompts": sum(len(shots) for shots in prompts.values()),
            "thresholds": dict.fromkeys(self.classes, THRESHOLD),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "cache_hits": 0,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the shots of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        prompts = self.load_prompts(Path(str(self.inputs["weights"])))
        result = self.predict_folder(prompts, list(self.inputs.get("predict") or []), REGIONS, session)
        return {**result, "cache_hits": 0, "predict_seconds": round(time.monotonic() - started, 3)}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on a random image shown as its own shot: shape, range and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.classes = ["a"]
        self.load()
        height, width = SELF_CHECK_SIZE
        rgb = np.random.default_rng(0).integers(0, 256, (height, width, 3), dtype=np.uint8)
        mask = np.zeros((_gfsam.WORK, _gfsam.WORK), dtype=bool)
        mask[:, : _gfsam.WORK // 2] = True
        prompts: Prompts = {0: [(self.dino.patches(rgb), mask)]}
        first = self.image_probs(prompts, "self_check", rgb, False)
        second = self.image_probs(prompts, "self_check", rgb, False)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if first.shape == (1, _gfsam.WORK, _gfsam.WORK):
            checks.append("shape")
        if bool(np.isfinite(first).all()) and float(first.min()) >= 0 and float(first.max()) <= 1:
            checks.append("range")
        if np.array_equal(first, second):
            checks.append("determinism")
        return {"ok": len(checks) == 3, "checks": checks}
