"""The shared part of the region workers that paint a class from a few example images (NumPy and Pillow only).

A family of this kind trains nothing: the support images with their masks are the examples (the prompts) of
the network. ``Family.fit`` chooses the prompts of every class (``shots`` support images with the class, a
large region first, then the most unlike, ``choose_shots``), saves them in ``out/weights/prompts.npz``, scores
each support image the levels can count (marked complete or with a class marked absent) into
``support.regions/`` with prompts that never hold that image, then predicts ``validation.regions/`` and
``regions/``. ``Family.predict`` predicts ``regions/`` with the prompts of ``inputs.weights``.

A worker subclasses ``Family`` and gives the network: ``SIDE`` (the side the prompts are squashed to),
``GRID`` (the side of the probability file), ``load`` and ``class_planes`` (the probability of each class on
one image). The prompt images are squashed with ``RESAMPLE`` and their masks with the nearest pixel.

**Leave one out.** Each support image is painted with the prompts chosen as if it were not in the support
(``left_out_prompts``). The greedy choice keeps its picks when a candidate it did not pick is taken away, so
most images are painted with the prompts of the version; the prompts are chosen again only for an image picked
as a prompt and, in a class with more than ``MAX_CANDIDATES`` candidates, for an image whose leaving out lets
the next candidate in. A class whose only candidate the image was has no prompt for it and scores zero.

The probabilities are written on a grid of ``GRID`` x ``GRID`` cells, which the core stretches to the image.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import _common
import _embedding
import _mask_view
import numpy as np
from PIL import Image, UnidentifiedImageError

PROMPTS_FILE = "weights/prompts.npz"
REGIONS = "regions"
SUPPORT = f"support.{REGIONS}"  # the support images, each painted with prompts that do not hold it
PHASE_SUPPORT = "support"
DEFAULT_SHOTS = 1
SELF_CHECK_CLASSES = ["a"]
THRESHOLD = 0.5
MAX_CANDIDATES = 300  # support images a class chooses its prompts from (one more is kept, ``choose``)
THUMB = 16  # the side of the grey thumbnail that tells two support images apart

Prompt = tuple[np.ndarray, np.ndarray]  # a squashed image (SIDE, SIDE, 3) and its mask (SIDE, SIDE)
Prompts = dict[int, list[Prompt]]


@dataclass(frozen=True)
class Candidate:
    """A support image that can be a prompt of a class.

    Attributes:
        image_id: the support image.
        image: uint8 ``(SIDE, SIDE, 3)``, squashed.
        mask: bool ``(SIDE, SIDE)``, the pixels of the class, squashed.
        look: its thumbnail (``thumbnail``).
        area: the share of the squashed image the class covers.
    """

    image_id: str
    image: np.ndarray
    mask: np.ndarray
    look: np.ndarray
    area: float


Candidates = dict[int, list[Candidate]]


def thumbnail(image: Image.Image) -> np.ndarray:
    """Give a small grey picture that tells two images apart.

    Args:
        image: the picture.

    Returns:
        float32 ``(THUMB * THUMB,)`` with zero mean and unit length.
    """
    grey = np.asarray(image.convert("L").resize((THUMB, THUMB), Image.Resampling.BILINEAR), dtype=np.float32)
    flat = grey.reshape(-1) - float(grey.mean())
    norm = float(np.linalg.norm(flat))
    return flat / norm if norm > 0 else flat


def choose_shots(areas: list[float], looks: list[np.ndarray], shots: int) -> list[int]:
    """Choose the support images that become the prompts of a class: a large region first, then the unlike.

    Args:
        areas: the share of each candidate image the class covers.
        looks: the thumbnail of each candidate (``thumbnail``).
        shots: how many to choose.

    Returns:
        The positions of the chosen candidates, the first being the one with the largest region (a tie goes
        to the earlier one).
    """
    chosen = [int(np.argmax(areas))]
    while len(chosen) < min(shots, len(areas)):
        rest = [number for number in range(len(areas)) if number not in chosen]
        likeness = [max(float(looks[number] @ looks[other]) for other in chosen) for number in rest]
        chosen.append(rest[int(np.argmin(likeness))])
    return chosen


def choose(pool: list[Candidate], shots: int, without: str | None = None) -> list[Candidate]:
    """Choose the prompts of one class from its candidates, one support image left out when asked.

    The class chooses from its first ``MAX_CANDIDATES`` candidates; the pool keeps one more, so that leaving
    one of those out gives the pool of a support without that image.

    Args:
        pool: the candidates of the class, in the order of the dataset view (``Family.candidates``).
        shots: how many prompts the class gets (``choose_shots``).
        without: the support image that may not be a prompt, or None.

    Returns:
        The candidates chosen; none when no candidate is left.
    """
    allowed = [item for item in pool if item.image_id != without][:MAX_CANDIDATES]
    if not allowed:
        return []
    found = choose_shots([item.area for item in allowed], [item.look for item in allowed], shots)
    return [allowed[at] for at in found]


def pick_prompts(found: Candidates, shots: int) -> Prompts:
    """Choose the prompts of every class from its candidates.

    Args:
        found: class position to its candidates.
        shots: how many prompts a class gets.

    Returns:
        Class position to its ``[(image, mask)]`` prompts (a class without a candidate has none).
    """
    prompts: Prompts = {}
    for position, pool in found.items():
        chosen = choose(pool, shots)
        if chosen:
            prompts[position] = [(item.image, item.mask) for item in chosen]
    return prompts


def left_out_prompts(found: Candidates, shots: int, prompts: Prompts) -> dict[str, Prompts]:
    """Choose the prompts again without each support image whose leaving out changes them.

    Args:
        found: class position to its candidates.
        shots: how many prompts a class gets.
        prompts: the prompts of the whole support (``pick_prompts``).

    Returns:
        Each support image whose prompts differ, to the prompts chosen without it (a class whose only
        candidate it was has none); any other support image keeps ``prompts``.
    """
    changed: dict[str, Prompts] = {}
    for position, pool in found.items():
        picks = [item.image_id for item in choose(pool, shots)]
        full = len(pool) > MAX_CANDIDATES
        for item in pool[:MAX_CANDIDATES]:
            if not full and item.image_id not in picks:
                continue
            again = choose(pool, shots, item.image_id)
            if [other.image_id for other in again] == picks:
                continue
            entry = changed.setdefault(item.image_id, dict(prompts))
            if again:
                entry[position] = [(other.image, other.mask) for other in again]
            else:
                entry.pop(position, None)
    return changed


def squash_mask(mask: np.ndarray, side: int) -> np.ndarray:
    """Resize a mask to the side of the prompts.

    Args:
        mask: booleans ``(height, width)``.
        side: the side in pixels.

    Returns:
        Booleans ``(side, side)``.
    """
    picture = Image.fromarray(mask.astype(np.uint8) * 255).resize((side, side), Image.Resampling.NEAREST)
    result: np.ndarray = np.asarray(picture) > 0
    return result


def pool_to_grid(plane: np.ndarray, grid: int) -> np.ndarray:
    """Bring a probability plane to the grid of the file, by the mean of equal blocks.

    Args:
        plane: float ``(side, side)``, the side a multiple of ``grid``.
        grid: the side of the grid.

    Returns:
        float32 ``(grid, grid)``.
    """
    step = plane.shape[0] // grid
    result: np.ndarray = plane.reshape(grid, step, grid, step).mean(axis=(1, 3)).astype(np.float32)
    return result


class Family:
    """The region worker of a family that paints each class from a few examples.

    Subclasses set ``SIDE``, ``GRID``, ``RESAMPLE`` and, when the method has its own, ``THRESHOLD``, and
    implement ``load`` and ``class_planes``.

    Args:
        spec: the content of ``spec.json``.
    """

    SIDE = 448  # the side the prompts and the query are squashed to
    GRID = 224  # the side of the probability file; ``SIDE`` is a multiple of it
    RESAMPLE = Image.Resampling.BICUBIC
    COMPONENT = "dino"  # the role of the component whose ``weights`` the network reads
    THRESHOLD = THRESHOLD  # the probability a pixel needs to be of a class

    def __init__(self, spec: dict[str, Any]) -> None:
        component: dict[str, Any] = (spec.get("component") or {}).get(self.COMPONENT) or {}
        params: dict[str, Any] = spec.get("params") or {}
        self.spec = spec
        self.weights = component.get("weights")
        self.shots = int(params.get("shots", DEFAULT_SHOTS))
        self.params = params
        self.device = str(spec.get("device") or "cpu")
        self.threads = int(spec.get("threads") or 0)
        self.seed = int(spec.get("seed") or params.get("seed") or 0)
        self.random_weights = bool((spec.get("test") or {}).get("random_weights"))
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.model: Any = None

    def load(self) -> None:
        """Build the network on the device (``self.model``)."""
        raise NotImplementedError

    def class_planes(self, query: np.ndarray, prompts: Prompts, planes: np.ndarray) -> None:
        """Paint the probability of each class with a prompt on one image.

        Args:
            query: the image, uint8 ``(SIDE, SIDE, 3)``, squashed.
            prompts: class position to its prompts (at least one class).
            planes: float32 ``(classes, GRID, GRID)`` to fill; a class without a prompt stays zero.
        """
        raise NotImplementedError

    def squash(self, image: Image.Image) -> np.ndarray:
        """Resize a picture to the side of the prompts, the whole picture, nothing cropped.

        Args:
            image: the picture.

        Returns:
            uint8 ``(SIDE, SIDE, 3)``.
        """
        return np.asarray(image.resize((self.SIDE, self.SIDE), self.RESAMPLE), dtype=np.uint8)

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

    def candidates(self, lines: list[dict[str, Any]], session: Any) -> Candidates:
        """Read the support images that can be a prompt of each class.

        Args:
            lines: the dataset view.
            session: the protocol session.

        Returns:
            Class position to its candidates (the images with a mask of the class), at most
            ``MAX_CANDIDATES + 1`` each, in the order of the dataset view.
        """
        found: Candidates = {}
        for number, line in enumerate(lines):
            if session.cancelled():
                break
            image = self.open_image(line, session)
            if image is None:
                continue
            labels = _mask_view.class_map(line, self.classes, image.size)
            squashed = self.squash(image)
            look = thumbnail(image)
            for position in range(len(self.classes)):
                mask = labels == position + 1
                pool = found.setdefault(position, [])
                if mask.any() and len(pool) <= MAX_CANDIDATES:
                    small = squash_mask(mask, self.SIDE)
                    pool.append(Candidate(str(line["image_id"]), squashed, small, look, float(small.mean())))
            session.progress("prompts", number + 1, len(lines))
        return found

    def choose_prompts(self, lines: list[dict[str, Any]], session: Any) -> Prompts:
        """Choose the prompts of every class from the support.

        Args:
            lines: the dataset view.
            session: the protocol session.

        Returns:
            Class position to its ``[(image, mask)]`` prompts (a class without a mask has none).
        """
        return pick_prompts(self.candidates(lines, session), self.shots)

    def save_prompts(self, prompts: Prompts) -> None:
        """Write the prompts, the artefact of a version.

        Args:
            prompts: class position to its prompts.
        """
        target = self.out_dir / PROMPTS_FILE
        target.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, Any] = {"classes": np.array(self.classes, dtype="U32")}
        for position, shots in prompts.items():
            arrays[f"images_{position}"] = np.stack([image for image, _ in shots])
            arrays[f"masks_{position}"] = np.stack([mask for _, mask in shots])
        np.savez(target, **arrays)

    def predict_support(
        self, prompts: Prompts, left_out: dict[str, Prompts], lines: list[dict[str, Any]], session: Any
    ) -> None:
        """Paint each support image the levels can count with prompts that never hold that image.

        Only the images marked complete or with a class marked absent are painted
        (``_common.counts_in_levels``): the core counts a guess nowhere else. Each gets
        ``support.regions/<image id>.npz``, the format of ``regions/``.

        Args:
            prompts: the prompts of the version.
            left_out: each support image whose leaving out changes the prompts, to the prompts chosen without
                it (``left_out_prompts``).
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
            image = None if image_id in kept else self.open_image(line, session, warn=False)
            if image is not None:
                _common.save_npz(
                    target / f"{image_id}.npz",
                    classes=np.array(self.classes, dtype="U32"),
                    probs=self.image_probs(left_out.get(image_id, prompts), image),
                )
            session.progress(PHASE_SUPPORT, number + 1, len(chosen))

    def fit(self, session: Any) -> dict[str, Any]:
        """Choose the prompts, paint the support leaving each image out, then the validation and the targets.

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
        prompts = pick_prompts(found, self.shots)
        if not prompts:
            raise ValueError("no image of the examples has a mask")
        left_out = left_out_prompts(found, self.shots, prompts)
        found.clear()  # the candidates that are no prompt are not needed any more
        self.save_prompts(prompts)
        session.log(f"{sum(len(shots) for shots in prompts.values())} prompts for {len(prompts)} classes")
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
            "thresholds": dict.fromkeys(self.classes, self.THRESHOLD),
            "predicted": validation["predicted"] + predicted["predicted"],
            "skipped": validation["skipped"] + predicted["skipped"],
            "cache_hits": 0,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Predict ``inputs.predict`` with the prompts of ``inputs.weights``.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, cache_hits, predict_seconds}``.
        """
        started = time.monotonic()
        with np.load(str(self.inputs["weights"]), allow_pickle=False) as stored:
            self.classes = [str(name) for name in stored["classes"]]
            prompts: Prompts = {
                position: list(zip(stored[f"images_{position}"], stored[f"masks_{position}"], strict=True))
                for position in range(len(self.classes))
                if f"images_{position}" in stored.files
            }
        result = self.predict_folder(prompts, list(self.inputs.get("predict") or []), REGIONS, session)
        return {**result, "cache_hits": 0, "predict_seconds": round(time.monotonic() - started, 3)}

    def image_probs(self, prompts: Prompts, image: Image.Image) -> np.ndarray:
        """Give the class probabilities of one image.

        Args:
            prompts: class position to its prompts.
            image: the decoded image.

        Returns:
            float16 ``(C, GRID, GRID)`` in 0 to 1; zeros for a class without a prompt.
        """
        if self.model is None:
            self.load()
        planes = np.zeros((len(self.classes), self.GRID, self.GRID), dtype=np.float32)
        if prompts:
            self.class_planes(self.squash(image), prompts, planes)
        result: np.ndarray = np.clip(np.nan_to_num(planes), 0.0, 1.0).astype(np.float16)
        return result

    def predict_folder(
        self, prompts: Prompts, items: list[dict[str, Any]], name: str, session: Any
    ) -> dict[str, Any]:
        """Predict images into one folder, one ``<id>.npz`` per image that could be read.

        Args:
            prompts: class position to its prompts.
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
                    probs=self.image_probs(prompts, image),
                )
            predicted += 1
            session.progress("predict", number + 1, len(items))
        return {"predicted": predicted, "skipped": skipped}

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the contract on random inputs: shape, probability range and determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, checks}``.
        """
        self.classes = list(SELF_CHECK_CLASSES)
        self.load()
        generator = np.random.default_rng(0)
        pixels = generator.integers(0, 255, (40, 40, 3), dtype=np.uint8)
        image = Image.fromarray(pixels)
        mask = np.zeros((self.SIDE, self.SIDE), dtype=bool)
        mask[:, : self.SIDE // 2] = True
        prompts: Prompts = {0: [(self.squash(image), mask)]}
        first = self.image_probs(prompts, image)
        second = self.image_probs(prompts, image)
        session.progress("self_check", 1, 1)
        checks: list[str] = []
        if first.shape == (1, self.GRID, self.GRID):
            checks.append("shape")
        if bool(np.isfinite(first).all()) and float(first.min()) >= 0 and float(first.max()) <= 1:
            checks.append("range")
        if np.array_equal(first, second):
            checks.append("determinism")
        return {"ok": len(checks) == 3, "checks": checks}
