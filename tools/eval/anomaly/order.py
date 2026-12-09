"""Offline evaluation of "Most useful first" for the anomaly type: how many labels does it save over random?

A person labels the images of an anomaly project (Normal or a defect class) in some order and the type learns
again after every ``ROUND`` labels: the images labelled Normal are the bank. This harness replays that loop on
real images with the app's own scoring (``ml/workers/_anomaly.py``: k-NN of the DINOv2 patch tokens
against the bank, top 1% aggregation, foreground mask ``auto``), the app's own threshold and levels
(``ml/anomaly/anomaly.py``, leave-one-out by part) and the app's own order
(``ml/anomaly/anomaly_order.py``), and compares four ways of choosing the next ``ROUND`` images:

- **random**: a random order (the baseline).
- **unsure**: the image scores closest to the threshold first (random while there is no threshold).
- **k-center**: farthest-first traversal of the global embeddings from the labelled images.
- **mix**: the shipped order, ``anomaly_order.anomaly_order`` (farthest-first before a threshold, then
  looks-new and closeness to the threshold spread in blocks).

``encode`` runs the network once and keeps, per image, the patch tokens (float16), the class token (the
global embedding), the foreground mask and its shares; ``replay`` then needs no network: when an image is
labelled Normal its patches join the bank and the nearest-patch similarity of every patch of every image is
updated (also the one that leaves out the image's own part, for the leave-one-out scores).

Protocol per seed: a random group-aware reference (``TEST_SHARE`` of the parts,
``classification.data.split_groups``)
that is never chosen from; every arm starts with no label and labels ``ROUND`` images per round (the true
class is the answer) up to ``BUDGET`` (or the pool). Measures: the image AUROC on the reference after each
round (mean over the seeds), the labels each arm needs to reach the AUROC random reaches with
``REFERENCE_LABELS`` labels (the stop rule, linear between rounds as
``classification.order.labels_to_reach``), the
worst difference to random at any round, the defect images labelled at the end and the share of right Likely
answers on the reference at the end.

Decision rule (fixed before running): the order is switched on when it needs at least ``SHIP_SAVING`` (15%)
fewer labels than random to reach the same AUROC on at least 2 of 3 datasets.

Layouts read by ``encode``: KolektorSDD (``<data>/kosNN/PartN.jpg`` with ``PartN_label.bmp``; a defect when
the label has a lit pixel; the part is the folder) and Magnetic Tile (``<data>/MT_<class>/Imgs/*.jpg``;
``MT_Free`` is Normal; every image its own part).

Usage::

    python -m tools.eval.anomaly.order encode --data <set> --weights <dinov2 ViT-S/14 safetensors> \
        --out <set>.npz [--resolution 448]
    python -m tools.eval.anomaly.order replay --encoded <set>.npz [--encoded ...] [--seeds 5] [--out table.md]
"""

import argparse
import importlib
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.ml.anomaly.anomaly import ABNORMAL, Levels, auroc, calibrate_levels, level_of
from continuous_learning.ml.anomaly.anomaly_order import anomaly_order
from continuous_learning.ml.core.runner import RUN_SCRIPT
from continuous_learning.ml.embeddings.heads import LIKELY
from continuous_learning.ml.embeddings.ranking import pool_of, spread_order
from tools.eval.classification.data import split_groups, write_table
from tools.eval.classification.order import labels_to_reach

WORKERS = Path(RUN_SCRIPT).parent
sys.path.insert(0, str(WORKERS))
_anomaly = importlib.import_module("_anomaly")  # the scoring of the worker (NumPy only), next to run.py

SEEDS = (0, 1, 2, 3, 4)
ARMS = ("random", "unsure", "k-center", "mix")
ROUND = 10  # labels between two learnings
BUDGET = 100  # labels at the end of a run (at most the pool, in whole rounds)
REFERENCE_LABELS = 50  # random's AUROC at this many labels is the target (half the budget when smaller)
SHIP_SAVING = 0.15
CHUNK = 32768  # patch rows compared at a time
MODEL = "vit_small_patch14_dinov2.lvd142m"
NORMAL_FOLDER = "MT_Free"
IMAGE_EXTENSIONS = frozenset({".jpg", ".jpeg", ".png", ".bmp"})


@dataclass(frozen=True)
class Item:
    """One image of a set.

    Attributes:
        id: a short id.
        path: the file.
        abnormal: whether it is a defect image.
        group: its physical part.
    """

    id: str
    path: Path
    abnormal: bool
    group: str


@dataclass(frozen=True)
class Encoded:
    """The encoded images of a set.

    Attributes:
        name: the set.
        tokens: float32 ``(n, patches, dim)`` L2-normalised patch tokens.
        vectors: float32 ``(n, dim)`` L2-normalised global embeddings.
        masks: booleans ``(n, patches)``, the foreground mask of each image.
        shares: ``(n, 2)``, the mask shares of each image (``_anomaly.mask_shares``).
        abnormal: booleans ``(n,)``.
        groups: the part of each image.
    """

    name: str
    tokens: np.ndarray
    vectors: np.ndarray
    masks: np.ndarray
    shares: np.ndarray
    abnormal: np.ndarray
    groups: list[str]


@dataclass(frozen=True)
class Run:
    """One arm on one seed.

    Attributes:
        labels: the labels after each round.
        curve: the image AUROC on the reference after each round.
        defects: the defect images labelled at the end.
        likely_right: Likely answers on the reference that are right, at the end.
        likely_total: Likely answers on the reference, at the end.
    """

    labels: list[int]
    curve: list[float]
    defects: int
    likely_right: int
    likely_total: int


def kolektor_items(data: Path) -> list[Item]:
    """List the images of KolektorSDD: a defect when its label image has a lit pixel; the part is the folder.

    Args:
        data: the folder of the set.

    Returns:
        The images, sorted.
    """
    items = []
    for path in sorted(data.glob("*/*.jpg")):
        label = path.with_name(f"{path.stem}_label.bmp")
        lit = label.is_file() and bool(np.asarray(Image.open(label)).max() > 0)
        items.append(Item(f"{path.parent.name}/{path.stem}", path, lit, path.parent.name))
    return items


def magnetic_items(data: Path) -> list[Item]:
    """List the images of Magnetic Tile: ``MT_Free`` is Normal, every other folder a defect class.

    Args:
        data: the folder of the set.

    Returns:
        The images, sorted; each one its own part.
    """
    items = []
    for path in sorted(data.glob("MT_*/Imgs/*.jpg")):
        name = f"{path.parent.parent.name}/{path.stem}"
        items.append(Item(name, path, path.parent.parent.name != NORMAL_FOLDER, name))
    return items


def items_of(data: Path) -> list[Item]:
    """List the images of a set in one of the two layouts.

    Args:
        data: the folder of the set.

    Returns:
        The images.

    Raises:
        ValueError: if the folder is in neither layout.
    """
    if (data / NORMAL_FOLDER).is_dir():
        return magnetic_items(data)
    if any(data.glob("*/*_label.bmp")):
        return kolektor_items(data)
    raise ValueError(f"unknown layout: {data}")


def encode(items: list[Item], weights: Path, resolution: int, out: Path, threads: int) -> None:
    """Run the worker's network once and keep what the replay needs.

    Args:
        items: the images.
        weights: the DINOv2 ViT-S/14 weights file.
        resolution: the side of the input.
        out: the ``.npz`` to write.
        threads: CPU threads.

    The worker module needs torch and timm: it is loaded here, so ``replay`` runs without them.
    """
    embedding = importlib.import_module("_embedding")
    family = importlib.import_module("anomalydino").Family(
        {
            "component": {"model": MODEL, "weights": str(weights)},
            "params": {"resolution": resolution},
            "device": "cpu",
            "threads": threads,
        }
    )
    family.load()
    shape = family.grid()
    tokens, vectors, masks, shares = [], [], [], []
    for start in range(0, len(items), family.batch_size):
        batch = np.stack(
            [
                embedding.prepare(str(item.path), family.size, family.mean, family.std, family.interpolation)
                for item in items[start : start + family.batch_size]
            ]
        )
        found, whole = family.encode(batch)
        for row in found:
            mask = _anomaly.foreground_mask(row, shape)
            masks.append(mask.reshape(-1))
            shares.append(_anomaly.mask_shares(mask))
        tokens.extend(found.astype(np.float16))
        vectors.extend(whole)
        print(f"{min(start + family.batch_size, len(items))} / {len(items)}", file=sys.stderr)
    np.savez(
        out,
        name=np.asarray(out.stem),
        tokens=np.stack(tokens),
        vectors=np.stack(vectors).astype(np.float32),
        masks=np.stack(masks),
        shares=np.asarray(shares, dtype=np.float64),
        abnormal=np.asarray([item.abnormal for item in items]),
        groups=np.asarray([item.group for item in items]),
    )


def load(path: Path) -> Encoded:
    """Read an encoded set.

    Args:
        path: the ``.npz`` of ``encode``.

    Returns:
        The set, tokens as float32.
    """
    with np.load(path, allow_pickle=False) as stored:
        return Encoded(
            str(stored["name"]),
            stored["tokens"].astype(np.float32),
            stored["vectors"].astype(np.float32),
            stored["masks"].astype(bool),
            stored["shares"],
            stored["abnormal"].astype(bool),
            [str(group) for group in stored["groups"]],
        )


class Bank:
    """The nearest Normal patch of every patch of every image, updated as Normal images are labelled.

    Args:
        data: the encoded set.
    """

    def __init__(self, data: Encoded) -> None:
        self.data = data
        count, patches, _ = data.tokens.shape
        self.flat = data.tokens.reshape(count * patches, -1)
        self.best = np.full((count, patches), -1.0, dtype=np.float32)  # any bank image
        self.other = np.full((count, patches), -1.0, dtype=np.float32)  # bank images of another part
        self.owner_group = np.asarray(data.groups)
        self.normal: list[int] = []

    def add(self, row: int) -> None:
        """Put the patches of a Normal image in the bank.

        Args:
            row: the image.
        """
        count, patches = self.best.shape
        found = np.empty(count * patches, dtype=np.float32)
        bank = self.data.tokens[row].T
        for start in range(0, len(self.flat), CHUNK):
            found[start : start + CHUNK] = (self.flat[start : start + CHUNK] @ bank).max(axis=1)
        found = found.reshape(count, patches)
        np.maximum(self.best, found, out=self.best)
        other = self.owner_group != self.data.groups[row]
        self.other[other] = np.maximum(self.other[other], found[other])
        self.normal.append(row)

    def masked(self) -> bool:
        """Decide the foreground mask ``auto`` from the Normal images of the bank.

        Returns:
            Whether the mask is used.
        """
        shares = [tuple(self.data.shares[row]) for row in self.normal]
        return _anomaly.use_mask(_anomaly.MASK_AUTO, [(float(a), float(b)) for a, b in shares])

    def scores(self, rows: np.ndarray, leave_out: bool = False) -> np.ndarray:
        """Score some images against the bank (top 1% of the patch distances, in the mask when used).

        Args:
            rows: the images.
            leave_out: score each against the bank images of the other parts (the leave-one-out score).

        Returns:
            ``(len(rows),)`` image scores.
        """
        similarity = self.other if leave_out else self.best
        masked = self.masked()
        found = np.empty(len(rows))
        for index, row in enumerate(rows):
            patch = np.clip(1.0 - similarity[row], 0.0, None)
            found[index] = _anomaly.image_score(patch, self.data.masks[row] if masked else None)
        return found


def levels_of(bank: Bank, labelled: list[int], to_predict: np.ndarray) -> Levels:
    """Choose the threshold and the levels as a learning of the app does.

    Args:
        bank: the bank of the labelled Normal images.
        labelled: the labelled rows.
        to_predict: the rows nobody labelled outside the reference.

    Returns:
        The levels.
    """
    normal = np.asarray(bank.normal, dtype=int)
    defects = np.asarray([row for row in labelled if bank.data.abnormal[row]], dtype=int)
    loo = bank.scores(normal, leave_out=True) if len(set(bank.owner_group[normal])) > 1 else np.zeros(0)
    return calibrate_levels(loo.tolist(), bank.scores(defects).tolist(), bank.scores(to_predict).tolist())


def choose(
    arm: str,
    data: Encoded,
    bank: Bank,
    labelled: list[int],
    candidates: np.ndarray,
    round_number: int,
    rng: np.random.Generator,
) -> list[int]:
    """Pick the next images to label with one arm.

    Args:
        arm: one of ``ARMS``.
        data: the encoded set.
        bank: the bank of the labelled Normal images.
        labelled: the labelled rows.
        candidates: the rows nobody labelled outside the reference.
        round_number: the round (the version number the order would come from).
        rng: the random draws of this run.

    Returns:
        Up to ``ROUND`` rows.
    """
    if arm == "random":
        return [int(row) for row in rng.permutation(candidates)[:ROUND]]
    vectors = data.vectors[candidates]
    support = data.vectors[labelled].reshape(-1, vectors.shape[1])
    if arm == "k-center":
        return [int(candidates[row]) for row in spread_order(vectors, support, ROUND)[:ROUND]]
    levels = levels_of(bank, labelled, candidates) if bank.normal else None
    if arm == "unsure":
        if levels is None or levels.threshold.value is None:
            return [int(row) for row in rng.permutation(candidates)[:ROUND]]
        distance = np.abs(bank.scores(candidates) - levels.threshold.value)
        return [int(candidates[row]) for row in np.argsort(distance, kind="stable")[:ROUND]]
    if levels is None:
        return [int(candidates[row]) for row in spread_order(vectors, support, ROUND)[:ROUND]]
    scores = bank.scores(candidates)
    names = [str(row) for row in candidates]
    order = anomaly_order(
        names,
        vectors,
        scores,
        [level_of(float(value), levels)[1] for value in scores],
        levels.threshold,
        data.vectors[bank.normal],
        support,
        [data.groups[int(row)] for row in candidates],
        pool=pool_of(round_number),
        limit=ROUND,
    )
    return [int(name) for name, _ in order[:ROUND]]


def measure(bank: Bank, test: np.ndarray) -> float:
    """Give the image AUROC of the reference (0.5 without a bank).

    Args:
        bank: the bank.
        test: the reference rows.

    Returns:
        The AUROC.
    """
    if not bank.normal:
        return 0.5
    scores = bank.scores(test)
    flags = bank.data.abnormal[test]
    return auroc(scores[~flags], scores[flags])


def likely_answers(bank: Bank, labelled: list[int], pool: np.ndarray, test: np.ndarray) -> tuple[int, int]:
    """Count the Likely answers on the reference and the right ones among them.

    Args:
        bank: the bank.
        labelled: the labelled rows.
        pool: the rows outside the reference.
        test: the reference rows.

    Returns:
        ``(right, total)``.
    """
    if not bank.normal:
        return 0, 0
    to_predict = np.asarray([row for row in pool if row not in set(labelled)], dtype=int)
    levels = levels_of(bank, labelled, to_predict)
    if levels.threshold.value is None:
        return 0, 0
    right = total = 0
    for value, flag in zip(bank.scores(test), bank.data.abnormal[test], strict=True):
        side, level = level_of(float(value), levels)
        if level == LIKELY:
            total += 1
            right += int((side == ABNORMAL) == bool(flag))
    return right, total


def run(data: Encoded, arm: str, seed: int) -> Run:
    """Replay the labelling loop with one arm.

    Args:
        data: the encoded set.
        arm: one of ``ARMS``.
        seed: the seed of the reference and of the random draws.

    Returns:
        The learning curve.
    """
    test_mask = split_groups(data.groups, seed)
    test = np.flatnonzero(test_mask)
    pool = np.flatnonzero(~test_mask)
    rng = np.random.default_rng(seed + 7)
    bank = Bank(data)
    labelled: list[int] = []
    taken = np.zeros(len(data.groups), dtype=bool)
    counts: list[int] = []
    curve: list[float] = []
    for round_number in range(1, min(BUDGET, len(pool)) // ROUND + 1):
        picks = choose(arm, data, bank, labelled, pool[~taken[pool]], round_number, rng)
        for row in picks:
            if not data.abnormal[row]:
                bank.add(row)
        labelled.extend(picks)
        taken[picks] = True
        counts.append(len(labelled))
        curve.append(measure(bank, test))
    right, total = likely_answers(bank, labelled, pool, test)
    return Run(counts, curve, int(data.abnormal[labelled].sum()), right, total)


def summarise(data: Encoded, seeds: tuple[int, ...]) -> list[str]:
    """Run every arm over the seeds and give one table row per arm.

    Args:
        data: the encoded set.
        seeds: the seeds.

    Returns:
        The rows.
    """
    runs = {arm: [run(data, arm, seed) for seed in seeds] for arm in ARMS}
    labels = runs["random"][0].labels
    curves = {arm: np.mean([item.curve for item in found], axis=0) for arm, found in runs.items()}
    reference = min(REFERENCE_LABELS, labels[-1] // 2 // ROUND * ROUND)
    target = float(np.interp(reference, labels, curves["random"]))
    baseline = labels_to_reach(labels, curves["random"], target) or float(reference)
    rows = []
    for arm in ARMS:
        needed = labels_to_reach(labels, curves[arm], target)
        saving = "never" if needed is None else f"{needed:.0f} ({1.0 - needed / baseline:+.0%})"
        worst = float(np.min(curves[arm] - curves["random"]))
        right = sum(item.likely_right for item in runs[arm])
        total = sum(item.likely_total for item in runs[arm])
        precision = f"{right / total:.3f} ({total})" if total else "none"
        defects = float(np.mean([item.defects for item in runs[arm]]))
        rows.append(
            f"| {data.name} | {arm} | {reference} -> {target:.3f} | {saving} | {worst:+.3f} | "
            f"{curves[arm][-1]:.3f} | {defects:.1f} | {precision} |"
        )
    return rows


def parse(argv: list[str]) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv: the arguments.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    encoding = commands.add_parser("encode")
    encoding.add_argument("--data", type=Path, required=True)
    encoding.add_argument("--weights", type=Path, required=True)
    encoding.add_argument("--out", type=Path, required=True)
    encoding.add_argument("--resolution", type=int, default=448)
    encoding.add_argument("--threads", type=int, default=0)
    replaying = commands.add_parser("replay")
    replaying.add_argument("--encoded", type=Path, action="append", required=True)
    replaying.add_argument("--seeds", type=int, default=len(SEEDS))
    replaying.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Encode a set or replay the encoded sets and print the table.

    Args:
        argv: the arguments.

    Returns:
        The exit code.
    """
    options = parse(argv)
    if options.command == "encode":
        encode(items_of(options.data), options.weights, options.resolution, options.out, options.threads)
        return 0
    lines = [
        "| Data | Order | Random at (labels -> AUROC) | Labels to reach it (saving) | Worst round vs random "
        "| Final AUROC | Defect images labelled | Likely precision (answers) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for path in options.encoded:
        lines.extend(summarise(load(path), SEEDS[: options.seeds]))
    write_table(options.out, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
