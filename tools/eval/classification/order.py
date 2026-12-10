"""Offline evaluation of the "Most useful first" order: how many labels does it save against a random order?

A person labels the images of a project in some order and the model learns again after every few labels.
This harness replays that loop on real images (the cached embeddings of a project, see ``data.py``) with
the app's own head (``head_fit.fit``, ``auto``) and the app's own order (``ml/embeddings/ranking.py``), and
compares five ways of choosing the next ``ROUND`` images to label:

- **random**: a random order (the baseline; import order is as good as random when the files are shuffled).
- **margin**: the lowest margins of the current model first (random before the first model).
- **entropy**: the highest entropy of the softmax of the scores at ``TEMPERATURE`` first (random before the
  first model).
- **k-center**: farthest-first traversal from the labelled images, with or without a model.
- **mix**: the shipped order, ``ranking.most_useful_order`` as ``learn.useful_order`` calls it (k-center
  before the first model, then Don't know and low margins spread in blocks, picked among the next ``POOL``
  of the ranking in the first rounds and the next ``BLOCK`` from the third, with ``AT_RANDOM`` images of each
  block drawn at random by ``ranking.draws_of``).

Protocol per seed: a random group-aware reference (``TEST_SHARE`` of the near-duplicate groups) that is never
chosen from; every arm starts with no label and labels ``ROUND`` images per round (the true class is the
answer, as if a person labelled them), the model learns again after each round, up to ``PER_CLASS`` labels per
class on average (or the whole pool). Measures: the macro-F1 on the reference after each round (mean over the
seeds), the labels each arm needs to reach the macro-F1 random reaches with ``REFERENCE_LABELS`` labels
(linear interpolation between rounds; the saving is against the labels random itself first reaches it at), the
worst difference to random at any round, and the precision of
Likely on the reference at the end (the picks bias the examples, so the calibration is checked again).

Decision rule (fixed before running): the order ships when it needs at least ``SHIP_SAVING`` (15%) fewer
labels than random to reach the same macro-F1 on at least 2 of 3 datasets.

Usage::

    python -m tools.eval.classification.order --workspace <home> --project p0001 [--project p0002] [--out \
        table.md]
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import LIKELY, Model
from continuous_learning.ml.embeddings.ranking import draws_of, most_useful_order, pool_of, spread_order
from tools.eval.classification.data import EvalData, load_project, split_groups, write_table

SEEDS = (0, 1, 2, 3, 4)
ARMS = ("random", "margin", "entropy", "k-center", "mix")
ROUND = 10  # labels between two learnings
PER_CLASS = 20  # labels per class on average at the end of a run
REFERENCE_LABELS = 100  # random's macro-F1 at this many labels is the target (half the budget when smaller)
TEMPERATURE = 0.1  # of the softmax of the entropy arm (the scores are not probabilities)
SHIP_SAVING = 0.15
SMALLEST_CLASS = 10  # a "class" with fewer images is a stray file (Magnetic Tile has two at its root)


@dataclass(frozen=True)
class Run:
    """One arm on one seed.

    Attributes:
        labels: the labels after each round.
        macro_f1: the macro-F1 on the reference after each round.
        likely_right: Likely answers on the reference that are right, at the end.
        likely_total: Likely answers on the reference, at the end.
    """

    labels: list[int]
    macro_f1: list[float]
    likely_right: int
    likely_total: int


def without_small_classes(data: EvalData, smallest: int = SMALLEST_CLASS) -> EvalData:
    """Leave out the images of a class with too few images (stray files at the root of a dataset folder).

    Args:
        data: the embedded images.
        smallest: the fewest images a class must have to stay.

    Returns:
        The data without those images.
    """
    counts = Counter(data.truth)
    keep = [row for row, name in enumerate(data.truth) if counts[name] >= smallest]
    return EvalData(
        data.name,
        [data.ids[row] for row in keep],
        data.vectors[keep],
        [data.truth[row] for row in keep],
        [data.groups[row] for row in keep],
    )


def macro_f1(truth: np.ndarray, answer: np.ndarray, classes: int) -> float:
    """Compute the macro-F1 over the classes of the truth (a class never answered counts as 0).

    Args:
        truth: the class index of each image.
        answer: the answered class index (-1 for no answer).
        classes: the number of classes.

    Returns:
        The macro-F1.
    """
    scores = []
    for index in range(classes):
        if not np.any(truth == index):
            continue
        right = float(np.sum((truth == index) & (answer == index)))
        scores.append(2.0 * right / float(np.sum(truth == index) + np.sum(answer == index)))
    return float(np.mean(scores)) if scores else 0.0


def fit_or_none(data: EvalData, labeled: list[int]) -> Model | None:
    """Learn from the labelled images, as the app does.

    Args:
        data: the embedded images.
        labeled: the labelled rows.

    Returns:
        The model, or None while fewer than two classes have examples.
    """
    if len({data.truth[row] for row in labeled}) < 2:
        return None
    return fit(data.vectors[labeled], [data.truth[row] for row in labeled])


def entropy_of(scores: np.ndarray, temperature: float = TEMPERATURE) -> np.ndarray:
    """Give the entropy of the softmax of each row of scores.

    Args:
        scores: ``(m, classes)``.
        temperature: the softmax temperature.

    Returns:
        ``(m,)`` entropies.
    """
    shifted = (scores - scores.max(axis=1, keepdims=True)) / temperature
    weights = np.exp(shifted)
    probability = weights / weights.sum(axis=1, keepdims=True)
    return np.asarray(-np.sum(probability * np.log(np.clip(probability, 1e-12, None)), axis=1))


def choose(
    arm: str,
    data: EvalData,
    model: Model | None,
    labeled: list[int],
    candidates: np.ndarray,
    rng: np.random.Generator,
    round_number: int = 1,
) -> list[int]:
    """Pick the next images to label with one arm.

    Args:
        arm: one of ``ARMS``.
        data: the embedded images.
        model: the current model, or None.
        labeled: the labelled rows.
        candidates: the rows nobody labelled yet (outside the reference).
        rng: the random draws of this run.
        round_number: the number of the current model (its version), as the app gives it to the order.

    Returns:
        Up to ``ROUND`` rows.
    """
    vectors = data.vectors[candidates]
    if arm == "random" or (model is None and arm in ("margin", "entropy")):
        return [int(row) for row in rng.permutation(candidates)[:ROUND]]
    if arm == "k-center" or model is None:
        order = spread_order(vectors, data.vectors[labeled], ROUND)
        return [int(candidates[row]) for row in order[:ROUND]]
    predictions = model.predict(vectors)
    if arm == "margin":
        order = np.argsort(predictions.margin, kind="stable")
    elif arm == "entropy":
        order = np.argsort(-entropy_of(predictions.scores), kind="stable")
    else:
        groups = [data.groups[int(row)] for row in candidates]
        order = most_useful_order(
            vectors,
            data.vectors[labeled],
            predictions.margin,
            predictions.level,
            groups,
            pool=pool_of(round_number),
            limit=ROUND,
            draws=draws_of([data.ids[int(row)] for row in candidates]),
        ).rows
    return [int(candidates[row]) for row in order[:ROUND]]


def budget_of(data: EvalData, pool: int) -> int:
    """Give the labels of a run: ``PER_CLASS`` per class, at most the pool, in whole rounds.

    Args:
        data: the embedded images.
        pool: the images that may be labelled.

    Returns:
        The number of labels.
    """
    return min(PER_CLASS * len(set(data.truth)), pool) // ROUND * ROUND


def run(data: EvalData, arm: str, seed: int) -> Run:
    """Replay the labelling loop with one arm.

    Args:
        data: the embedded images.
        arm: one of ``ARMS``.
        seed: the seed of the reference and of the random draws.

    Returns:
        The learning curve.
    """
    test_mask = split_groups(data.groups, seed)
    test = np.flatnonzero(test_mask)
    pool = np.flatnonzero(~test_mask)
    names = sorted(set(data.truth))
    position = {name: index for index, name in enumerate(names)}
    truth = np.array([position[name] for name in data.truth])
    rng = np.random.default_rng(seed + 7)
    labeled: list[int] = []
    taken = np.zeros(len(data.truth), dtype=bool)
    curve: list[float] = []
    counts: list[int] = []
    model: Model | None = None
    versions = 0
    for _ in range(budget_of(data, len(pool)) // ROUND):
        picks = choose(arm, data, model, labeled, pool[~taken[pool]], rng, versions)
        labeled.extend(picks)
        taken[picks] = True
        model = fit_or_none(data, labeled)
        answer = np.full(len(test), -1)
        if model is not None:
            versions += 1
            predictions = model.predict(data.vectors[test])
            answer = np.array([position[model.classes[int(index)]] for index in predictions.top])
        curve.append(macro_f1(truth[test], answer, len(names)))
        counts.append(len(labeled))
    right = total = 0
    if model is not None:
        predictions = model.predict(data.vectors[test])
        likely = np.array([level == LIKELY for level in predictions.level], dtype=bool)
        answer = np.array([position[model.classes[int(index)]] for index in predictions.top])
        total = int(likely.sum())
        right = int((likely & (answer == truth[test])).sum())
    return Run(counts, curve, right, total)


def labels_to_reach(labels: list[int], curve: np.ndarray, target: float) -> float | None:
    """Give the labels at which a mean learning curve first reaches a macro-F1 (linear between rounds).

    Args:
        labels: the labels of each round.
        curve: the macro-F1 of each round.
        target: the macro-F1 to reach.

    Returns:
        The labels, or None when the curve never reaches it.
    """
    for index, value in enumerate(curve):
        if value >= target:
            if index == 0:
                return float(labels[0])
            before = float(curve[index - 1])
            share = (target - before) / (float(value) - before) if value > before else 1.0
            return labels[index - 1] + share * (labels[index] - labels[index - 1])
    return None


def summarise(data: EvalData, seeds: tuple[int, ...]) -> list[str]:
    """Run every arm over the seeds and give one table row per arm.

    Args:
        data: the embedded images.
        seeds: the seeds.

    Returns:
        The rows.
    """
    runs = {arm: [run(data, arm, seed) for seed in seeds] for arm in ARMS}
    labels = runs["random"][0].labels
    curves = {arm: np.mean([item.macro_f1 for item in found], axis=0) for arm, found in runs.items()}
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
        rows.append(
            f"| {data.name} | {arm} | {reference} -> {target:.3f} | {saving} | {worst:+.3f} | "
            f"{float(np.mean(curves[arm])):.3f} | {curves[arm][-1]:.3f} | {precision} |"
        )
    return rows


def main() -> None:
    """Run the evaluation and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--project", action="append", required=True)
    parser.add_argument(
        "--extractor", default=None, help="fingerprint or component:variant (for example dinov2:vitb14)"
    )
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args()
    lines = [
        "| Data | Order | Random at (labels -> macro-F1) | Labels to reach it (saving) "
        "| Worst round vs random | Mean macro-F1 | Final macro-F1 | Likely precision (answers) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for project in args.project:
        data = without_small_classes(load_project(args.workspace, project, args.extractor))
        lines.extend(summarise(data, SEEDS[: args.seeds]))
    write_table(args.out, lines)


if __name__ == "__main__":
    main()
