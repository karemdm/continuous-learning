"""Offline evaluation of rejections: do they make the next learning better, and how should they be used?

A rejection says one thing about one image: "not this class here". This harness replays it on real images
(the cached embeddings of a project, see ``data.py``) with the app's own head (``head_fit.fit``, ``auto``)
and compares four ways of using it in the next learning:

- **M0** nothing (the baseline): the next version offers the same class again.
- **M1** mask: for that image only, the rejected classes are dropped and the next class is offered (the
  measure never sees it: the reference is answered without a mask, so its macro-F1 is that of M0).
- **M1+M2** anti-prototype: every class score is lowered by ``w`` times the cosine to the centroid of the
  images rejected as that class (``w`` in 0.25, 0.5, 1), then the mask.
- **M1+M3** complementary-label ridge: one extra row per rejection with target 0 on the rejected column only
  (each column solved in its primal form), then the mask.

Protocol per seed: a random group-aware reference (``TEST_SHARE`` of the near-duplicate groups); ``k``
examples per class from the rest; the other images are the pool the model suggests for. A simulated reviewer
rejects the top guess of ``R`` pool images whose guess is wrong (noise 0.2: a fifth of the rejections hit a
right guess instead). Measures: the repeat rate (share of the rejected images whose new top is the rejected
class), the accuracy of the new guess on the rejected images, the accuracy on the other pool images, the
macro-F1 on the reference as a paired difference to M0 with a group-bootstrap 95% interval
(``ml/measure/compare.py``), and the precision of Likely on the reference.

Decision rule (fixed before running): M1 ships if its repeat rate is 0 and its macro-F1 difference has a lower
bound at or above -0.005. M2 or M3 ship only if they beat M1 on macro-F1 with a lower bound above 0 on most
datasets and never lose more than 0.005; otherwise they stay out.

Usage::

    python -m tools.eval.classification.rejections --workspace <home> --project p0001 [--project p0002] \
        [--out table.md]
"""

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.ml.embeddings.head_fit import fit
from continuous_learning.ml.embeddings.heads import LIKELY, Model, level_of, top_and_margin, unit_rows
from continuous_learning.ml.measure.compare import paired_difference
from tools.eval.classification.data import EvalData, load_project, pick_support, split_groups, write_table

SEEDS = (0, 1, 2, 3, 4)
SHOTS = (5, 10, 20)
REJECTIONS = (10, 30, 100)
WEIGHTS = (0.25, 0.5, 1.0)
NOISES = (0.0, 0.2)
LOSS_LIMIT = -0.005  # the lowest macro-F1 difference a method may have (lower bound of the interval)


@dataclass(frozen=True)
class Rejected:
    """The rejections of one round.

    Attributes:
        rows: the rows of the rejected images.
        classes: the class index each one was rejected as.
    """

    rows: np.ndarray
    classes: np.ndarray


@dataclass(frozen=True)
class Outcome:
    """What one method gave in one round.

    Attributes:
        repeat: share of the rejected images whose new top is the rejected class.
        fixed: accuracy of the new guess on the rejected images whose true class is not the rejected one.
        others: accuracy on the pool images nobody rejected.
        answers: the class answered for each reference image (unmasked).
        likely_right: right Likely answers on the reference.
        likely_total: Likely answers on the reference.
    """

    repeat: float
    fixed: float
    others: float
    answers: list[str]
    likely_right: int
    likely_total: int


def reject(
    truth_index: np.ndarray, top: np.ndarray, pool: np.ndarray, count: int, noise: float, seed: int
) -> Rejected:
    """Simulate a reviewer who rejects the top guess of some pool images.

    Args:
        truth_index: the true class index of every image (-1 for a class the support does not have).
        top: the top class index of every image.
        pool: the rows the reviewer looks at.
        count: how many rejections.
        noise: the share of rejections that hit a right guess.
        seed: the seed of the draw.

    Returns:
        The rejected rows and the class each one was rejected as.
    """
    rng = np.random.default_rng(seed)
    wrong = pool[top[pool] != truth_index[pool]]
    right = pool[top[pool] == truth_index[pool]]
    noisy = min(len(right), round(noise * count))
    rows = np.concatenate([rng.permutation(wrong)[: count - noisy], rng.permutation(right)[:noisy]]).astype(
        int
    )
    return Rejected(rows, top[rows])


def masked_top(scores: np.ndarray, rejected: Rejected) -> np.ndarray:
    """Apply the M1 mask: each rejected image drops the class it was rejected as.

    Args:
        scores: ``(n, classes)`` scores of every image.
        rejected: the rejections.

    Returns:
        The top class of every image after the mask.
    """
    masked = scores.copy()
    masked[rejected.rows, rejected.classes] = -np.inf
    return np.asarray(np.argmax(masked, axis=1))


def anti_prototype_scores(
    scores: np.ndarray, vectors: np.ndarray, rejected: Rejected, weight: float
) -> np.ndarray:
    """Lower each class score by the cosine to the centroid of the images rejected as that class (M2).

    Args:
        scores: ``(n, classes)`` scores of every image.
        vectors: ``(n, dim)`` L2-normalised embeddings.
        rejected: the rejections.
        weight: ``w``.

    Returns:
        The new scores.
    """
    changed = scores.copy()
    for column in np.unique(rejected.classes):
        members = vectors[rejected.rows[rejected.classes == column]].astype(np.float64)
        centre = unit_rows(members.mean(axis=0, keepdims=True))[0]
        changed[:, column] -= weight * (vectors.astype(np.float64) @ centre)
    return changed


def complementary_ridge_scores(
    model: Model, vectors: np.ndarray, support: np.ndarray, rejected: Rejected
) -> np.ndarray:
    """Refit the ridge with one extra row per rejection, target 0 on the rejected column only (M3).

    The other columns do not see the row (their target is unobserved), so each column is its own primal ridge
    with the penalty of the model.

    Args:
        model: the model of the round (its ridge penalty and support classes are used).
        vectors: ``(n, dim)`` embeddings of every image.
        support: the support rows.
        rejected: the rejections.

    Returns:
        ``(n, classes)`` scores of every image.
    """
    lam = model.lam if model.lam is not None else 1.0
    data = vectors.astype(np.float64)
    columns = []
    for column in range(len(model.classes)):
        extra = rejected.rows[rejected.classes == column]
        rows = np.concatenate([support, extra]).astype(int)
        target = np.concatenate([(model.y == column).astype(np.float64), np.zeros(len(extra))])
        x = data[rows]
        mean_x, mean_y = x.mean(axis=0), target.mean()
        centred = x - mean_x
        gram = centred.T @ centred + lam * np.eye(x.shape[1])
        coef = np.linalg.solve(gram, centred.T @ (target - mean_y))
        columns.append(data @ coef + (mean_y - mean_x @ coef))
    return np.stack(columns, axis=1)


def outcome_of(
    scores: np.ndarray,
    model: Model,
    distance: np.ndarray,
    truth_index: np.ndarray,
    pool: np.ndarray,
    test: np.ndarray,
    rejected: Rejected,
    names: list[str],
    mask: bool = True,
) -> Outcome:
    """Measure one method from its scores (the mask is applied to the rejected images only).

    Args:
        scores: ``(n, classes)`` scores of every image.
        model: the model (its Likely threshold).
        distance: the distance of every image to its nearest examples.
        truth_index: the true class index of every image.
        pool: the rows the model suggests for.
        test: the reference rows.
        rejected: the rejections.
        names: the class names.
        mask: False for M0 (the rejected images get the same top again).

    Returns:
        The outcome.
    """
    top, margin = top_and_margin(scores)
    masked = masked_top(scores, rejected) if mask else top
    hit = rejected.classes != truth_index[rejected.rows]
    others = np.setdiff1d(pool, rejected.rows)
    levels = [
        level_of(float(distance[row]), float(margin[row]), model.distance_threshold, model.margin_threshold)
        for row in test
    ]
    likely = np.array([level == LIKELY for level in levels], dtype=bool)
    right = top[test] == truth_index[test]
    return Outcome(
        repeat=float(np.mean(masked[rejected.rows] == rejected.classes)) if len(rejected.rows) else 0.0,
        fixed=float(np.mean(masked[rejected.rows][hit] == truth_index[rejected.rows][hit]))
        if hit.any()
        else 0.0,
        others=float(np.mean(top[others] == truth_index[others])) if len(others) else 0.0,
        answers=[names[int(index)] for index in top[test]],
        likely_right=int((right & likely).sum()),
        likely_total=int(likely.sum()),
    )


def run_round(data: EvalData, seed: int, shots: int, count: int, noise: float) -> dict[str, Outcome]:
    """Learn, reject, learn again with every method, and measure.

    Args:
        data: the embedded images.
        seed: the seed of the split, the support and the reviewer.
        shots: examples per class.
        count: rejections.
        noise: share of wrong rejections.

    Returns:
        The outcome of each method by name.
    """
    test_mask = split_groups(data.groups, seed)
    test = np.flatnonzero(test_mask)
    rest = np.flatnonzero(~test_mask)
    support = pick_support(data.truth, rest, shots, seed)
    pool = np.setdiff1d(rest, support)
    model = fit(data.vectors[support], [data.truth[row] for row in support])
    names = list(model.classes)
    position = {name: index for index, name in enumerate(names)}
    truth_index = np.array([position.get(name, -1) for name in data.truth])
    predictions = model.predict(data.vectors)
    rejected = reject(truth_index, predictions.top, pool, count, noise, seed + 1000)
    base = predictions.scores
    common = (model, predictions.distance, truth_index, pool, test, rejected, names)
    found = {
        "M0": outcome_of(base, *common, mask=False),
        "M1": outcome_of(base, *common),
    }
    for weight in WEIGHTS:
        scores = anti_prototype_scores(base, data.vectors, rejected, weight)
        found[f"M1+M2 w={weight:g}"] = outcome_of(scores, *common)
    found["M1+M3"] = outcome_of(complementary_ridge_scores(model, data.vectors, support, rejected), *common)
    return found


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
        "| Data | k | R | Noise | Method | Repeat | Fixed | Others | Macro-F1 diff (95%) | Likely prec. |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for project in args.project:
        data = load_project(args.workspace, project, args.extractor)
        for shots in SHOTS:
            for count in REJECTIONS:
                for noise in NOISES:
                    lines.extend(summarise(data, shots, count, noise, SEEDS[: args.seeds]))
    write_table(args.out, lines)


def summarise(data: EvalData, shots: int, count: int, noise: float, seeds: tuple[int, ...]) -> list[str]:
    """Run the rounds of one setting over the seeds and give one table row per method.

    Args:
        data: the embedded images.
        shots: examples per class.
        count: rejections.
        noise: share of wrong rejections.
        seeds: the seeds.

    Returns:
        The rows.
    """
    rounds = [(seed, run_round(data, seed, shots, count, noise)) for seed in seeds]
    rows = []
    for method in rounds[0][1]:
        truth, base, mine, groups = [], [], [], []
        for seed, found in rounds:
            test = np.flatnonzero(split_groups(data.groups, seed))
            truth.extend(data.truth[row] for row in test)
            base.extend(found["M0"].answers)
            mine.extend(found[method].answers)
            groups.extend(f"{seed}:{data.groups[row]}" for row in test)
        diff, low, high = paired_difference(truth, base, mine, groups)
        right = sum(found[method].likely_right for _, found in rounds)
        total = sum(found[method].likely_total for _, found in rounds)
        mean = {
            key: np.mean([getattr(found[method], key) for _, found in rounds])
            for key in ("repeat", "fixed", "others")
        }
        rows.append(
            f"| {data.name} | {shots} | {count} | {noise:g} | {method} "
            f"| {mean['repeat']:.3f} | {mean['fixed']:.3f} "
            f"| {mean['others']:.3f} | {diff:+.4f} [{low:+.4f}, {high:+.4f}] | "
            f"{(right / total) if total else float('nan'):.3f} ({total}) |"
        )
    return rows


if __name__ == "__main__":
    main()
