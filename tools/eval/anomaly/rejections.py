"""Offline evaluation of rejections for the anomaly type: is a rejected image flagged again, and what moves?

A rejection says one thing about one image: "not this side here". This harness replays it on the sets
encoded by ``tools/eval/anomaly/order.py encode`` with the app's own scoring (``ml/workers/_anomaly.py``),
threshold and levels (``ml/anomaly/anomaly.py``), suggestion (``anomaly_learn.guess_of``) and mask
(``review.side_rejections`` then ``review.apply_rejections``), and compares two ways of using a rejected
"abnormal" in the next learning:

- **mask** (the app): the rejection weighs only on the suggestion of its image; the bank is the images a
  person labeled Normal.
- **bank**: the image of a rejected "abnormal" also joins the bank of Normal images (what the app never does).

Protocol per seed: a random group-aware reference (``TEST_SHARE`` of the parts,
``classification.data.split_groups``)
that is never labelled or rejected; ``LABELS`` random images of the rest are labelled (the true class is the
answer; the Normal ones are the bank) and the type learns (version 1), which suggests a side for every other
image. A simulated reviewer rejects the suggestion of ``R`` images whose side is wrong (noise 0.2: a fifth of
the rejections hit a right side instead). Then ``ROUND`` more random images are labelled and the type learns
again (version 2). Measures, on the rejected images nobody labelled since: the share flagged again on the
rejected side without the mask (what the rejection has to prevent), the share flagged again with the mask, the
share whose shown side is right and the Likely answers left after the mask; on the reference: the image AUROC
of version 2 with the mask and with the bank.

Decision rule (fixed before running): the mask holds when, on every set, no rejected image is shown on the
rejected side again and no shown suggestion of a rejected image is Likely. The bank is used only if its AUROC
is never lower than the mask's and higher on most sets.

Usage::

    python -m tools.eval.anomaly.order encode --data <set> --weights <dinov2 ViT-S/14 safetensors> --out \
        <set>.npz
    python -m tools.eval.anomaly.rejections --encoded <set>.npz [--encoded ...] [--seeds 5] [--out table.md]
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.labeling.classes.review import LIKELY, apply_rejections, side_rejections
from continuous_learning.ml.anomaly.anomaly import MIN_NORMAL, Levels
from continuous_learning.ml.anomaly.anomaly_scores import guess_of
from tools.eval.anomaly.order import Bank, Encoded, levels_of, load, measure
from tools.eval.classification.data import split_groups, write_table

SEEDS = (0, 1, 2, 3, 4)
LABELS = 50  # labels before the first version
ROUND = 10  # labels between the two versions
REJECTIONS = (10, 30)
NOISES = (0.0, 0.2)
NORMAL = "normal"  # the two sides of the replay, as class ids
DEFECT = "defect"


@dataclass(frozen=True)
class Outcome:
    """One setting on one seed.

    Attributes:
        rejected: the rejected images nobody labelled since.
        again_raw: those that version 2 suggests on the rejected side without the mask.
        again_masked: those shown on the rejected side after the mask.
        right: those whose shown side is the true one.
        likely: those whose shown suggestion is Likely.
        auroc_mask: the image AUROC of version 2 on the reference, rejections out of the bank.
        auroc_bank: the same with the images of the rejected "abnormal" in the bank.
    """

    rejected: int
    again_raw: int
    again_masked: int
    right: int
    likely: int
    auroc_mask: float
    auroc_bank: float


def copied(bank: Bank) -> Bank:
    """Copy a bank, so that adding to the copy leaves the original as it is.

    Args:
        bank: the bank.

    Returns:
        A bank of the same images.
    """
    found = Bank(bank.data)
    found.best = bank.best.copy()
    found.other = bank.other.copy()
    found.normal = list(bank.normal)
    return found


def suggestions(bank: Bank, levels: Levels, rows: np.ndarray, number: int) -> dict[int, dict[str, object]]:
    """Give the suggestion of a version for some images, as ``anomaly_learn`` writes it.

    Args:
        bank: the bank of the version.
        levels: its levels.
        rows: the images.
        number: the version.

    Returns:
        Row to its suggestion.
    """
    scores = bank.scores(rows)
    return {
        int(row): guess_of(float(score), levels, NORMAL, (DEFECT, True), number, f"v{number}")
        for row, score in zip(rows, scores, strict=True)
    }


def truth_of(data: Encoded, row: int) -> str:
    """Give the true side of an image.

    Args:
        data: the encoded set.
        row: the image.

    Returns:
        ``DEFECT`` or ``NORMAL``.
    """
    return DEFECT if data.abnormal[row] else NORMAL


def reject(
    data: Encoded, guesses: dict[int, dict[str, object]], count: int, noise: float, rng: np.random.Generator
) -> dict[int, str]:
    """Simulate a reviewer who rejects wrong suggestions (and, with noise, some right ones).

    Args:
        data: the encoded set.
        guesses: the suggestions of version 1 the reviewer may answer.
        count: how many to reject.
        noise: the share of the rejections that hit a right side.
        rng: the random draws.

    Returns:
        Row to the class it rejected.
    """
    wrong = [row for row, guess in guesses.items() if guess["class"] != truth_of(data, row)]
    right = [row for row, guess in guesses.items() if guess["class"] == truth_of(data, row)]
    on_right = min(len(right), round(noise * count))
    on_wrong = min(len(wrong), count - on_right)
    picked = [*rng.permutation(wrong)[:on_wrong], *rng.permutation(right)[:on_right]]
    return {int(row): str(guesses[int(row)]["class"]) for row in picked}


def setting(
    data: Encoded,
    bank: Bank,
    open_rows: np.ndarray,
    test: np.ndarray,
    rejected: dict[int, str],
    labelled: list[int],
) -> Outcome:
    """Measure one setting: version 2 suggestions on the rejected images and the AUROC on the reference.

    Args:
        data: the encoded set.
        bank: the bank of version 2 (the images a person labelled Normal).
        open_rows: the images nobody labelled before version 2 (outside the reference); the rejected ones are
            among them.
        test: the reference.
        rejected: row to the class rejected there.
        labelled: the rows labelled before version 2.

    Returns:
        The outcome.
    """
    levels = levels_of(bank, labelled, open_rows)
    still = np.asarray(sorted(rejected), dtype=int)
    raw = suggestions(bank, levels, still, 2) if levels.threshold.value is not None else {}
    again_raw = again_masked = right = likely = 0
    for row, guess in raw.items():
        shown = apply_rejections(guess, side_rejections((rejected[row],), (DEFECT,)))
        again_raw += int(guess["class"] == rejected[row])
        again_masked += int(shown["class"] == rejected[row])
        right += int(shown["class"] == truth_of(data, row))
        likely += int(shown["level"] == LIKELY)
    with_bank = copied(bank)
    for row, name in rejected.items():
        if name == DEFECT:
            with_bank.add(row)
    masked_auroc, bank_auroc = measure(bank, test), measure(with_bank, test)
    return Outcome(len(raw), again_raw, again_masked, right, likely, masked_auroc, bank_auroc)


def run(data: Encoded, seed: int) -> dict[tuple[int, float], Outcome] | None:
    """Replay the two versions on one seed for every setting.

    Args:
        data: the encoded set.
        seed: the seed of the reference and of the random draws.

    Returns:
        ``(rejections, noise)`` to its outcome; None when the first labels hold fewer than ``MIN_NORMAL``
        Normal images or version 1 has no threshold.
    """
    test_mask = split_groups(data.groups, seed)
    test = np.flatnonzero(test_mask)
    rng = np.random.default_rng(seed + 11)
    order = rng.permutation(np.flatnonzero(~test_mask))
    first, second, rest = order[:LABELS], order[LABELS : LABELS + ROUND], order[LABELS + ROUND :]
    bank = Bank(data)
    for row in first:
        if not data.abnormal[row]:
            bank.add(int(row))
    if len(bank.normal) < MIN_NORMAL:
        return None
    levels = levels_of(bank, first.tolist(), order[LABELS:])
    if levels.threshold.value is None:
        return None
    guesses = suggestions(bank, levels, rest, 1)
    later = copied(bank)
    for row in second:
        if not data.abnormal[row]:
            later.add(int(row))
    labelled = [*first.tolist(), *second.tolist()]
    found = {}
    for count in REJECTIONS:
        for noise in NOISES:
            draws = np.random.default_rng((seed, count, round(noise * 10)))
            rejected = reject(data, guesses, count, noise, draws)
            found[(count, noise)] = setting(data, later, rest, test, rejected, labelled)
    return found


def share(part: int, whole: int) -> str:
    """Format a share with its counts.

    Args:
        part: the count.
        whole: out of.

    Returns:
        ``0.000 (0/0)`` style text, ``none`` when ``whole`` is 0.
    """
    return f"{part / whole:.3f} ({part}/{whole})" if whole else "none"


def summarise(data: Encoded, seeds: tuple[int, ...]) -> list[str]:
    """Run every setting over the seeds and give one table row per setting.

    Args:
        data: the encoded set.
        seeds: the seeds.

    Returns:
        The rows.
    """
    runs = [found for seed in seeds if (found := run(data, seed)) is not None]
    rows = []
    for count in REJECTIONS:
        for noise in NOISES:
            items = [found[(count, noise)] for found in runs]
            total = sum(item.rejected for item in items)
            mask = float(np.mean([item.auroc_mask for item in items])) if items else float("nan")
            bank = float(np.mean([item.auroc_bank for item in items])) if items else float("nan")
            rows.append(
                f"| {data.name} | {count} | {noise:.1f} | {len(items)} "
                f"| {share(sum(item.again_raw for item in items), total)} "
                f"| {share(sum(item.again_masked for item in items), total)} "
                f"| {share(sum(item.right for item in items), total)} "
                f"| {sum(item.likely for item in items)} | {mask:.3f} | {bank:.3f} ({bank - mask:+.3f}) |"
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
    parser.add_argument("--encoded", type=Path, action="append", required=True)
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Replay the encoded sets and print the table.

    Args:
        argv: the arguments.

    Returns:
        The exit code.
    """
    options = parse(argv)
    lines = [
        "| Data | Rejections | Noise | Seeds | Flagged again without the mask | Flagged again with the mask "
        "| Right side shown | Likely shown | AUROC, mask | AUROC, rejected in the bank |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for path in options.encoded:
        lines.extend(summarise(load(path), SEEDS[: options.seeds]))
    write_table(options.out, lines)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
