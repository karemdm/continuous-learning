"""Compare two model versions on the same reference images: is B better than A? (NumPy only).

Both versions kept what they answered (``ml/versions.py``). The comparison takes the reference images that
are still in the evaluation **and** that both versions answered, so the two are judged on exactly the same
images, whatever their families. The primary metric of classification is the macro-F1.

**Verdict.** A **paired** group bootstrap: the near-duplicate groups are resampled with replacement (the
same draw for both versions, seeded), the macro-F1 of each version is computed on every resample, and the
95% interval of the difference B - A decides:

- ``better``: the whole interval is above 0;
- ``worse``: the whole interval is below 0;
- ``no_clear_difference``: the interval contains 0;
- ``not_enough_data``: a class of the reference has fewer than ``FLOOR_PER_CLASS`` common images.

``n`` (images) and ``groups`` always come with the verdict.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.errors import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.label_index import LabelEntry
from continuous_learning.ml.finetune import version_card
from continuous_learning.ml.measure import (
    FLOOR_PER_CLASS,
    RESAMPLES,
    SEED,
    confusion_metrics,
    estimate,
    interval,
    measure,
)
from continuous_learning.ml.versions import read_answers

BETTER = "better"
WORSE = "worse"
NO_CLEAR_DIFFERENCE = "no_clear_difference"
NOT_ENOUGH_DATA = "not_enough_data"


def group_confusions(
    truth: Sequence[str], answered: Sequence[str], groups: Sequence[str], labels: Sequence[str]
) -> np.ndarray:
    """Count a confusion matrix per group.

    Args:
        truth: the reference class of each image.
        answered: the answered class of each image.
        groups: the group of each image.
        labels: every class name (the order of the rows and columns).

    Returns:
        ``(groups, k * k)`` counts, groups in sorted order.
    """
    position = {name: index for index, name in enumerate(labels)}
    size = len(labels)
    cells = np.array([position[a] * size + position[b] for a, b in zip(truth, answered, strict=True)])
    _, group_index = np.unique(np.asarray(groups), return_inverse=True)
    counts = np.zeros((int(group_index.max()) + 1, size * size))
    np.add.at(counts, (group_index, cells), 1.0)
    return counts


def paired_difference(
    truth: Sequence[str],
    first: Sequence[str],
    second: Sequence[str],
    groups: Sequence[str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> tuple[float, float, float]:
    """Give the macro-F1 of ``second`` minus that of ``first`` with a paired group-bootstrap interval.

    Args:
        truth: the reference class of each image.
        first: the answers of version A.
        second: the answers of version B.
        groups: the near-duplicate group of each image.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        The difference on the images themselves and the bounds of its 95% interval.
    """
    labels = sorted(set(truth) | set(first) | set(second))
    size = len(labels)
    counts_a = group_confusions(truth, first, groups, labels)
    counts_b = group_confusions(truth, second, groups, labels)
    group_count = len(counts_a)
    weights = np.random.default_rng(seed).multinomial(
        group_count, np.full(group_count, 1.0 / group_count), size=resamples
    )
    point_a = confusion_metrics(counts_a.sum(axis=0).reshape(size, size))[1]
    point_b = confusion_metrics(counts_b.sum(axis=0).reshape(size, size))[1]
    sampled_a = confusion_metrics((weights @ counts_a).reshape(resamples, size, size))[1]
    sampled_b = confusion_metrics((weights @ counts_b).reshape(resamples, size, size))[1]
    low, high = interval(sampled_b - sampled_a)
    return float(point_b - point_a), float(low), float(high)


def verdict_of(low: float, high: float) -> str:
    """Decide from the interval of a difference.

    Args:
        low: its lower bound.
        high: its upper bound.

    Returns:
        ``better``, ``worse`` or ``no_clear_difference``.
    """
    if low > 0:
        return BETTER
    if high < 0:
        return WORSE
    return NO_CLEAR_DIFFERENCE


def summary(card: JsonObject, measured: JsonObject) -> JsonObject:
    """Describe one side of a comparison.

    Args:
        card: the card of the version.
        measured: its measure on the common images.

    Returns:
        ``{model, family, variant, macro_f1, accuracy}``.
    """
    return {
        "model": card["number"],
        "family": card.get("family"),
        "variant": card.get("variant") or card.get("extractor", {}).get("variant"),
        "macro_f1": measured.get("macro_f1"),
        "accuracy": measured.get("accuracy"),
    }


def compare_versions(
    project_dir: Path,
    annotation_type: str,
    a: int,
    b: int,
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
) -> JsonObject:
    """Compare two versions of an annotation type on the reference images both answered.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        a: the version compared against.
        b: the version judged.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        ``{a, b, primary, verdict, n, groups, floor, difference, classes, resamples, seed}``; ``difference``
        (``{value, low, high}`` of the macro-F1 of B minus A) is there unless the verdict is
        ``not_enough_data``.

    Raises:
        ModelNotFound: if a version does not exist.
        ModelsNotComparable: if a version kept no answers or no reference image was answered by both.
    """
    card_a = version_card(project_dir, annotation_type, a)
    card_b = version_card(project_dir, annotation_type, b)
    answers_a, answers_b = read_answers(project_dir, a), read_answers(project_dir, b)
    if answers_a is None or answers_b is None:
        raise ModelsNotComparable(a, b, "answers_not_kept")
    truth, first, second, group_ids = [], [], [], []
    for image_id, entry in sorted(entries.items()):
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        if image_id in answers_a and image_id in answers_b:
            truth.append(entry.reference)
            first.append(str(answers_a[image_id]["class"]))
            second.append(str(answers_b[image_id]["class"]))
            group_ids.append(groups.get(image_id, image_id))
    if not truth:
        raise ModelsNotComparable(a, b, "no_common_reference")
    measured_a = measure(truth, first, ["uncertain"] * len(truth), group_ids)
    measured_b = measure(truth, second, ["uncertain"] * len(truth), group_ids)
    per_class = {name: truth.count(name) for name in sorted(set(truth))}
    result: JsonObject = {
        "a": summary(card_a, measured_a),
        "b": summary(card_b, measured_b),
        "primary": "macro_f1",
        "n": len(truth),
        "groups": len(set(group_ids)),
        "floor": FLOOR_PER_CLASS,
        "classes": [{"class": name, "n": count} for name, count in per_class.items()],
        "resamples": RESAMPLES,
        "seed": SEED,
    }
    if any(count < FLOOR_PER_CLASS for count in per_class.values()):
        return {**result, "verdict": NOT_ENOUGH_DATA}
    value, low, high = paired_difference(truth, first, second, group_ids)
    return {**result, "verdict": verdict_of(low, high), "difference": estimate(value, low, high)}
