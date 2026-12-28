"""Compare two model versions on the same reference images: is B better than A? (NumPy only).

Both versions kept what they answered (``ml/versions/versions.py``). The comparison takes the reference
images that are still in the evaluation **and** that both versions answered, so the two are judged on exactly
the same images, whatever their families. A reference image in the near-duplicate group of an example of
either version is left out for both (``similar_to_example``). The primary metric of classification is the
macro-F1.

**Verdict.** A **paired** group bootstrap: the near-duplicate groups are resampled with replacement (the
same draw for both versions, seeded), the macro-F1 of each version is computed on every resample, and the
95% interval of the difference B - A decides:

- ``better``: the whole interval is above 0;
- ``worse``: the whole interval is below 0;
- ``no_clear_difference``: the interval contains 0;
- ``not_enough_data``: a class of the reference has fewer than ``FLOOR_PER_CLASS`` common images.

**Confirmation.** The exact two-sided McNemar test on the discordant images (right for one version and
wrong for the other) is shown with the verdict as a confirmation and never replaces it. ``better`` (or
``worse``) also needs at least ``DISCORDANT_FLOOR`` discordant images in its favour; otherwise the verdict
is held back as ``no_clear_difference`` with ``blocked`` true.

``n`` (images) and ``groups`` always come with the verdict.
"""

from collections.abc import Sequence
from math import comb
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    RESAMPLES,
    SEED,
    confusion_metrics,
    estimate,
    interval,
    measure,
)
from continuous_learning.ml.versions.models import read_support, version_card
from continuous_learning.ml.versions.versions import read_answers

BETTER = "better"
WORSE = "worse"
NO_CLEAR_DIFFERENCE = "no_clear_difference"
NOT_ENOUGH_DATA = "not_enough_data"
DISCORDANT_FLOOR = 6  # images right for one version only, needed for a verdict that is not "no clear"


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


def mcnemar_exact(b_only: int, a_only: int) -> float:
    """Give the exact two-sided p-value of the McNemar test.

    Under "no difference" each discordant image is as likely to favour A as B, so the smaller count follows a
    binomial with one half.

    Args:
        b_only: images right for B and wrong for A.
        a_only: images right for A and wrong for B.

    Returns:
        The p-value in [0, 1]; 1.0 when no image is discordant.
    """
    total = b_only + a_only
    if total == 0:
        return 1.0
    tail = sum(comb(total, k) for k in range(min(b_only, a_only) + 1))
    return min(1.0, 2 * tail / (1 << total))  # integers divide exactly; a float of 2**total overflows


def discordant_pairs(truth: Sequence[str], first: Sequence[str], second: Sequence[str]) -> JsonObject:
    """Count the images one version got right and the other got wrong, with the exact McNemar p-value.

    Args:
        truth: the reference class of each image.
        first: the answers of version A.
        second: the answers of version B.

    Returns:
        ``{b_only, a_only, floor, p_value}``.
    """
    b_only = sum(1 for t, a, b in zip(truth, first, second, strict=True) if b == t and a != t)
    a_only = sum(1 for t, a, b in zip(truth, first, second, strict=True) if a == t and b != t)
    return {
        "b_only": b_only,
        "a_only": a_only,
        "floor": DISCORDANT_FLOOR,
        "p_value": mcnemar_exact(b_only, a_only),
    }


def guarded(verdict: str, discordant: JsonObject) -> tuple[str, bool]:
    """Hold back a verdict that too few discordant images support.

    Args:
        verdict: the verdict of the interval.
        discordant: ``{b_only, a_only}``, the images right for one version only.

    Returns:
        The verdict (``no_clear_difference`` when held back) and whether it was held back.
    """
    if verdict == BETTER and int(discordant["b_only"]) < DISCORDANT_FLOOR:
        return NO_CLEAR_DIFFERENCE, True
    if verdict == WORSE and int(discordant["a_only"]) < DISCORDANT_FLOOR:
        return NO_CLEAR_DIFFERENCE, True
    return verdict, False


def examples_of(project_dir: Path, numbers: Sequence[int]) -> set[str]:
    """Gather the images some versions learned from.

    Args:
        project_dir: the project folder.
        numbers: the versions.

    Returns:
        The ids of their examples together (a version made before its examples were kept adds none).
    """
    return {image_id for number_ in numbers for image_id in read_support(project_dir, number_) or []}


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
        ``{a, b, primary, verdict, blocked, n, groups, similar_to_example, floor, discordant, difference,
        same_answers, classes, resamples, seed}``; ``same_answers`` is true when both gave the same class to
        every image compared (they learned the same thing; more images cannot tell them apart);
        ``similar_to_example`` counts the reference images left out because
        their near-duplicate group holds an example of either version, so both are judged on the same images;
        ``discordant`` is ``{b_only, a_only, floor, p_value}`` (exact McNemar); ``difference``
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
    kept, left_out = kept_apart(entries, examples_of(project_dir, (a, b)), groups)
    truth, first, second, group_ids = [], [], [], []
    for image_id, entry in sorted(kept.items()):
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
    discordant = discordant_pairs(truth, first, second)
    result: JsonObject = {
        "a": summary(card_a, measured_a),
        "b": summary(card_b, measured_b),
        "primary": "macro_f1",
        "n": len(truth),
        "groups": len(set(group_ids)),
        "similar_to_example": left_out,
        "floor": FLOOR_PER_CLASS,
        "discordant": discordant,
        "same_answers": first == second,
        "blocked": False,
        "classes": [{"class": name, "n": count} for name, count in per_class.items()],
        "resamples": RESAMPLES,
        "seed": SEED,
    }
    if any(count < FLOOR_PER_CLASS for count in per_class.values()):
        return {**result, "verdict": NOT_ENOUGH_DATA}
    value, low, high = paired_difference(truth, first, second, group_ids)
    verdict, blocked = guarded(verdict_of(low, high), discordant)
    return {**result, "verdict": verdict, "blocked": blocked, "difference": estimate(value, low, high)}
