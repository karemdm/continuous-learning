"""Compare two multi-label versions on the same images kept to measure: is B better than A? (NumPy only).

A multi-label version gives each image a set of classes (``ml/learning/learn_multi.py``). The comparison takes
the images kept to measure that both versions answered, leaves out for both the ones nearly the same as an
example of either, and measures the macro-F1 of the sets (the F1 of each class, averaged with every class
counting the same, as ``multi_measure.py`` does). The scores of each side are plain values, as in the measure
of a multi-label version.

**Verdict.** The same paired group bootstrap as for one class per image (``compare.py``): the near-duplicate
groups are resampled together for both versions and the 95% interval of the difference B - A of the macro-F1
decides. A class shown by fewer than ``FLOOR_PER_CLASS`` common images gives ``not_enough_data``. The images
whose whole set is right for one version only feed the exact McNemar test, which confirms the verdict and
holds back ``better`` or ``worse`` with fewer than ``DISCORDANT_FLOOR`` of them in its favour.
"""

from collections.abc import Collection, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.ml.measure.compare import (
    DISCORDANT_FLOOR,
    NOT_ENOUGH_DATA,
    examples_of,
    guarded,
    mcnemar_exact,
    verdict_of,
)
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, RESAMPLES, SEED, estimate, interval
from continuous_learning.ml.versions.models import version_card
from continuous_learning.ml.versions.versions import read_answers

TP, FP, FN = 0, 1, 2  # the counts of a class, in this order


def is_multi_pair(project_dir: Path, annotation_type: str, a: int, b: int) -> bool:
    """Tell whether two versions give each image a set of classes.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        a: the version compared against.
        b: the version judged.

    Returns:
        True when both are multi-label, False when neither is.

    Raises:
        ModelNotFound: if a version does not exist.
        ModelsNotComparable: if one gives one class per image and the other a set of classes.
    """
    kinds = {bool(version_card(project_dir, annotation_type, number).get("multi_label")) for number in (a, b)}
    if len(kinds) > 1:
        raise ModelsNotComparable(a, b, "different_labels")
    return kinds.pop()


def answered_set(answer: JsonObject) -> set[str]:
    """Give the classes a multi-label version gave an image.

    Args:
        answer: its kept answer (``classes``, each ``{class, score}``; empty for "none of these").

    Returns:
        The class ids.
    """
    return {str(item["class"]) for item in answer.get("classes") or []}


def class_counts(truth: np.ndarray, answers: np.ndarray, group_index: np.ndarray, groups: int) -> np.ndarray:
    """Count the right, extra and missed classes of each group.

    Args:
        truth: ``(n, classes)`` booleans, the reference classes of each image.
        answers: ``(n, classes)`` booleans, the classes a version gave.
        group_index: the group of each image, from 0.
        groups: how many groups.

    Returns:
        ``(groups, classes * 3)`` counts, the right, extra and missed of each class side by side.
    """
    cells = np.stack([truth & answers, ~truth & answers, truth & ~answers], axis=-1).astype(np.float64)
    counts = np.zeros((groups, truth.shape[1] * 3))
    np.add.at(counts, group_index, cells.reshape(len(truth), -1))
    return counts


def macro_f1_of(counts: np.ndarray) -> np.ndarray:
    """Give the macro-F1 of summed counts (a class with nothing to count has an F1 of 0).

    Args:
        counts: ``(..., classes * 3)`` the right, extra and missed of each class.

    Returns:
        The mean F1 of the classes, one value per leading index.
    """
    cells = counts.reshape(*counts.shape[:-1], -1, 3)
    top = 2 * cells[..., TP]
    bottom = top + cells[..., FP] + cells[..., FN]
    f1 = np.divide(top, bottom, out=np.zeros_like(top), where=bottom > 0)
    return np.asarray(f1.mean(axis=-1))


def micro_f1_of(truth: np.ndarray, answers: np.ndarray) -> float | None:
    """Give the micro-F1 of a version (every decision of every class counts once).

    Args:
        truth: ``(n, classes)`` booleans, the reference classes.
        answers: ``(n, classes)`` booleans, the classes given.

    Returns:
        The micro-F1, or None with nothing to count.
    """
    hits = int((truth & answers).sum())
    bottom = 2 * hits + int((~truth & answers).sum()) + int((truth & ~answers).sum())
    return None if bottom == 0 else 2 * hits / bottom


def side_of(card: JsonObject, truth: np.ndarray, answers: np.ndarray, counts: np.ndarray) -> JsonObject:
    """Describe one side of the comparison.

    Args:
        card: the card of the version.
        truth: the reference classes of the common images.
        answers: the classes the version gave them.
        counts: its counts per group.

    Returns:
        ``{model, family, variant, macro_f1, micro_f1, subset_accuracy}``, plain values.
    """
    return {
        "model": card["number"],
        "family": card.get("family"),
        "variant": card.get("variant") or card.get("extractor", {}).get("variant"),
        "macro_f1": float(macro_f1_of(counts.sum(axis=0))),
        "micro_f1": micro_f1_of(truth, answers),
        "subset_accuracy": float((truth == answers).all(axis=1).mean()),
    }


def common_sets(
    project_dir: Path, a: int, b: int, entries: dict[str, LabelEntry | None], groups: dict[str, str]
) -> tuple[list[tuple[str, ...]], list[set[str]], list[set[str]], list[str], int]:
    """Gather the images kept to measure that both versions answered, with their classes.

    Args:
        project_dir: the project folder.
        a: the version compared against.
        b: the version judged.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        The reference classes, the classes of A, those of B and the group of each image, and how many images
        kept to measure were left out as nearly the same as an example of either version.

    Raises:
        ModelsNotComparable: if a version kept no answers or no image kept to measure was answered by both.
    """
    answers_a, answers_b = read_answers(project_dir, a), read_answers(project_dir, b)
    if answers_a is None or answers_b is None:
        raise ModelsNotComparable(a, b, "answers_not_kept")
    kept, left_out = kept_apart(entries, examples_of(project_dir, (a, b)), groups)
    truth, first, second, group_ids = [], [], [], []
    for image_id, entry in sorted(kept.items()):
        if entry is None or not entry.in_evaluation or entry.reference != BOX_REFERENCE:
            continue
        if image_id in answers_a and image_id in answers_b:
            truth.append(entry.reference_classes)
            first.append(answered_set(answers_a[image_id]))
            second.append(answered_set(answers_b[image_id]))
            group_ids.append(groups.get(image_id, image_id))
    if not truth:
        raise ModelsNotComparable(a, b, "no_common_reference")
    return truth, first, second, group_ids, left_out


def matrix_of(sets: Sequence[Collection[str]], classes: list[str]) -> np.ndarray:
    """Turn the classes of each image into a matrix of yes and no.

    Args:
        sets: the classes of each image.
        classes: the class ids of the columns.

    Returns:
        ``(n, classes)`` booleans.
    """
    return np.array([[name in found for name in classes] for found in sets], dtype=bool).reshape(
        len(sets), -1
    )


def compare_multi(
    project_dir: Path,
    annotation_type: str,
    a: int,
    b: int,
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
) -> JsonObject:
    """Compare two multi-label versions of an annotation type on the images kept to measure both answered.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        a: the version compared against.
        b: the version judged.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        The answer of ``compare.compare_versions`` with ``multi_label`` true, plain scores on each side
        (``macro_f1``, ``micro_f1``, ``subset_accuracy``), ``classes`` counting the common images that show
        each class, ``discordant`` counting the images whose whole set is right for one version only and
        ``difference`` the macro-F1 of B minus A with its interval (unless the verdict is
        ``not_enough_data``); ``same_answers`` is true when both gave the same set to every image compared.

    Raises:
        ModelNotFound: if a version does not exist.
        ModelsNotComparable: if a version kept no answers or no image kept to measure was answered by both.
    """
    truth_sets, first_sets, second_sets, group_ids, left_out = common_sets(project_dir, a, b, entries, groups)
    classes = sorted({name for found in truth_sets + first_sets + second_sets for name in found})
    truth = matrix_of(truth_sets, classes)
    first, second = matrix_of(first_sets, classes), matrix_of(second_sets, classes)
    _, group_index = np.unique(np.asarray(group_ids), return_inverse=True)
    group_count = int(group_index.max()) + 1
    counts_a = class_counts(truth, first, group_index, group_count)
    counts_b = class_counts(truth, second, group_index, group_count)
    right_a, right_b = (first == truth).all(axis=1), (second == truth).all(axis=1)
    b_only, a_only = int((right_b & ~right_a).sum()), int((right_a & ~right_b).sum())
    discordant = {
        "b_only": b_only,
        "a_only": a_only,
        "floor": DISCORDANT_FLOOR,
        "p_value": mcnemar_exact(b_only, a_only),
    }
    shown = truth.sum(axis=0)
    result: JsonObject = {
        "a": side_of(version_card(project_dir, annotation_type, a), truth, first, counts_a),
        "b": side_of(version_card(project_dir, annotation_type, b), truth, second, counts_b),
        "primary": "macro_f1",
        "multi_label": True,
        "n": len(truth_sets),
        "groups": group_count,
        "similar_to_example": left_out,
        "floor": FLOOR_PER_CLASS,
        "discordant": discordant,
        "same_answers": bool((first == second).all()),
        "blocked": False,
        "classes": [{"class": name, "n": int(shown[k])} for k, name in enumerate(classes)],
        "resamples": RESAMPLES,
        "seed": SEED,
    }
    if not classes or int(shown.min()) < FLOOR_PER_CLASS:
        return {**result, "verdict": NOT_ENOUGH_DATA}
    weights = np.random.default_rng(SEED).multinomial(
        group_count, np.full(group_count, 1.0 / group_count), size=RESAMPLES
    )
    low, high = interval(macro_f1_of(weights @ counts_b) - macro_f1_of(weights @ counts_a))
    value = float(result["b"]["macro_f1"] - result["a"]["macro_f1"])
    verdict, blocked = guarded(verdict_of(float(low), float(high)), discordant)
    return {
        **result,
        "verdict": verdict,
        "blocked": blocked,
        "difference": estimate(value, float(low), float(high)),
    }
