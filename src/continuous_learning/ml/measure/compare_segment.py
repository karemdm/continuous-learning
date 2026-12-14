"""Compare two versions of segmentation on the same reference images: is B better than A? (NumPy only).

It is the segmentation counterpart of ``ml/measure/compare_boxes.py`` and follows its rules. The model
output decides the measure, as in Measure (``ml/segmentation/measure.py``), and both versions must
give the same output:

- ``instance_masks``: the primary figure is the **mask mAP50** of B minus A (mask IoU 0.5). The versions kept
  the score of each prediction and the reference mask it was matched to (``measure_matches.json``), so the
  comparison does not read a mask again; it takes the reference images both versions were measured on.
  ``better`` also needs at least ``DISCORDANT_FLOOR`` reference masks found by B and not by A at their saved
  thresholds (and ``worse`` as many found by A and not by B); otherwise the verdict is ``no_clear_difference``
  with ``blocked`` true. The recall at the saved thresholds comes with a paired interval and never decides.
- ``region_probs``: the primary figure is the **mIoU** of B minus A. The versions kept the class map each
  predicted for the images it was measured on (``measure_maps/``); the reference is read from the labels at
  the moment of the comparison. The pixels of every class are counted per image and the images are resampled.

Common to both:

- **Common images**: the images still kept to measure that **both** versions were measured on, so the two are
  judged on exactly the same images. For objects, an image whose reference masks changed between the two
  measures is left out (``reference_changed`` counts them).
- **Classes known to both** versions only: a class one version never had is listed apart (``only_in``), never
  counted as 0 for the other.
- **Verdict**: a **paired** group bootstrap: the near-duplicate groups are resampled with replacement with
  **one** draw shared by both versions (seeded), and the 95% percentile interval of the difference decides
  ``better``, ``worse`` or ``no_clear_difference``; ``not_enough_data`` when a class has fewer than
  ``FLOOR_PER_CLASS`` common reference masks (objects) or common images that show it (regions). ``n`` and
  ``groups`` always come with it. The per-class differences come from the same draws, only for a class at or
  above the floor.
- ``approximate`` is set with fewer than ``APPROXIMATE_BELOW`` images or groups: the percentile bootstrap is
  then optimistic.

The interval covers only the choice of the reference images, not the variation of training or the choice of
the threshold. Nothing is written and no version becomes current.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import NamedTuple

import numpy as np

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.groups import kept_apart
from continuous_learning.ml.detection.box_matching import ClassMatches
from continuous_learning.ml.measure.boxes import (
    SMALL_CLASS,
    SMALL_TOTAL,
    bootstrap_weights,
    counts_at,
    resampled_ap,
)
from continuous_learning.ml.measure.compare import NOT_ENOUGH_DATA, WORSE, examples_of, verdict_of
from continuous_learning.ml.measure.compare_boxes import (
    APPROXIMATE_BELOW,
    DISCORDANT_FLOOR,
    Found,
    found_boxes,
    guarded,
    paired,
    point_ap,
    recall_of,
)
from continuous_learning.ml.measure.masks import MaskIndex, MaskLabel
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, RESAMPLES, SEED, number
from continuous_learning.ml.measure.regions import (
    BACKGROUND,
    SMALL_PIXELS,
    ClassMap,
    ImageRegions,
    confusion,
    difficult_pixels,
    mean_of,
    reference_from_objects,
    scores,
)
from continuous_learning.ml.segmentation.measure import (
    INSTANCES,
    MAPS_FOLDER,
    REGIONS,
    KeptMatches,
    Loader,
    Reading,
    read_map,
    read_matches,
)
from continuous_learning.ml.versions.models import version_card, version_dir
from continuous_learning.projects.evaluate_options import read_leave_out_difficult

IOU = 0.5
METHOD = 2  # changes when the numbers of a comparison change; 2: near examples left out
PRIMARY = {INSTANCES: "mask_map50", REGIONS: "miou"}

__all__ = ["compare_segment", "compare_instances", "compare_regions"]


def class_names(card: JsonObject) -> list[str]:
    """Give the classes a version knows, in the order of its card.

    Args:
        card: the card of the version.

    Returns:
        The class ids.
    """
    return [str(name) for name in card.get("classes") or []]


def side_summary(
    card: JsonObject, key: str, value: float | None, extra: JsonObject | None = None
) -> JsonObject:
    """Describe one side of a comparison of segmentation.

    Args:
        card: the card of the version.
        key: the name of its figure (``map50`` or ``miou``).
        value: the figure on the common images (None when it is not given).
        extra: more figures of the side.

    Returns:
        ``{model, family, variant, licence, <key>, ...}``.
    """
    return {
        "model": card["number"],
        "family": card.get("family"),
        "variant": card.get("variant"),
        "licence": card.get("licence") or card.get("artefact", {}).get("licence"),
        key: None if value is None else number(value),
        **(extra or {}),
    }


def eligible(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images still kept to measure.

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids, sorted.
    """
    return sorted(
        image_id
        for image_id, entry in entries.items()
        if entry is not None and entry.in_evaluation and entry.reference is not None
    )


def threshold_of(card: JsonObject) -> float:
    """Give the score from which a mask counts for the recall of a version.

    Args:
        card: the card of the version.

    Returns:
        The score threshold of its measure.
    """
    return float(card.get("measure", {}).get("score_threshold") or 0.5)


def class_matches(
    kept: KeptMatches, label: str, position: Mapping[str, int], references: np.ndarray
) -> ClassMatches:
    """Rebuild the matched predictions of a class on the common images.

    Args:
        kept: what the version kept.
        label: the class.
        position: image id to its position among the common images.
        references: ``(images,)`` the reference masks of the class of each common image.

    Returns:
        The predictions of the class in the common images, best score first.
    """
    rows = sorted(
        (row for row in kept.predictions.get(label, []) if row[0] in position), key=lambda row: -row[1]
    )
    return ClassMatches(
        label,
        np.array([position[row[0]] for row in rows], dtype=np.int64),
        np.arange(len(rows), dtype=np.int64),
        np.array([row[1] for row in rows], dtype=np.float64),
        np.array([[row[2] for row in rows]], dtype=np.int64),
        references,
    )


class InstanceTally(NamedTuple):
    """What the loop over the classes gathers for the two versions of instances.

    Attributes:
        labels: the classes compared, in order.
        rows: the row of each class.
        drawn_a: the resampled AP of version A of each class that has enough instances.
        drawn_b: the same for version B.
        matches_a: the matches of version A by class.
        matches_b: the matches of version B by class.
        found_a: the instances version A finds.
        found_b: the instances version B finds.
        true_a: the instances version A finds, per image.
        true_b: the same for version B.
        masks: the reference instances of each image.
    """

    labels: list[str]
    rows: list[JsonObject]
    drawn_a: list[np.ndarray]
    drawn_b: list[np.ndarray]
    matches_a: dict[str, ClassMatches]
    matches_b: dict[str, ClassMatches]
    found_a: Found
    found_b: Found
    true_a: np.ndarray
    true_b: np.ndarray
    masks: np.ndarray


def tally_instances(
    sizes: Mapping[str, int],
    kept_a: KeptMatches,
    kept_b: KeptMatches,
    position: Mapping[str, int],
    used: Sequence[str],
    weights: np.ndarray,
    thresholds: tuple[float, float],
) -> InstanceTally:
    """Compare the two versions class by class: the AP of each with its interval and the instances found.

    Args:
        sizes: the reference instances of each class.
        kept_a: what version A kept on the reference images.
        kept_b: the same for version B.
        position: the place of each image in the compared images.
        used: the compared images.
        weights: the bootstrap weights of the images.
        thresholds: the score thresholds of A and of B.

    Returns:
        The tally.
    """
    threshold_a, threshold_b = thresholds
    labels = sorted(sizes)
    rows: list[JsonObject] = []
    drawn_a: list[np.ndarray] = []
    drawn_b: list[np.ndarray] = []
    matches_a: dict[str, ClassMatches] = {}
    matches_b: dict[str, ClassMatches] = {}
    found_a: Found = set()
    found_b: Found = set()
    true_a, true_b, masks = np.zeros(len(used)), np.zeros(len(used)), np.zeros(len(used))
    for label in labels:
        counts = [kept_a.references[image_id].get(label, 0) for image_id in used]
        references = np.array(counts, dtype=np.int64)
        match_a = matches_a[label] = class_matches(kept_a, label, position, references)
        match_b = matches_b[label] = class_matches(kept_b, label, position, references)
        found_a |= found_boxes(match_a, threshold_a)
        found_b |= found_boxes(match_b, threshold_b)
        true_a += counts_at(match_a, threshold_a)[0]
        true_b += counts_at(match_b, threshold_b)[0]
        masks += references
        row: JsonObject = {
            "class": label,
            "images": int((references > 0).sum()),
            "instances": sizes[label],
            "enough": sizes[label] >= FLOOR_PER_CLASS,
        }
        rows.append(row)
        if not row["enough"]:
            continue
        sampled_a, sampled_b = resampled_ap(match_a, weights)[:, 0], resampled_ap(match_b, weights)[:, 0]
        drawn_a.append(sampled_a)
        drawn_b.append(sampled_b)
        ap_a, ap_b = point_ap(match_a), point_ap(match_b)
        row.update(a=number(ap_a), b=number(ap_b), difference=paired(ap_b - ap_a, sampled_a, sampled_b))
        row["verdict"] = verdict_of(float(row["difference"]["low"]), float(row["difference"]["high"]))
    return InstanceTally(
        labels, rows, drawn_a, drawn_b, matches_a, matches_b, found_a, found_b, true_a, true_b, masks
    )


def instances_result(
    sizes: Mapping[str, int],
    rows: list[JsonObject],
    counts: tuple[int, int, int, bool],
    classes: tuple[frozenset[str], frozenset[str], frozenset[str]],
    sampling: tuple[int, int],
    recall: JsonObject,
    discordant: JsonObject,
) -> JsonObject:
    """Build the part of the answer that does not depend on the verdict.

    Args:
        sizes: the reference instances of each class.
        rows: the row of each class.
        counts: the images both versions answered and compared, the groups, and whether they were computed.
        classes: the classes of A, of B and the ones they share.
        sampling: the bootstrap resamples and the seed.
        recall: the paired difference of the recall.
        discordant: the instances only one version finds.

    Returns:
        The answer without ``a``, ``b``, ``difference`` and ``verdict``.
    """
    common, used, group_count, groups_computed = counts
    classes_a, classes_b, shared = classes
    resamples, seed = sampling
    total = sum(sizes.values())
    result: JsonObject = {
        "primary": PRIMARY[INSTANCES],
        "n": {"images": used, "instances": total},
        "groups": group_count,
        "groups_computed": groups_computed,
        "approximate": used < APPROXIMATE_BELOW or group_count < APPROXIMATE_BELOW,
        "small_sample": total < SMALL_TOTAL or any(count < SMALL_CLASS for count in sizes.values()),
        "reference_changed": common - used,
        "floor": FLOOR_PER_CLASS,
        "classes": rows,
        "only_in": {"a": sorted(classes_a - shared), "b": sorted(classes_b - shared)},
        "worse_on": [row["class"] for row in rows if row.get("verdict") == WORSE],
        "recall": {"difference": recall},
        "discordant": discordant,
        "blocked": False,
        "iou": IOU,
        "resamples": resamples,
        "seed": seed,
        "method": METHOD,
    }
    return result


def compare_instances(
    card_a: JsonObject,
    card_b: JsonObject,
    kept_a: KeptMatches,
    kept_b: KeptMatches,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    groups_computed: bool,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject:
    """Compare two versions of separate objects on the reference images both were measured on.

    Args:
        card_a: the card of version A (compared against).
        card_b: the card of version B (judged).
        kept_a: the matches A kept.
        kept_b: the matches B kept.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        groups_computed: whether the near-duplicate groups of the project were computed.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``{a, b, primary, n, left_out, groups, groups_computed, approximate, small_sample, reference_changed,
        floor, classes, only_in, worse_on, recall, discordant, blocked, verdict, iou, resamples, seed,
        method}`` (``left_out``: the difficult masks the two measures left out of the common images);
        ``difference`` (mask mAP50 of B minus A, ``{value, low, high}``) unless the verdict is
        ``not_enough_data``; ``a`` and ``b`` give their ``map50`` only then too. ``classes`` lists every
        compared class with reference masks: ``images``, ``instances``, ``enough`` and, at or above the floor,
        ``a`` and ``b`` (AP50), ``difference`` and ``verdict``.

    Raises:
        ModelsNotComparable: ``no_common_classes`` when the versions share no class, ``no_common_reference``
            when no common image has a reference mask of a shared class.
    """
    first, second = int(card_a["number"]), int(card_b["number"])
    classes_a, classes_b = frozenset(class_names(card_a)), frozenset(class_names(card_b))
    shared = classes_a & classes_b
    if not shared:
        raise ModelsNotComparable(first, second, "no_common_classes")
    common = [
        image_id
        for image_id in eligible(entries)
        if image_id in kept_a.references and image_id in kept_b.references
    ]
    used = [
        image_id
        for image_id in common
        if {k: v for k, v in kept_a.references[image_id].items() if k in shared}
        == {k: v for k, v in kept_b.references[image_id].items() if k in shared}
    ]
    position = {image_id: index for index, image_id in enumerate(used)}
    sizes: Counter[str] = Counter()
    for image_id in used:
        sizes.update({k: v for k, v in kept_a.references[image_id].items() if k in shared})
    if not sizes:
        raise ModelsNotComparable(first, second, "no_common_reference")
    index = [MaskIndex(image_id, [], groups.get(image_id)) for image_id in used]
    weights, group_count = bootstrap_weights(index, resamples, seed)
    threshold_a, threshold_b = threshold_of(card_a), threshold_of(card_b)
    tally = tally_instances(sizes, kept_a, kept_b, position, used, weights, (threshold_a, threshold_b))
    labels, rows, drawn_a, drawn_b = tally.labels, tally.rows, tally.drawn_a, tally.drawn_b
    matches_a, matches_b = tally.matches_a, tally.matches_b
    recall_a, recall_a_draws = recall_of(tally.true_a, tally.masks, weights)
    recall_b, recall_b_draws = recall_of(tally.true_b, tally.masks, weights)
    discordant: JsonObject = {
        "b_only": len(tally.found_b - tally.found_a),
        "a_only": len(tally.found_a - tally.found_b),
        "floor": DISCORDANT_FLOOR,
    }
    result = instances_result(
        sizes,
        rows,
        (len(common), len(used), group_count, groups_computed),
        (classes_a, classes_b, shared),
        (resamples, seed),
        paired(recall_b - recall_a, recall_a_draws, recall_b_draws),
        discordant,
    )
    result["left_out"] = sum(kept_a.left_out.get(image_id, 0) for image_id in used)
    extra_a, extra_b = (
        {"threshold": number(threshold_a), "recall": number(recall_a)},
        {
            "threshold": number(threshold_b),
            "recall": number(recall_b),
        },
    )
    if any(not row["enough"] for row in rows):
        return {
            **result,
            "a": side_summary(card_a, "map50", None, extra_a),
            "b": side_summary(card_b, "map50", None, extra_b),
            "verdict": NOT_ENOUGH_DATA,
        }
    map_a = float(np.mean([point_ap(matches_a[label]) for label in labels]))
    map_b = float(np.mean([point_ap(matches_b[label]) for label in labels]))
    difference = paired(
        map_b - map_a,
        np.nanmean(np.stack(drawn_a, axis=1), axis=1),
        np.nanmean(np.stack(drawn_b, axis=1), axis=1),
    )
    verdict, blocked = guarded(verdict_of(float(difference["low"]), float(difference["high"])), discordant)
    return {
        **result,
        "a": side_summary(card_a, "map50", map_a, extra_a),
        "b": side_summary(card_b, "map50", map_b, extra_b),
        "difference": difference,
        "verdict": verdict,
        "blocked": blocked,
    }


def shared_codes(codes: ClassMap, names: Sequence[str], position: Mapping[str, int]) -> ClassMap:
    """Give a class map of a version in the classes both versions know.

    Args:
        codes: the class map of the version (indices into its classes, ``BACKGROUND`` for none).
        names: the classes of the version.
        position: class to its index among the classes both know.

    Returns:
        The same map with the indices of the shared classes; the pixels of another class become
        ``BACKGROUND``.
    """
    table = np.array([position.get(name, BACKGROUND) for name in names] + [BACKGROUND], dtype=np.int64)
    return table[codes]


def region_rows(
    shared: Sequence[str],
    present: Sequence[int],
    pixels: np.ndarray,
    ious: tuple[np.ndarray, np.ndarray],
    sampled: tuple[np.ndarray, np.ndarray],
) -> list[JsonObject]:
    """Give the row of each shared class: its images, its pixels and the IoU of each version.

    Args:
        shared: the classes both versions have.
        present: the compared images that show each class.
        pixels: the reference pixels of each class.
        ious: the IoU of A and of B by class.
        sampled: the resampled IoU of A and of B, one column per class.

    Returns:
        The rows, in the order of ``shared``.
    """
    iou_a, iou_b = ious
    sampled_a, sampled_b = sampled
    rows: list[JsonObject] = []
    for place, name in enumerate(shared):
        row: JsonObject = {
            "class": name,
            "images": present[place],
            "pixels": int(pixels[place]),
            "enough": present[place] >= FLOOR_PER_CLASS and int(pixels[place]) > 0,
        }
        rows.append(row)
        if row["enough"]:
            row.update(
                a=number(float(iou_a[place])),
                b=number(float(iou_b[place])),
                difference=paired(
                    float(iou_b[place] - iou_a[place]), sampled_a[:, place], sampled_b[:, place]
                ),
            )
            row["verdict"] = verdict_of(float(row["difference"]["low"]), float(row["difference"]["high"]))
    return rows


def regions_result(
    rows: list[JsonObject],
    counts: tuple[int, int, int, bool],
    classes: tuple[Sequence[str], Sequence[str], Sequence[str]],
    sampling: tuple[int, int],
) -> JsonObject:
    """Build the part of the answer that does not depend on the verdict.

    Args:
        rows: the row of each shared class.
        counts: the images compared, their reference pixels, the groups and whether they were computed.
        classes: the classes of A, of B and the ones they share.
        sampling: the bootstrap resamples and the seed.

    Returns:
        The answer without ``a``, ``b``, ``difference`` and ``verdict``.
    """
    images, pixels, group_count, groups_computed = counts
    names_a, names_b, shared = classes
    resamples, seed = sampling
    result: JsonObject = {
        "primary": PRIMARY[REGIONS],
        "n": {"images": images, "pixels": pixels},
        "groups": group_count,
        "groups_computed": groups_computed,
        "approximate": images < APPROXIMATE_BELOW or group_count < APPROXIMATE_BELOW,
        "small_sample": any(
            int(row["pixels"]) < SMALL_PIXELS or int(row["images"]) < SMALL_CLASS for row in rows
        ),
        "floor": FLOOR_PER_CLASS,
        "classes": rows,
        "only_in": {
            "a": sorted(set(names_a) - set(shared)),
            "b": sorted(set(names_b) - set(shared)),
        },
        "worse_on": [row["class"] for row in rows if row.get("verdict") == WORSE],
        "blocked": False,
        "resamples": resamples,
        "seed": seed,
        "method": METHOD,
    }
    return result


def compare_regions(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    project_id: str,
    annotation_type: str,
    card_a: JsonObject,
    card_b: JsonObject,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    groups_computed: bool,
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject:
    """Compare two versions of the class of each pixel on the reference images both were measured on.

    Args:
        labels: the label store (the reference is read from it, one image at a time).
        records: image id to its record (the size).
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        card_a: the card of version A (compared against).
        card_b: the card of version B (judged).
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        groups_computed: whether the near-duplicate groups of the project were computed.
        resamples: bootstrap resamples.
        seed: the seed of the resampling.

    Returns:
        ``{a, b, primary, n, left_out, groups, groups_computed, approximate, small_sample, floor, classes,
        only_in, worse_on, blocked, verdict, resamples, seed, method}``; ``n`` is ``{images, pixels}``;
        ``left_out`` is how many difficult objects the saved choice of Evaluate left out; ``difference``
        (mIoU of B minus A, ``{value, low, high}``) unless the verdict is ``not_enough_data``; ``a`` and ``b``
        give their ``miou`` only then too. ``classes`` lists every compared class with reference pixels:
        ``images``, ``pixels``, ``enough`` and, at or above the floor, ``a`` and ``b`` (IoU), ``difference``
        and ``verdict``.

    Raises:
        ModelsNotComparable: ``no_common_classes`` when the versions share no class, ``no_common_reference``
            when no common image has a reference region of a shared class.
    """
    first, second = int(card_a["number"]), int(card_b["number"])
    names_a, names_b = class_names(card_a), class_names(card_b)
    shared = [name for name in names_a if name in names_b]
    if not shared:
        raise ModelsNotComparable(first, second, "no_common_classes")
    position = {name: index for index, name in enumerate(shared)}
    size = len(shared) + 1
    project_dir = labels.projects.path_of(project_id)
    leave_out = read_leave_out_difficult(project_dir, annotation_type)
    reading = Reading(
        labels, project_dir, project_id, annotation_type, records, project_dir, [], {}, 0.0, leave_out
    )
    loader = Loader(reading, REGIONS)
    index: list[MaskIndex] = []
    matrices_a: list[np.ndarray] = []
    matrices_b: list[np.ndarray] = []
    for image_id in eligible(entries):
        map_a, map_b = read_map(project_dir, first, image_id), read_map(project_dir, second, image_id)
        record = records.get(image_id)
        found = labels.get(project_id, image_id, annotation_type=annotation_type).reference
        if map_a is None or map_b is None or record is None or found is None:
            continue
        shape = (record.height, record.width)
        if map_a.shape != shape or map_b.shape != shape:
            continue
        objects = loader.reference(image_id)
        truth = reference_from_objects(objects, shared, shape)
        ignore = difficult_pixels(objects, shape) if leave_out else None
        for maps, names, matrices in ((map_a, names_a, matrices_a), (map_b, names_b, matrices_b)):
            predicted = shared_codes(maps, names, position)
            matrices.append(confusion(ImageRegions(image_id, truth, predicted, ignore), size, found.complete))
        index.append(
            MaskIndex(
                image_id,
                [MaskLabel(item.label, item.difficult) for item in objects],
                groups.get(image_id),
                found.complete,
            )
        )
    counts_a, counts_b = np.stack(matrices_a) if index else None, np.stack(matrices_b) if index else None
    if counts_a is None or counts_b is None or not counts_a.sum(axis=(0, 2))[:-1].any():
        raise ModelsNotComparable(first, second, "no_common_reference")
    pixels = counts_a.sum(axis=(0, 2))[:-1]
    shown = [{entry.label for entry in item.references if not entry.difficult} for item in index]
    present = [sum(1 for labels_of in shown if name in labels_of) for name in shared]
    weights, group_count = bootstrap_weights(index, resamples, seed)
    total_a, total_b = counts_a.sum(axis=0).astype(np.float64), counts_b.sum(axis=0).astype(np.float64)
    flat = len(index)
    drawn_a = (weights @ counts_a.reshape(flat, -1).astype(np.float64)).reshape(-1, size, size)
    drawn_b = (weights @ counts_b.reshape(flat, -1).astype(np.float64)).reshape(-1, size, size)
    iou_a, iou_b = scores(total_a)[0], scores(total_b)[0]
    sampled_a, sampled_b = scores(drawn_a)[0], scores(drawn_b)[0]
    rows = region_rows(shared, present, pixels, (iou_a, iou_b), (sampled_a, sampled_b))
    result = regions_result(
        rows,
        (len(index), int(pixels.sum()), group_count, groups_computed),
        (names_a, names_b, shared),
        (resamples, seed),
    )
    result["left_out"] = sum(entry.difficult for item in index for entry in item.references)
    if any(not row["enough"] for row in rows):
        return {
            **result,
            "a": side_summary(card_a, "miou", None),
            "b": side_summary(card_b, "miou", None),
            "verdict": NOT_ENOUGH_DATA,
        }
    miou_a, miou_b = float(mean_of(iou_a)), float(mean_of(iou_b))
    difference = paired(miou_b - miou_a, mean_of(sampled_a), mean_of(sampled_b))
    return {
        **result,
        "a": side_summary(card_a, "miou", miou_a),
        "b": side_summary(card_b, "miou", miou_b),
        "difference": difference,
        "verdict": verdict_of(float(difference["low"]), float(difference["high"])),
    }


def compare_segment(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    project_id: str,
    annotation_type: str,
    a: int,
    b: int,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    groups_computed: bool,
) -> JsonObject:
    """Compare two versions of the segmentation type on the reference images both were measured on.

    Args:
        labels: the label store.
        records: image id to its record.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        a: the version compared against.
        b: the version judged.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        groups_computed: whether the near-duplicate groups of the project were computed.

    Returns:
        The comparison of ``compare_instances`` (``primary`` is ``mask_map50``) or ``compare_regions``
        (``primary`` is ``miou``), with ``similar_to_example``: the reference images left out of both because
        their near-duplicate group holds an example of either version (``groups.kept_apart``).

    Raises:
        ModelNotFound: if a version does not exist.
        ModelsNotComparable: ``different_output`` when one gives objects and the other regions,
            ``answers_not_kept`` when a version kept nothing to compare, and the reasons of the two functions.
    """
    project_dir = labels.projects.path_of(project_id)
    card_a = version_card(project_dir, annotation_type, a)
    card_b = version_card(project_dir, annotation_type, b)
    output = card_a.get("output")
    if output != card_b.get("output") or output not in PRIMARY:
        raise ModelsNotComparable(a, b, "different_output")
    kept, left_out = kept_apart(entries, examples_of(project_dir, (a, b)), groups)
    if output == REGIONS:
        if not all((version_dir(project_dir, n) / MAPS_FOLDER).is_dir() for n in (a, b)):
            raise ModelsNotComparable(a, b, "answers_not_kept")
        regions = compare_regions(
            labels, records, project_id, annotation_type, card_a, card_b, kept, groups, groups_computed
        )
        return {**regions, "similar_to_example": left_out}
    kept_a, kept_b = read_matches(project_dir, a), read_matches(project_dir, b)
    if kept_a is None or kept_b is None:
        raise ModelsNotComparable(a, b, "answers_not_kept")
    instances = compare_instances(card_a, card_b, kept_a, kept_b, kept, groups, groups_computed)
    return {**instances, "similar_to_example": left_out}
