"""Compare two versions that give regions (``region_probs``) on the same reference images: mIoU of B minus A.

The versions kept the class map each predicted for the images it was measured on (``measure_maps/``); the
reference is read from the labels at the moment of the comparison. The pixels of every class are counted per
image and the images are resampled in a paired group bootstrap (``ml/measure/compare_segment.py``).
"""

from collections.abc import Mapping, Sequence

import numpy as np

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.measure.boxes import (
    SMALL_CLASS,
    bootstrap_weights,
)
from continuous_learning.ml.measure.compare import NOT_ENOUGH_DATA, WORSE, verdict_of
from continuous_learning.ml.measure.compare_boxes import (
    APPROXIMATE_BELOW,
    paired,
)
from continuous_learning.ml.measure.compare_segment_sides import (
    METHOD,
    PRIMARY,
    class_names,
    eligible,
    side_summary,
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
    REGIONS,
    Loader,
    Reading,
    read_map,
)
from continuous_learning.projects.evaluate_options import read_leave_out_difficult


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


def _pair_matrices(
    reading: Reading,
    numbers: tuple[int, int],
    known: tuple[list[str], list[str]],
    shared: list[str],
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
) -> tuple[list[MaskIndex], list[np.ndarray], list[np.ndarray]]:
    """Read the class maps of both versions and the reference of every image both can be compared on.

    Args:
        reading: where the reference is read from (with the choice to leave the difficult objects out).
        numbers: the numbers of version A and version B.
        known: the classes of version A and of version B, in the order of their cards.
        shared: the classes both versions know.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        The index of the compared images and the confusion matrix of each of them for A and for B.
    """
    labels, project_dir, project_id = reading.labels, reading.project_dir, reading.project_id
    annotation_type, records, leave_out = (
        reading.annotation_type,
        reading.records,
        reading.leave_out_difficult,
    )
    first, second = numbers
    names_a, names_b = known
    position = {name: index for index, name in enumerate(shared)}
    size = len(shared) + 1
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
    return index, matrices_a, matrices_b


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
    size = len(shared) + 1
    project_dir = labels.projects.path_of(project_id)
    leave_out = read_leave_out_difficult(project_dir, annotation_type)
    reading = Reading(
        labels, project_dir, project_id, annotation_type, records, project_dir, [], {}, 0.0, leave_out
    )
    index, matrices_a, matrices_b = _pair_matrices(
        reading, (first, second), (names_a, names_b), shared, entries, groups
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
