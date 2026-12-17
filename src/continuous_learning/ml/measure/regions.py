"""Measure a semantic segmentation model on the reference regions: mIoU, Dice and per-class IoU (NumPy only).

It is the semantic counterpart of ``ml/measure/masks.py`` and keeps the rules of the other measures:

- A reference and an answer are **class maps** ``(height, width)``: the index of a class in ``classes``
  for each pixel, or ``BACKGROUND`` (-1) where no class is. The answer of a model that gives probabilities
  (``region_probs``, ``(classes, height, width)``) becomes a class map with ``class_map`` (argmax; a pixel
  whose best probability is under the threshold is background).
- The images are **streamed**: ``load`` gives one image at a time and only its confusion matrix ``(classes
  + 1, classes + 1)`` of pixel counts is kept (the last row and column are the background), so RAM does
  not depend on the number of images.
- **Per-class IoU** is ``tp / (tp + fp + fn)`` and **Dice** ``2 tp / (2 tp + fp + fn)`` over all the
  pixels of the evaluation (not the mean of the images). **mIoU** (primary) and **mean Dice** are the
  means over classes; a class with no pixel in the reference or in the answer is not a value (NaN) and is
  left out of the mean. **Pixel accuracy** (all pixels, background included) is secondary: a large
  background makes it high.
- Where the reference of an image is not complete (it may not list every region), its background pixels
  are not known to be background, so they are ignored: an answer over them is not counted as wrong.
  ``complete`` says on how many images the background counted.
- The interval is the seeded **group bootstrap** of ``measure_boxes``: the confusion matrices of the
  images are summed with the draws of the groups, so a resample costs one matrix product.
- The floor is ``FLOOR_PER_CLASS`` reference **images** that show the class (a region has no instances to
  count): with fewer in any class the measure says ``not_enough_data`` and gives no mIoU; the classes that
  have enough keep their IoU and Dice.
- A large reference is capped to the frozen, stratified evaluation subset (``SUBSET_CAP``,
  ``evaluation_subset``), or measured on the subset a job chose before it predicted (``chosen_from``).
- For the views, ``images`` lists every image with its ``iou`` (the mean IoU of the classes it has or the
  model answered, over its own pixels) and, per class, its true positive, false positive and false
  negative pixels, worst first; ``agreement_map`` gives the pixels of the overlay of the answer over the
  reference.

The agreement of a person with the reference is the same measure with the class map of the person as the
answer.
"""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.measure.boxes import (
    REFERENCE,
    SMALL_CLASS,
    SOURCES,
    SUBSET_CAP,
    bootstrap_weights,
    groups_in,
    measured_images,
)
from continuous_learning.ml.measure.masks import MaskIndex
from continuous_learning.ml.measure.measure import (
    FLOOR_PER_CLASS,
    MEASURED,
    NO_REFERENCE,
    NOT_ENOUGH_DATA,
    RESAMPLES,
    SEED,
    number,
    steady_estimate,
)
from continuous_learning.ml.measure.primary import MIOU
from continuous_learning.ml.segmentation.mask_matching import MaskReference

ClassMap = NDArray[np.int64]
BACKGROUND = -1
DEFAULT_THRESHOLD = 0.5
SMALL_PIXELS = 1000  # [Estimate] fewer reference pixels in a class than this is a small sample
MATCH, EXTRA, MISSED, WRONG = 1, 2, 3, 4  # the codes of ``agreement_map`` (0 is no region in both)

__all__ = [
    "BACKGROUND",
    "REFERENCE",
    "ImageRegions",
    "RegionMeasure",
    "agreement_map",
    "class_map",
    "difficult_pixels",
    "reference_from_objects",
    "measure_regions",
]


@dataclass(frozen=True)
class ImageRegions:
    """The reference and the answer of one image.

    Attributes:
        image_id: the image id.
        reference: the class map of the reference, ``(height, width)``.
        predicted: the class map of the answer, the same size.
        ignore: ``(height, width)`` pixels left out of the count (the objects flagged difficult, when the
            measure leaves them out), or None for none.
    """

    image_id: str
    reference: ClassMap
    predicted: ClassMap
    ignore: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class RegionMeasure:
    """The measure of a semantic segmentation model and the data of the views.

    Attributes:
        summary: the numbers, for the model card (see ``measure_regions``).
        images: for every image of the evaluation, worst first, its IoU and its pixels per class.
    """

    summary: JsonObject
    images: list[JsonObject]


def class_map(probabilities: NDArray[np.floating], threshold: float = DEFAULT_THRESHOLD) -> ClassMap:
    """Turn the probabilities of a model into a class map: the argmax, or background under the threshold.

    Args:
        probabilities: ``(classes, height, width)``.
        threshold: the best probability a pixel needs to have a class.

    Returns:
        ``(height, width)`` class indices, ``BACKGROUND`` where the best probability is under the threshold.
    """
    best = probabilities.argmax(axis=0).astype(np.int64)
    best[probabilities.max(axis=0) < threshold] = BACKGROUND
    return best


def reference_from_objects(
    objects: Sequence[MaskReference], classes: Sequence[str], shape: tuple[int, int]
) -> ClassMap:
    """Derive the semantic reference of an image from its objects: the union of the masks of each class.

    The measure is chosen by the output of the model, not by the type of the project, so a project of
    objects (polygons and masks) is measured on regions with this reference. Where objects of two classes
    overlap, the class that comes later in ``classes`` takes the pixel.

    Args:
        objects: the masks of the objects of the image, each with its class.
        classes: the class names (the order of the class indices).
        shape: ``(height, width)`` of the image.

    Returns:
        The class map: the class of each pixel, ``BACKGROUND`` where no object is.

    Raises:
        ValueError: if a mask has another size than ``shape``.
    """
    result = np.full(shape, BACKGROUND, dtype=np.int64)
    position = {name: number for number, name in enumerate(classes)}
    for item in sorted((item for item in objects if item.label in position), key=lambda o: position[o.label]):
        if item.mask.shape != shape:
            raise ValueError("the masks of an image must have the same size")
        result[item.mask] = position[item.label]
    return result


def difficult_pixels(objects: Sequence[MaskReference], shape: tuple[int, int]) -> NDArray[np.bool_]:
    """Give the pixels of the objects flagged difficult, which a measure may leave out.

    Args:
        objects: the masks of the objects of the image.
        shape: ``(height, width)`` of the image.

    Returns:
        ``(height, width)`` booleans, true under a difficult object.
    """
    pixels = np.zeros(shape, dtype=bool)
    for item in objects:
        if item.difficult:
            pixels |= item.mask
    return pixels


def agreement_map(reference: ClassMap, predicted: ClassMap) -> NDArray[np.uint8]:
    """Give the pixels of the overlay of an answer over the reference.

    Args:
        reference: the reference class map.
        predicted: the answer class map of the same size.

    Returns:
        ``(height, width)`` codes: 0 no region in both, 1 same class, 2 a region only in the answer, 3 a
        region only in the reference, 4 a region in both with different classes.

    Raises:
        ValueError: if the two maps have different sizes.
    """
    if reference.shape != predicted.shape:
        raise ValueError("the reference and the answer must have the same size")
    own, found = reference != BACKGROUND, predicted != BACKGROUND
    result = np.zeros(reference.shape, dtype=np.uint8)
    result[own & found & (reference == predicted)] = MATCH
    result[~own & found] = EXTRA
    result[own & ~found] = MISSED
    result[own & found & (reference != predicted)] = WRONG
    return result


def confusion(image: ImageRegions, size: int, complete: bool) -> NDArray[np.int64]:
    """Count the pixels of an image by reference class and answer class.

    Args:
        image: the image.
        size: the number of classes plus one (the background is the last index).
        complete: whether the reference lists every region (otherwise its background pixels are ignored).
            The pixels of ``image.ignore`` are not counted at all.

    Returns:
        ``(size, size)`` counts, the rows the reference and the columns the answer.

    Raises:
        ValueError: if the maps differ in size or hold a class index outside the classes.
    """
    if image.reference.shape != image.predicted.shape:
        raise ValueError("the reference and the answer must have the same size")
    maps = (image.reference, image.predicted)
    if any(int(item.min(initial=0)) < BACKGROUND or int(item.max(initial=0)) >= size - 1 for item in maps):
        raise ValueError(f"the class maps of {image.image_id} hold an unknown class")
    rows = np.where(image.reference == BACKGROUND, size - 1, image.reference).reshape(-1)
    columns = np.where(image.predicted == BACKGROUND, size - 1, image.predicted).reshape(-1)
    if image.ignore is not None:
        counted = ~image.ignore.reshape(-1)
        rows, columns = rows[counted], columns[counted]
    counts = np.bincount(rows * size + columns, minlength=size * size).reshape(size, size).astype(np.int64)
    if not complete:
        counts[size - 1, :] = 0
    return counts


def scores(counts: NDArray[np.floating]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the per-class IoU and Dice and the pixel accuracy from confusion matrices.

    Args:
        counts: ``(..., size, size)`` pixel counts (the last row and column are the background).

    Returns:
        Per-class IoU and Dice ``(..., classes)`` and the pixel accuracy ``(...)``; NaN where a denominator
        is 0.
    """
    true = np.diagonal(counts, axis1=-2, axis2=-1)[..., :-1]
    rows = counts.sum(axis=-1)[..., :-1]
    columns = counts.sum(axis=-2)[..., :-1]
    union = rows + columns - true
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, true / union, np.nan)
        dice = np.where(rows + columns > 0, 2 * true / (rows + columns), np.nan)
        total = counts.sum(axis=(-2, -1))
        accuracy = np.where(total > 0, np.diagonal(counts, axis1=-2, axis2=-1).sum(axis=-1) / total, np.nan)
    return iou, dice, accuracy


def mean_of(values: np.ndarray) -> np.ndarray:
    """Average over the last axis, leaving out NaN (NaN when all are).

    Args:
        values: any shape.

    Returns:
        The mean over the last axis.
    """
    seen = ~np.isnan(values)
    total = np.where(seen, values, 0.0).sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean: np.ndarray = np.where(seen.any(axis=-1), total / np.maximum(seen.sum(axis=-1), 1), np.nan)
    return mean


def stream(
    used: Sequence[MaskIndex], load: Callable[[str], ImageRegions], size: int
) -> Iterator[NDArray[np.int64]]:
    """Read the images one at a time and give the confusion matrix of each.

    Args:
        used: the images of the evaluation.
        load: gives the class maps of an image from its id.
        size: the number of classes plus one.

    Yields:
        The confusion matrix of each image, in order.
    """
    for item in used:
        yield confusion(load(item.image_id), size, item.complete)


def image_view(image_id: str, counts: NDArray[np.int64], classes: Sequence[str]) -> JsonObject:
    """Describe one image for the worst-images view.

    Args:
        image_id: the image id.
        counts: its confusion matrix.
        classes: the class names.

    Returns:
        ``{image_id, iou, classes}``: ``iou`` is the mean IoU of the classes that have a pixel in the
        reference or the answer (None when none); each of those classes has ``{class, tp, fp, fn}`` in
        pixels.
    """
    iou, _, _ = scores(counts.astype(np.float64))
    rows = counts.sum(axis=1)[:-1]
    columns = counts.sum(axis=0)[:-1]
    shown: list[JsonObject] = []
    for position, name in enumerate(classes):
        if rows[position] + columns[position] == 0:
            continue
        true = int(counts[position, position])
        shown.append(
            {
                "class": name,
                "tp": true,
                "fp": int(columns[position]) - true,
                "fn": int(rows[position]) - true,
            }
        )
    mean = float(mean_of(iou))
    return {"image_id": image_id, "iou": None if np.isnan(mean) else number(mean), "classes": shown}


def _class_rows(
    used: Sequence[MaskIndex], classes: Sequence[str], counts: NDArray[np.int64]
) -> tuple[list[JsonObject], NDArray[np.int64]]:
    """The row of each class (images that show it, pixels, whether it reaches the floor) and its pixels.

    Args:
        used: the images evaluated.
        classes: the classes of the model, in order.
        counts: the confusion matrix of each image (the last row and column are the background).

    Returns:
        One row per class (``class``, ``images``, ``pixels``, ``enough``) and the reference pixels of each
        class.
    """
    present = np.zeros(len(classes), dtype=np.int64)
    for item in used:
        for label in {entry.label for entry in item.references if not entry.difficult}:
            if label in classes:
                present[list(classes).index(label)] += 1
    pixels = counts.sum(axis=(0, 2))[:-1] if len(counts) else np.zeros(len(classes), dtype=np.int64)
    rows: list[JsonObject] = [
        {
            "class": name,
            "images": int(present[position]),
            "pixels": int(pixels[position]),
            "enough": int(present[position]) >= FLOOR_PER_CLASS,
        }
        for position, name in enumerate(classes)
    ]
    return rows, pixels


def measure_regions(
    index: Sequence[MaskIndex],
    load: Callable[[str], ImageRegions],
    classes: Sequence[str],
    source: str = REFERENCE,
    cap: int | None = SUBSET_CAP,
    resamples: int = RESAMPLES,
    seed: int = SEED,
    chosen_from: int | None = None,
) -> RegionMeasure:
    """Measure the class maps of a semantic segmentation model against the reference class maps.

    Args:
        index: the images of the reference: the classes each one shows (one ``MaskLabel`` per class present
            in its reference), its group and whether it is complete.
        load: gives the reference and the answer of an image from its id (called once per image of the
            evaluation, in order; only that image is in memory).
        classes: the class names; a class map holds the position of a name, or ``BACKGROUND``.
        source: where the reference comes from (``reference``, ``check_set`` or ``cross_validation``).
        cap: the most images evaluated (``SUBSET_CAP``, the cap of every measure; None for no cap).
        resamples: bootstrap resamples.
        seed: the seed of the subset and of the resampling.
        chosen_from: None picks the subset here; otherwise ``index`` is a subset ``choose_subset`` chose among
            that many reference images before they were predicted (see ``measured_images``).

    Returns:
        A ``RegionMeasure``. Its ``summary`` is ``{source, status, n, floor, classes, subset, ...}``: ``n`` is
        ``{images, pixels}`` (the reference pixels of a class; the pixels under a left-out difficult object
        are not counted, and ``left_out`` says how many objects were left out), ``status`` is ``none`` without
        any reference region, ``not_enough_data`` when a class has fewer than ``FLOOR_PER_CLASS`` reference
        images and ``measured`` otherwise, with ``miou``, ``dice`` and ``pixel_accuracy`` (each
        ``{value, low, high}``);
        ``classes`` lists every class with ``images``, ``pixels``, ``enough`` and, at or above the floor,
        its ``iou`` and ``dice`` with interval (a class with no pixel in the answer or the reference of the
        resample is left out of its mean).

    Raises:
        ValueError: if ``source`` is not one of ``SOURCES`` or a class map holds an unknown class.
    """
    if source not in SOURCES:
        raise ValueError(f"unknown source {source!r}")
    used, subset = measured_images(index, cap, seed, chosen_from)
    size = len(classes) + 1
    matrices = list(stream(used, load, size))
    counts = np.stack(matrices) if matrices else np.zeros((0, size, size), dtype=np.int64)
    rows, pixels = _class_rows(used, classes, counts)
    result: JsonObject = {
        "source": source,
        "primary": MIOU,
        "n": {"images": len(used), "pixels": int(pixels.sum())},
        "left_out": sum(entry.difficult for item in used for entry in item.references),
        "floor": FLOOR_PER_CLASS,
        "status": NO_REFERENCE if not pixels.sum() else MEASURED,
        "subset": subset,
        "classes": rows,
    }
    if not pixels.sum():
        return RegionMeasure(result, [])
    weights, group_count = bootstrap_weights(used, resamples, seed)
    complete = [item.complete for item in used]
    result.update(
        groups=group_count,
        resamples=resamples,
        seed=seed,
        complete={"images": int(sum(complete)), "of": len(used)},
        small_sample=any(
            int(row["pixels"]) < SMALL_PIXELS or int(row["images"]) < SMALL_CLASS for row in rows
        ),
    )
    total = counts.sum(axis=0).astype(np.float64)
    resampled = (weights @ counts.reshape(len(used), -1).astype(np.float64)).reshape(-1, size, size)
    iou, dice, accuracy = scores(total)
    iou_b, dice_b, accuracy_b = scores(resampled)
    enough = np.array([bool(row["enough"]) for row in rows])
    for position, row in enumerate(rows):
        if row["enough"]:
            # the groups of the images that show the class: what its IoU is counted on
            units = groups_in(used, counts[:, position, :].sum(axis=1) > 0)
            row["iou"] = steady_estimate(iou_b[:, position], float(iou[position]), units)
            row["dice"] = steady_estimate(dice_b[:, position], float(dice[position]), units)
    views = sorted(
        (image_view(item.image_id, matrix, classes) for item, matrix in zip(used, counts, strict=True)),
        key=lambda view: (view["iou"] is None, view["iou"] or 0.0, str(view["image_id"])),
    )
    if not enough.all():
        result["status"] = NOT_ENOUGH_DATA
        return RegionMeasure(result, views)
    miou_b, mdice_b = mean_of(iou_b), mean_of(dice_b)
    result["miou"] = steady_estimate(miou_b, float(mean_of(iou)), group_count)
    result["dice"] = steady_estimate(mdice_b, float(mean_of(dice)), group_count)
    result["pixel_accuracy"] = steady_estimate(accuracy_b, float(accuracy), group_count)
    return RegionMeasure(result, views)
