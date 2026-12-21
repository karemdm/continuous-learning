"""Measure a segmentation version on the reference and keep what the views of the Measure tab need.

The reference is what a person kept to measure: the polygons and masks of the images still in the
evaluation (``LabelEntry.in_evaluation``). The measure follows the **output of the model**, not the type of
the project (docs/models/evaluation.md 3):

- ``instance_masks``: each predicted mask is matched to a reference mask by mask IoU
  (``ml/measure/masks.py``): mask mAP50 with its interval, recall and precision, and the worst
  images by mask IoU;
- ``region_probs``: the pixels of each class are compared with the union of the reference objects of the
  class (``reference_from_objects`` of ``ml/measure/regions.py``): mIoU, Dice and the IoU of each
  class, and the worst images by IoU.

The predictions are read one image at a time from the prediction folder the worker wrote, so the memory does
not depend on the number of images. A reference image the worker did not answer is counted in
``without_answer`` and left out of the numbers.

A reference image in the near-duplicate group of an example of the version is never measured
(``groups.kept_apart``); the measure counts it in ``similar_to_example``.

A training predicts every image nobody labelled anyway, for its suggestions, so its measure picks the frozen
subset of a large reference among the images that were answered. Measure again predicts only to measure, so it
chooses the subset first (``choose_reference``, the same pick among the reference images the store has), asks
the worker for those images alone and measures them as they are (``measure_reference`` with ``subset``).

Next to the card a version keeps ``measure_views.json`` (the worst images, with their matches or their
pixels per class: no pixel of a mask) and, for regions, one 8-bit PNG per measured image in
``measure_maps/`` with the class of each predicted pixel (0 is no class, ``n`` is the class at position
``n - 1`` of the card). The overlay of the Measure tab compares it with the reference of the moment it is
asked for (``agreement_codes``).

For objects it also keeps ``measure_matches.json`` (``write_matches``): the score of every prediction and
the reference mask it was matched to, which is what the comparison of two versions
(``ml/measure/compare_segment.py``) needs to work out the mask mAP50 of both on the same images.
"""

import io
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.core.errors_ml import NoMeasureOverlay
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import shape_dataset_item
from continuous_learning.ml.measure.boxes import REFERENCE, SUBSET_CAP, Subset, choose_subset
from continuous_learning.ml.measure.masks import MaskIndex, MaskLabel, measure_instance_masks
from continuous_learning.ml.measure.regions import (
    ClassMap,
    ImageRegions,
    agreement_map,
    difficult_pixels,
    measure_regions,
    reference_from_objects,
)
from continuous_learning.ml.segmentation.mask_data import reference_masks
from continuous_learning.ml.segmentation.mask_matching import (
    ImageMasks,
    MaskMatches,
    MaskPrediction,
    MaskReference,
)
from continuous_learning.ml.segmentation.mask_predictions import (
    read_instances,
    read_regions,
    region_class_map,
    suppress_masks,
)
from continuous_learning.ml.versions.models import version_dir
from continuous_learning.projects.evaluate_options import read_leave_out_difficult
from continuous_learning.projects.image_records import ImageRecord

FORMAT_VERSION = 1
VIEWS_FILE = "measure_views.json"
MATCHES_FILE = "measure_matches.json"
MAPS_FOLDER = "measure_maps"
INSTANCES = "instance_masks"
REGIONS = "region_probs"
MAX_CLASSES = 254  # a kept map is an 8-bit PNG and 0 is no class

__all__ = [
    "KeptMatches",
    "SegmentMeasure",
    "agreement_codes",
    "choose_reference",
    "measure_reference",
    "overlay_png",
    "read_map",
    "read_matches",
    "read_views",
    "reference_images",
    "write_matches",
    "write_views",
]


@dataclass(frozen=True)
class SegmentMeasure:
    """The measure of a segmentation version on the reference.

    Attributes:
        summary: the numbers of the card (``measure_masks`` or ``measure_regions``) with ``output`` and
            ``without_answer``: the reference images the worker did not answer.
        images: the worst images first (a view each: ``image_id``, ``iou`` and the matches or the classes).
        maps: for regions, image id to the class map the model predicted (an index into the classes of the
            version, ``BACKGROUND`` where none); empty for objects.
        matches: for objects, the matched predictions of every class (``write_matches`` keeps them for the
            comparison of two versions); None for regions and without a reference mask.
    """

    summary: JsonObject
    images: list[JsonObject]
    maps: dict[str, ClassMap]
    matches: MaskMatches | None = None


@dataclass(frozen=True)
class Reading:
    """What the loaders need to read the files and the reference of the images.

    Attributes:
        labels: the label store.
        project_dir: the project folder.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        records: image id to its record (the size).
        folder: the prediction folder (``instances`` or ``regions``).
        classes: the class ids of the version, in the order of the card.
        thresholds: class id to the threshold of its region.
        nms_iou: the mask IoU of the non-maximum suppression of objects.
        leave_out_difficult: mark the polygons flagged difficult as left out of the measure (the choice of
            Evaluate; ``measure_reference`` reads it).
    """

    labels: Labels
    project_dir: Path
    project_id: str
    annotation_type: str
    records: Mapping[str, ImageRecord]
    folder: Path
    classes: Sequence[str]
    thresholds: Mapping[str, float]
    nms_iou: float
    leave_out_difficult: bool = False


class Loader:
    """Give the reference and the answer of an image when asked, remembering what the views need.

    Attributes:
        reading: how to read the files and the reference.
        output: ``instance_masks`` or ``region_probs``.
        maps: for regions, the class map predicted for each image read.
    """

    def __init__(self, reading: Reading, output: str) -> None:
        """Keep how to read.

        Args:
            reading: how to read the files and the reference.
            output: ``instance_masks`` or ``region_probs``.
        """
        self.reading = reading
        self.output = output
        self.maps: dict[str, ClassMap] = {}

    def reference(self, image_id: str) -> list[MaskReference]:
        """Read the reference objects of an image as masks.

        Args:
            image_id: the image.

        Returns:
            One mask per object (a polygon is painted at the size of the image), flagged difficult when the
            measure leaves those out.
        """
        reading, record = self.reading, self.reading.records[image_id]
        found = reading.labels.get(
            reading.project_id, image_id, annotation_type=reading.annotation_type
        ).reference
        if found is None:
            return []
        line = shape_dataset_item(
            reading.project_dir, image_id, found.objects, found.complete, (), reading.leave_out_difficult
        )
        objects = [] if line is None else list(line["objects"])
        return reference_masks({"w": record.width, "h": record.height, "objects": objects})

    def instances(self, image_id: str) -> ImageMasks:
        """Give the reference masks and the masks predicted for an image (after the NMS, any score).

        Args:
            image_id: the image.

        Returns:
            The masks of both.
        """
        reading, record = self.reading, self.reading.records[image_id]
        found = read_instances(
            reading.folder / f"{image_id}.npz", reading.classes, (record.width, record.height), 0.0
        )
        kept = suppress_masks(found, reading.nms_iou)
        guesses = [MaskPrediction(item.class_id, item.mask, item.score) for item in kept]
        return ImageMasks(image_id, self.reference(image_id), guesses)

    def regions(self, image_id: str) -> ImageRegions:
        """Give the reference class map and the predicted one of an image.

        Args:
            image_id: the image.

        Returns:
            The two class maps, indices into the classes of the version.
        """
        reading, record = self.reading, self.reading.records[image_id]
        size = (record.width, record.height)
        region = read_regions(reading.folder / f"{image_id}.npz", reading.classes)
        predicted = region_class_map(region, size, reading.thresholds)
        self.maps[image_id] = predicted
        objects = self.reference(image_id)
        shape = (record.height, record.width)
        ignore = difficult_pixels(objects, shape) if reading.leave_out_difficult else None
        return ImageRegions(
            image_id, reference_from_objects(objects, reading.classes, shape), predicted, ignore
        )

    def __call__(self, image_id: str) -> ImageMasks | ImageRegions:
        """Read an image for the measure of the output of the version.

        Args:
            image_id: the image.

        Returns:
            Its masks (``instance_masks``) or its class maps (``region_probs``).
        """
        return self.instances(image_id) if self.output == INSTANCES else self.regions(image_id)


def reference_images(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images that are still in the evaluation: the ones a person kept to measure and did not label.

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids, in the order of ``entries``.
    """
    return [
        image_id
        for image_id, entry in entries.items()
        if entry is not None and entry.in_evaluation and entry.reference is not None
    ]


def reference_index(
    reading: Reading, ids: Sequence[str], entries: Mapping[str, LabelEntry | None], groups: Mapping[str, str]
) -> list[MaskIndex]:
    """Tell, for each reference image, the classes it shows, its group and whether it is complete.

    Args:
        reading: how to read the reference (the label store, the project and the type).
        ids: the reference images.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        One index entry per image.
    """
    index: list[MaskIndex] = []
    for image_id in ids:
        found = reading.labels.get(
            reading.project_id, image_id, annotation_type=reading.annotation_type
        ).reference
        names = [] if found is None else [str(item["class"]) for item in found.objects]
        complete = found is not None and found.complete
        marks = [] if found is None else [item.get("difficult") is True for item in found.objects]
        labels_of = [
            MaskLabel(name, reading.leave_out_difficult and mark)
            for name, mark in zip(names, marks, strict=True)
        ]
        index.append(MaskIndex(image_id, labels_of, groups.get(image_id), complete))
    return index


def choose_reference(
    reading: Reading,
    entries: Mapping[str, LabelEntry | None],
    examples: Collection[str],
    groups: Mapping[str, str],
) -> Subset:
    """Choose the reference images a version is measured on, before it predicts them.

    The images are those still in the evaluation that the image store has, but the ones nearly the same as an
    example of the version (``groups.kept_apart``); a large reference is cut to the frozen, stratified subset
    of ``SUBSET_CAP`` images, which depends only on their ids and classes, so a job that resumes chooses the
    same images. Only the label store is read; the prediction folder is not.

    Args:
        reading: how to read the reference (the label store, the project, the type and the image records).
        entries: image id to label index entry.
        examples: the images the version learned from.
        groups: image id to near-duplicate group.

    Returns:
        The chosen images, how many reference images they were chosen from and the cap.
    """
    kept, _ = kept_apart(entries, examples, groups)
    wanted = [image_id for image_id in reference_images(kept) if image_id in reading.records]
    return choose_subset(reference_index(reading, wanted, entries, {}), SUBSET_CAP)


def measure_reference(
    reading: Reading,
    output: str,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    score_threshold: float,
    examples: Collection[str],
    subset: Subset | None = None,
) -> SegmentMeasure:
    """Measure the predictions of a version on the reference images that are still in the evaluation.

    The choice "Leave out difficult objects" of Evaluate (``projects/evaluate_options.py``) is read here, so a
    measure keeps what it was made with (``leave_out_difficult`` of the summary): a polygon flagged difficult
    is then not counted as a miss, not counted in ``n``, and a prediction that matches only it is ignored (for
    regions, its pixels are not counted).

    Args:
        reading: how to read the files and the reference (``leave_out_difficult`` is set from the project).
        output: ``instance_masks`` or ``region_probs``.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        score_threshold: the score of recall and precision of objects (regions have no score).
        examples: the images the version learned from: a reference image in the near-duplicate group of one
            is left out (``groups.kept_apart``) and counted in ``similar_to_example``.
        subset: the images ``choose_reference`` chose before they were predicted: only they are measured,
            without choosing again, and the measure records the number they were chosen from. None measures
            the subset of the reference images that have an answer.

    Returns:
        The measure, its views and, for regions, the predicted class maps.

    Raises:
        WorkerProtocol: if a prediction file breaks the format.
        ValueError: if the version has more than ``MAX_CLASSES`` classes and gives regions.
    """
    measuring, similar = kept_apart(entries, examples, groups)
    leave_out = read_leave_out_difficult(reading.project_dir, reading.annotation_type)
    reading = replace(reading, leave_out_difficult=leave_out)
    chosen = reference_images(measuring) if subset is None else subset.ids
    wanted = [image_id for image_id in chosen if image_id in reading.records]
    ids = [image_id for image_id in wanted if (reading.folder / f"{image_id}.npz").is_file()]
    loader = Loader(reading, output)
    index = reference_index(reading, ids, entries, groups)
    cap, total = (SUBSET_CAP, None) if subset is None else (subset.cap, subset.total)
    if output == INSTANCES:
        found = measure_instance_masks(
            index,
            loader.instances,
            REFERENCE,
            score_threshold,
            cap,
            chosen_from=total,
            classes=reading.classes,
        )
        summary, views, kept = found.summary, found.images, found.matches
    else:
        if len(reading.classes) > MAX_CLASSES:
            raise ValueError(f"at most {MAX_CLASSES} classes can be measured")
        measured = measure_regions(
            index, loader.regions, list(reading.classes), REFERENCE, cap, chosen_from=total
        )
        summary, views, kept = measured.summary, measured.images, None
    summary = {
        **summary,
        "output": output,
        "leave_out_difficult": leave_out,
        "without_answer": len(wanted) - len(ids),
        "similar_to_example": similar,
    }
    return SegmentMeasure(summary, views, loader.maps, kept)


def write_views(
    project_dir: Path, number: int, views: Sequence[JsonObject], maps: Mapping[str, ClassMap]
) -> None:
    """Keep the views of a measure next to the card, replacing the ones of an earlier measure.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        views: the worst images first.
        maps: image id to the class map predicted (regions only).
    """
    folder = version_dir(project_dir, number)
    write_json(folder / VIEWS_FILE, {"format_version": FORMAT_VERSION, "images": list(views)})
    target = folder / MAPS_FOLDER
    for old in target.glob("*.png"):
        old.unlink()
    if not maps:
        return
    target.mkdir(parents=True, exist_ok=True)
    for image_id, found in maps.items():
        buffer = io.BytesIO()
        Image.fromarray((found + 1).astype(np.uint8)).save(buffer, format="PNG", optimize=True)
        (target / f"{image_id}.png").write_bytes(buffer.getvalue())


def read_views(project_dir: Path, number: int) -> list[JsonObject] | None:
    """Read the views kept with a version.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        The worst images first, or None when the version was not measured.

    Raises:
        DamagedFile: if the file cannot be read.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = version_dir(project_dir, number) / VIEWS_FILE
    if not path.is_file():
        return None
    return [dict(item) for item in read_json(path, FORMAT_VERSION)["images"]]


def read_map(project_dir: Path, number: int, image_id: str) -> ClassMap | None:
    """Read the class map a version predicted for a measured image.

    Args:
        project_dir: the project folder.
        number: the version.
        image_id: the image.

    Returns:
        ``(height, width)`` indices into the classes of the version (``BACKGROUND`` for none), or None when
        the version kept no map of the image.
    """
    path = version_dir(project_dir, number) / MAPS_FOLDER / f"{image_id}.png"
    if not path.is_file():
        return None
    with Image.open(path) as image:
        codes = np.asarray(image, dtype=np.int64)
    return codes - 1


def agreement_codes(reference: ClassMap, predicted: ClassMap) -> np.ndarray:
    """Give the codes of the overlay of a predicted class map over the reference, as an 8-bit image.

    Args:
        reference: the reference class map.
        predicted: the predicted one, of the same size.

    Returns:
        ``(height, width)`` uint8: 0 no region in both, 1 same class, 2 extra (predicted, not in the
        reference), 3 missed (in the reference, not predicted), 4 a region in both with different classes.

    Raises:
        ValueError: if the two maps differ in size.
    """
    return agreement_map(reference, predicted)


def overlay_png(
    labels: Labels,
    images: Mapping[str, ImageRecord],
    project_dir: Path,
    project_id: str,
    annotation_type: str,
    card: JsonObject,
    image_id: str,
) -> bytes:
    """Give the overlay of what a version predicted over the reference of an image, as an 8-bit PNG of codes.

    Args:
        labels: the label store.
        images: image id to its record.
        project_dir: the project folder.
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        card: the card of the version.
        image_id: the image.

    Returns:
        The PNG: the codes of ``agreement_codes`` (0 to 4), the size of the image.

    Raises:
        NoMeasureOverlay: if the version does not give regions (``no_regions``), kept no map of the image
            (``no_map``) or the image is not in the reference now (``no_reference``).
    """
    if card.get("output") != REGIONS:
        raise NoMeasureOverlay(image_id, "no_regions")
    number = int(card["number"])
    predicted = read_map(project_dir, number, image_id)
    record = images.get(image_id)
    if predicted is None or record is None:
        raise NoMeasureOverlay(image_id, "no_map")
    reading = Reading(labels, project_dir, project_id, annotation_type, images, project_dir, [], {}, 0.0)
    if labels.get(project_id, image_id, annotation_type=annotation_type).reference is None:
        raise NoMeasureOverlay(image_id, "no_reference")
    classes = [str(name) for name in card["classes"]]
    truth = reference_from_objects(
        Loader(reading, REGIONS).reference(image_id), classes, (record.height, record.width)
    )
    buffer = io.BytesIO()
    Image.fromarray(agreement_codes(truth, predicted)).save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


@dataclass(frozen=True)
class KeptMatches:
    """The matched predictions a version kept of the images it was measured on.

    Attributes:
        references: image id to the class to the number of reference masks (only classes that have one);
            every measured image is a key, with ``{}`` when it had no reference mask.
        predictions: class to ``(image id, score, matched reference)`` of each prediction, best score first;
            the reference is its position among the reference masks of the image, ``UNMATCHED`` for a false
            positive, ``IGNORED`` for a prediction on a left-out difficult mask (neither a hit nor a false
            positive).
        left_out: image id to how many difficult reference masks were left out (only images that had some).
    """

    references: dict[str, dict[str, int]]
    predictions: dict[str, list[tuple[str, float, int]]]
    left_out: dict[str, int] = field(default_factory=dict)


def write_matches(project_dir: Path, number: int, found: MaskMatches | None) -> None:
    """Keep the matched predictions of a measure next to the card, replacing the ones of an earlier measure.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        found: the matches of the measure; None removes the file (a version of regions, or no reference).
    """
    path = version_dir(project_dir, number) / MATCHES_FILE
    if found is None:
        path.unlink(missing_ok=True)
        return
    references: dict[str, dict[str, int]] = {image_id: {} for image_id in found.image_ids}
    predictions: dict[str, list[list[object]]] = {}
    for match in found.classes:
        for position, count in enumerate(match.references):
            if count > 0:
                references[found.image_ids[position]][match.label] = int(count)
        predictions[match.label] = [
            [found.image_ids[int(image)], round(float(score), 6), int(partner)]
            for image, score, partner in zip(match.image, match.score, match.reference[0], strict=True)
        ]
    left_out = {
        image_id: count for image_id, count in zip(found.image_ids, found.left_out, strict=True) if count
    }
    write_json(
        path,
        {
            "format_version": FORMAT_VERSION,
            "references": references,
            "predictions": predictions,
            "left_out": left_out,
        },
    )


def read_matches(project_dir: Path, number: int) -> KeptMatches | None:
    """Read the matched predictions kept with a version.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        The matches, or None when the version kept none (a version of regions, made before they were kept, or
        measured without a reference mask).

    Raises:
        DamagedFile: if the file cannot be read.
        UnsupportedFormatVersion: if it is newer than this version understands.
    """
    path = version_dir(project_dir, number) / MATCHES_FILE
    if not path.is_file():
        return None
    data = read_json(path, FORMAT_VERSION)
    return KeptMatches(
        {
            str(key): {str(name): int(count) for name, count in value.items()}
            for key, value in data["references"].items()
        },
        {
            str(label): [(str(row[0]), float(row[1]), int(row[2])) for row in rows]
            for label, rows in data["predictions"].items()
        },
        {str(key): int(count) for key, count in data.get("left_out", {}).items()},
    )
