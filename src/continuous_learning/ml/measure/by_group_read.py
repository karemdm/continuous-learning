"""Read what a version kept and split its measure by tag, import batch or object size (``by_group.py``).

No model runs: the groups come from what the version kept when it was measured.

- **classification**: the answers it kept (``answers.json``) on the images kept to measure;
- **boxes**: the boxes its measure scored on those images (``measured_boxes.py``, before the score
  threshold, in the order Measure measured them), matched again to the reference boxes at IoU 0.5, so a
  group of every measured image gives the mAP50 of Measure;
- **separate objects (masks)**: the matches it kept (``measure_matches.json``); for the sizes the reference
  masks are read (an object's area) and an unmatched prediction takes the area of its answer;
- **anomaly**: the image scores it kept (``reference_scores.json``), by ``by_group_anomaly.py``.

Only the images kept to measure count, as in Measure: an image a person labelled has left the evaluation, and
an image nearly the same as an example of the version is left out (``similar_to_example``). The answer says
on how many images the version was measured (``measured``).

A tag group has the images with that tag (an image with two tags is in both) and one more group, key None,
has the measured images without any tag. An import batch is named by its folder, never by its path. Regions
(one class per pixel) have no grouping yet, and the anomaly type has no object size: ``groups_not_available``.
"""

from collections.abc import Collection, Mapping, Sequence
from functools import partial
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.parts import part_groups, parts_were_used
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.detection.box_matching import ClassMatches, ImageBoxes, match_dataset
from continuous_learning.ml.detection.measured_boxes import read_measured_boxes
from continuous_learning.ml.embeddings.unknown_report import folder_name
from continuous_learning.ml.measure.by_group import (
    LARGE_FROM,
    SIZE,
    SIZES,
    SMALL_BELOW,
    TAG,
    UNKNOWN,
    Answered,
    MeasuredImage,
    ObjectPart,
    SizedMatches,
    class_measured,
    class_wrong,
    group_rows,
    image_parts,
    object_parts,
    object_wrong,
    objects_measured,
    same_as_classes,
    size_of,
)
from continuous_learning.ml.measure.by_group_anomaly import (
    anomaly_measured,
    anomaly_threshold,
    anomaly_wrong,
    scored_images,
)
from continuous_learning.ml.measure.compare import examples_of
from continuous_learning.ml.measure.compare_boxes import saved_threshold, with_answers
from continuous_learning.ml.measure.compare_boxes_cache import reference_images
from continuous_learning.ml.measure.compare_segment import class_matches
from continuous_learning.ml.measure.compare_segment_sides import eligible
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, MEASURED, RESAMPLES, SEED
from continuous_learning.ml.segmentation.measure import INSTANCES, KeptMatches, Loader, Reading, read_matches
from continuous_learning.ml.versions.measured_set import as_measured
from continuous_learning.ml.versions.models import version_card
from continuous_learning.ml.versions.versions import read_answers
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION

IOU = 0.5
NMS_IOU = 0.5  # not used to read a reference; ``Reading`` needs one


def box_sizes(images: Sequence[ImageBoxes], matches: Sequence[ClassMatches]) -> list[SizedMatches]:
    """Give the size of every reference box and prediction of matches of boxes.

    Args:
        images: the images matched (``bbox`` relative to the image, so ``w * h`` is the share of the image).
        matches: their matches at IoU 0.5 (``match_dataset``).

    Returns:
        The matches with sizes, one per class.
    """
    found: list[SizedMatches] = []
    for match in matches:
        sizes = np.zeros(len(match.score), dtype=np.int64)
        for k, (image, own, partner) in enumerate(
            zip(match.image, match.prediction, match.reference[0], strict=True)
        ):
            item = images[image].references[partner] if partner >= 0 else images[image].predictions[own]
            sizes[k] = size_of(float(item.bbox[2]) * float(item.bbox[3]))
        table = np.zeros((len(images), len(SIZES) + 1), dtype=np.int64)
        for position, image in enumerate(images):
            for item in image.references:
                if item.label == match.label and not item.difficult:
                    table[position, size_of(float(item.bbox[2]) * float(item.bbox[3]))] += 1
        found.append(SizedMatches(match, sizes, table))
    return found


def mask_sizes(
    kept: KeptMatches,
    used: Sequence[str],
    answers: Mapping[str, JsonObject],
    areas: Mapping[str, list[tuple[str, float]]] | None,
) -> list[SizedMatches]:
    """Rebuild the matches a version of masks kept on some images, with the size of every object.

    Args:
        kept: what the version kept.
        used: the measured images.
        answers: image id to its answer (``{masks: [{class, score, area}]}``), for an unmatched prediction.
        areas: image id to ``(class, share of the image)`` of each reference mask, in order; None leaves every
            size ``UNKNOWN`` (a grouping of images does not need them).

    Returns:
        The matches with sizes, one per class.
    """
    position = {image_id: index for index, image_id in enumerate(used)}
    labels = sorted({name for image_id in used for name in kept.references[image_id]} | set(kept.predictions))
    found: list[SizedMatches] = []
    for label in labels:
        counts = np.array([kept.references[image_id].get(label, 0) for image_id in used], dtype=np.int64)
        match = class_matches(kept, label, position, counts)
        table = np.zeros((len(used), len(SIZES) + 1), dtype=np.int64)
        table[:, UNKNOWN] = counts
        sizes = np.full(len(match.score), UNKNOWN, dtype=np.int64)
        if areas is not None:
            table[:, UNKNOWN] = 0
            for index, image_id in enumerate(used):
                for name, share in areas[image_id]:
                    table[index, size_of(share)] += name == label
            for k, (image, score, partner) in enumerate(
                zip(match.image, match.score, match.reference[0], strict=True)
            ):
                image_id = used[image]
                area: float | None = (
                    areas[image_id][partner][1]
                    if partner >= 0
                    else answer_area(answers, image_id, label, score)
                )
                sizes[k] = size_of(area)
        found.append(SizedMatches(match, sizes, table))
    return found


def answer_area(answers: Mapping[str, JsonObject], image_id: str, label: str, score: float) -> float | None:
    """Find the area of a predicted mask in the answer of its image.

    Args:
        answers: image id to its answer.
        image_id: the image.
        label: the class of the prediction.
        score: its score (both are rounded to 6 decimals when kept).

    Returns:
        The share of the image it covers, or None when no mask of the answer has that class and score.
    """
    for item in answers.get(image_id, {}).get("masks", []):
        if str(item.get("class")) == label and abs(float(item.get("score", -1.0)) - score) < 1e-6:
            area = item.get("area")
            return None if area is None else float(area)
    return None


def reference_areas(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    project_id: str,
    annotation_type: str,
    used: Sequence[str],
    leave_out: bool = False,
) -> dict[str, list[tuple[str, float]]]:
    """Read the reference masks of some images and the share of the image each covers.

    Args:
        labels: the label store.
        records: image id to its record (the size).
        project_id: the project.
        annotation_type: the annotation type of polygons and masks.
        used: the images.
        leave_out: the measure left the difficult masks out: each keeps its place in the list, with no class
            (``""``), so no size counts it.

    Returns:
        Image id to ``(class, share)`` of each reference mask, in the order the measure matched them.
    """
    project_dir = labels.projects.path_of(project_id)
    reading = Reading(
        labels, project_dir, project_id, annotation_type, records, project_dir, (), {}, NMS_IOU, leave_out
    )
    loader = Loader(reading, INSTANCES)
    return {
        image_id: [
            (
                "" if item.difficult else item.label,
                float(np.count_nonzero(item.mask)) / max(item.mask.size, 1),
            )
            for item in loader.reference(image_id)
        ]
        for image_id in used
    }


def image_keys(
    by: str, used: Sequence[str], records: Mapping[str, ImageRecord], tags: Mapping[str, list[str]]
) -> list[list[str]]:
    """Give the keys of the measured images for a grouping of images.

    Args:
        by: ``tag`` or ``batch``.
        used: the measured images.
        records: image id to its record (its import folder).
        tags: image id to its tags.

    Returns:
        The keys of each image: its tags, or the name of the folder it was imported from.
    """
    if by == TAG:
        return [list(tags.get(image_id, [])) for image_id in used]
    return [[folder_name(records[image_id].group) if image_id in records else ""] for image_id in used]


def classification_rows(
    used: Sequence[Answered], keys: list[list[str]], untagged: bool, resamples: int, seed: int
) -> list[JsonObject]:
    """Measure a classifier by group of images.

    Args:
        used: the measured images with their reference and answer.
        keys: the keys of each image.
        untagged: add the group of the images without a key.
        resamples: bootstrap resamples.
        seed: the seed.

    Returns:
        The rows of ``group_rows`` with ``macro_f1`` and, for a much worse group, its wrong images.
    """
    score = partial(class_measured, used, resamples=resamples, seed=seed)
    every = list(range(len(used)))
    return group_rows(image_parts(keys, untagged), score, "macro_f1", partial(class_wrong, used), every)


def anomaly_rows(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    tags: Mapping[str, list[str]],
    project_id: str,
    annotation_type: str,
    number: int,
    by: str,
    kept: Mapping[str, LabelEntry | None],
    near: Mapping[str, str],
    resamples: int,
    seed: int,
) -> tuple[int, list[JsonObject], bool]:
    """Measure a version of the anomaly type by group of images (``by_group_anomaly.py``).

    Args:
        labels: the label store.
        records: image id to its record (its import folder).
        tags: image id to its tags.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        by: ``tag`` or ``batch``.
        kept: image id to label index entry (images near an example already left out).
        near: image id to near-duplicate group.
        resamples: bootstrap resamples.
        seed: the seed.

    Returns:
        How many images the version was measured on, the rows of ``group_rows`` with ``auroc``, and whether
        the groups are the sides again (``same_as_classes``: one folder of Normal images, one of defects).

    Raises:
        GroupsNotAvailable: ``answers_not_kept`` if the version kept no scores.
    """
    project_dir = labels.projects.path_of(project_id)
    folders = {image_id: record.group for image_id, record in records.items()}
    by_part = parts_were_used(project_dir, annotation_type, [number])
    parts = part_groups(list(kept), folders, near, by_part)
    normal = normal_class(labels.projects.get(project_id), annotation_type)
    scored = scored_images(project_dir, number, kept, normal, parts)
    if not scored:
        return 0, [], False
    named = image_keys(by, [image.image_id for image in scored], records, tags)
    threshold = anomaly_threshold(version_card(project_dir, annotation_type, number))
    score = partial(anomaly_measured, scored, resamples=resamples, seed=seed)
    wrong = partial(anomaly_wrong, scored, threshold)
    every = list(range(len(scored)))
    rows = group_rows(image_parts(named, by == TAG), score, "auroc", wrong, every)
    return len(scored), rows, same_as_classes(named, [str(image.abnormal) for image in scored])


def answered_images(
    project_dir: Path, number: int, kept: Mapping[str, LabelEntry | None], groups: Mapping[str, str]
) -> list[Answered]:
    """List the images kept to measure a classifier answered.

    Args:
        project_dir: the project folder.
        number: the version.
        kept: image id to label index entry (images near an example already left out).
        groups: image id to near-duplicate group.

    Returns:
        The images with their reference and answer, by id.

    Raises:
        GroupsNotAvailable: ``answers_not_kept`` if the version kept no answers.
    """
    answers = read_answers(project_dir, number)
    if answers is None:
        raise GroupsNotAvailable(number, "answers_not_kept")
    return [
        Answered(image_id, entry.reference, str(answers[image_id]["class"]), groups.get(image_id))
        for image_id, entry in sorted(kept.items())
        if entry is not None and entry.in_evaluation and entry.reference is not None and image_id in answers
    ]


def object_matches(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    project_id: str,
    annotation_type: str,
    number: int,
    kept: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
    sized: bool,
    only: Collection[str] | None = None,
) -> tuple[list[str], list[SizedMatches]]:
    """Read the matches of a version of boxes or of separate objects on the images kept to measure.

    Args:
        labels: the label store.
        records: image id to its record.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        kept: image id to label index entry (images near an example already left out).
        groups: image id to near-duplicate group.
        sized: read the size of every object (masks only; boxes always have it).
        only: keep these images only (the images two versions both answered); None keeps every one.

    Returns:
        The measured images and the matches of every class with sizes.

    Raises:
        GroupsNotAvailable: ``measure_not_kept`` for a version of boxes measured before it kept the boxes
            it scored, ``answers_not_kept`` for masks if the version kept nothing to group, ``output`` for a
            version of regions.
    """
    project_dir = labels.projects.path_of(project_id)
    if annotation_type in BOX_TYPES:
        scored = read_measured_boxes(project_dir, number)
        if scored is None:
            raise GroupsNotAvailable(number, "measure_not_kept")
        references = {
            i.image_id: i for i in reference_images(labels, project_id, annotation_type, kept, groups)
        }
        wanted = [i for i in kept if i in references and i in scored and (only is None or i in only)]
        images = with_answers([references[i] for i in wanted], scored)  # in the order Measure measured
        return [image.image_id for image in images], box_sizes(images, match_dataset(images, (IOU,)))
    answers = read_answers(project_dir, number)
    if version_card(project_dir, annotation_type, number).get("output") != INSTANCES:
        raise GroupsNotAvailable(number, "output")
    matches = read_matches(project_dir, number)
    if matches is None:
        raise GroupsNotAvailable(number, "answers_not_kept")
    used = [i for i in eligible(kept) if i in matches.references and (only is None or i in only)]
    card = version_card(project_dir, annotation_type, number)
    leave_out = bool(
        card.get("measure", {}).get("leave_out_difficult")
    )  # what the kept matches were made with
    areas = reference_areas(labels, records, project_id, annotation_type, used, leave_out) if sized else None
    return used, mask_sizes(matches, used, answers or {}, areas)


def group_metrics(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    tags: Mapping[str, list[str]],
    project_id: str,
    annotation_type: str,
    number: int,
    by: str,
    groups: Mapping[str, str],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> JsonObject:
    """Split the measure of a version by tag, import batch or object size.

    Args:
        labels: the label store.
        records: image id to its record.
        tags: image id to its tags.
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        by: ``tag``, ``batch`` or ``size``.
        groups: image id to near-duplicate group.
        resamples: bootstrap resamples.
        seed: the seed.

    Returns:
        ``{model, by, metric, unit, measured, similar_to_example, floor, groups, same_as_classes, resamples,
        seed}`` (``floor`` per class, or per side for anomaly; ``same_as_classes`` true when each group is one
        class and each class one group, so the split repeats the measure per class) and, by size, ``sizes``
        (``{names, small_below, large_from}``, the cut-offs as shares of the image).
        ``groups`` are the rows of ``by_group.group_rows`` (``group`` the tag, folder or size; None for the
        images without a tag; a much worse group with ``rest``, ``errors`` and ``error_ids``); ``measured``
        the images the version was measured on. The metric is ``macro_f1`` (classification), ``map50``
        (boxes), ``mask_map50`` (separate objects) or ``auroc`` (anomaly).

    Raises:
        ModelNotFound: if the version does not exist.
        GroupsNotAvailable: ``size`` for a grouping by size of a type without objects, ``type`` for a type
            without a grouping, and the reasons of ``object_matches`` and ``answered_images``.
    """
    project_dir = labels.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    is_objects = annotation_type in BOX_TYPES or annotation_type in SHAPE_TYPES
    if annotation_type not in (CLASSIFICATION, ANOMALY) and not is_objects:
        raise GroupsNotAvailable(number, "type")
    if by == SIZE and not is_objects:
        raise GroupsNotAvailable(number, "size")
    measured, groups = as_measured(
        project_dir, number, open_entries(labels, project_id, annotation_type), groups
    )
    entries, left_out = kept_apart(measured, examples_of(project_dir, (number,)), groups)
    result: JsonObject = {
        "model": number,
        "by": by,
        "similar_to_example": left_out,
        "floor": FLOOR_PER_CLASS,
        "same_as_classes": False,
        "resamples": resamples,
        "seed": seed,
    }
    if by == SIZE:
        result["sizes"] = {"names": list(SIZES), "small_below": SMALL_BELOW, "large_from": LARGE_FROM}
    if annotation_type == ANOMALY:
        count, rows, repeats = anomaly_rows(
            labels, records, tags, project_id, annotation_type, number, by, entries, groups, resamples, seed
        )
        found = {
            "metric": "auroc",
            "unit": "images",
            "measured": count,
            "groups": rows,
            "same_as_classes": repeats,
        }
        return {**result, **found, "floor": FLOOR_PER_SIDE}
    if not is_objects:
        answered = answered_images(project_dir, number, entries, groups)
        named = image_keys(by, [image.image_id for image in answered], records, tags)
        rows = classification_rows(answered, named, by == TAG, resamples, seed) if answered else []
        repeats = same_as_classes(named, [image.truth for image in answered])
        found = {"metric": "macro_f1", "unit": "images", "measured": len(answered), "groups": rows}
        return {**result, **found, "same_as_classes": repeats}
    used, classes = object_matches(
        labels, records, project_id, annotation_type, number, entries, groups, by == SIZE
    )
    keys = None if by == SIZE else image_keys(by, used, records, tags)
    images = [MeasuredImage(image_id, groups.get(image_id)) for image_id in used]
    score = partial(objects_measured, classes, images, resamples=resamples, seed=seed)
    metric = "map50" if annotation_type in BOX_TYPES else "mask_map50"
    wrong = partial(object_wrong, classes, used, saved_threshold(card))
    parts = object_parts(keys, len(used), by == TAG)
    every = ObjectPart(np.ones(len(used), dtype=bool))
    withheld = card.get("measure", {}).get("status", MEASURED) != MEASURED  # no headline: no group number
    rows = group_rows(parts, score, metric, wrong, every, withheld) if used else []
    return {**result, "metric": metric, "unit": "objects", "measured": len(used), "groups": rows}
