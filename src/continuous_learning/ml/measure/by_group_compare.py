"""Compare two versions by group: tag, import batch or object size, on the images both answered.

The groups are those of ``by_group_read.py``, read from what each version kept (no model runs). The two
versions are judged on exactly the same images: the images kept to measure that **both** answered (scored, for
the anomaly type); an image in the near-duplicate group of an example of either version is left out of both
(``similar_to_example``). Each group gives the metric of the type for A and for B with their intervals, by the
code of the measure of one version and with its floor, kept for reading.

**Change.** Both versions answered the same images, so a group is judged as the headline of Compare is: by the
**paired** difference B - A (``difference``, ``{value, low, high}``), with the same group bootstrap, resamples
and seed. ``change`` is ``better`` when its whole interval is above 0, ``worse`` when below, else
``no_clear_difference``:

- **classification**: the macro-F1 difference of ``compare.paired_difference`` (the recall difference for a
  group of one class), held back as ``no_clear_difference`` with ``blocked`` true when fewer than
  ``compare.DISCORDANT_FLOOR`` images right for one version only support it (``discordant``);
- **anomaly**: the image AUROC difference of ``compare_anomaly.paired_auroc_difference`` (no discordant
  images: a score is not right or wrong on its own);
- **boxes and separate objects**: the mAP50 difference from one draw shared by both versions, as
  ``compare_boxes``.
"""

from collections.abc import Callable, Mapping, Sequence
from functools import partial

import numpy as np

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.compare_anomaly import paired_auroc_difference
from continuous_learning.ml.anomaly.learn_state import normal_class
from continuous_learning.ml.anomaly.parts import part_groups, parts_were_used
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.measure.boxes import bootstrap_weights, resampled_ap
from continuous_learning.ml.measure.by_group import (
    LARGE_FROM,
    SIZE,
    SIZES,
    SMALL_BELOW,
    TAG,
    Answered,
    MeasuredImage,
    ObjectPart,
    SizedMatches,
    class_measured,
    compare_rows,
    image_parts,
    object_parts,
    objects_measured,
    selected,
)
from continuous_learning.ml.measure.by_group_anomaly import Scored, anomaly_measured, ranked, scored_images
from continuous_learning.ml.measure.by_group_read import answered_images, image_keys, object_matches
from continuous_learning.ml.measure.compare import (
    discordant_pairs,
    examples_of,
    guarded,
    paired_difference,
    verdict_of,
)
from continuous_learning.ml.measure.compare_boxes import paired, point_ap, recall_of
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, RESAMPLES, SEED, estimate
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION

Rows = tuple[int, list[JsonObject]]


def class_difference(
    first: Sequence[Answered], second: Sequence[Answered], chosen: Sequence[int]
) -> JsonObject:
    """Give the paired difference B - A of two classifiers on a group, with the discordant floor.

    Args:
        first: the images with the answers of version A.
        second: the same images with the answers of version B.
        chosen: the positions of the images of the group.

    Returns:
        ``{difference, change, blocked, discordant}``: the macro-F1 difference (the recall difference for a
        group of one class, the value ``class_measured`` gives then) with its paired interval.
    """
    truth = [first[position].truth for position in chosen]
    answers_a = [first[position].answer for position in chosen]
    answers_b = [second[position].answer for position in chosen]
    if len(set(truth)) == 1:
        images = [first[position] for position in chosen]
        weights, _ = bootstrap_weights(images, RESAMPLES, SEED)
        ones = np.ones(len(truth))
        right_a = np.array(
            [answer == name for answer, name in zip(answers_a, truth, strict=True)], dtype=float
        )
        right_b = np.array(
            [answer == name for answer, name in zip(answers_b, truth, strict=True)], dtype=float
        )
        recall_a, drawn_a = recall_of(right_a, ones, weights)
        recall_b, drawn_b = recall_of(right_b, ones, weights)
        difference = paired(recall_b - recall_a, drawn_a, drawn_b)
    else:
        groups = [first[position].group or first[position].image_id for position in chosen]
        value, low, high = paired_difference(truth, answers_a, answers_b, groups, RESAMPLES, SEED)
        difference = estimate(value, low, high)
    discordant = discordant_pairs(truth, answers_a, answers_b)
    change, blocked = guarded(verdict_of(float(difference["low"]), float(difference["high"])), discordant)
    return {"difference": difference, "change": change, "blocked": blocked, "discordant": discordant}


def anomaly_difference(
    first: Sequence[Scored], second: Sequence[Scored], chosen: Sequence[int]
) -> JsonObject:
    """Give the paired difference B - A of the image AUROC of two versions of the anomaly type on a group.

    Args:
        first: the images with the scores of version A.
        second: the same images with the scores of version B.
        chosen: the positions of the images of the group.

    Returns:
        ``{difference, change}``, on the images the group is ranked on (``ranked``), as each version is.
    """
    chosen = ranked(first, chosen)
    value, low, high = paired_auroc_difference(
        [first[position].score for position in chosen],
        [second[position].score for position in chosen],
        [first[position].abnormal for position in chosen],
        [first[position].part for position in chosen],
        RESAMPLES,
        SEED,
    )
    difference = estimate(value, low, high)
    return {"difference": difference, "change": verdict_of(low, high)}


def objects_difference(
    classes: tuple[Sequence[SizedMatches], Sequence[SizedMatches]],
    images: Sequence[MeasuredImage],
    part: ObjectPart,
) -> JsonObject:
    """Give the paired difference B - A of the mAP50 of two versions on a group, from one shared draw.

    Args:
        classes: the matches of every class of version A and of version B, with the sizes.
        images: the measured images.
        part: the group.

    Returns:
        ``{difference, change}``.
    """
    inside = [image for image, here in zip(images, part.images, strict=True) if here]
    weights, _ = bootstrap_weights(inside, RESAMPLES, SEED)
    sides = [[selected(sized, part) for sized in side] for side in classes]
    shown = [index for index, match in enumerate(sides[0]) if int(match.references.sum()) > 0]
    points = [float(np.mean([point_ap(side[index]) for index in shown])) for side in sides]
    drawn = [
        np.nanmean(np.stack([resampled_ap(side[index], weights)[:, 0] for index in shown], axis=1), axis=1)
        for side in sides
    ]
    difference = paired(points[1] - points[0], drawn[0], drawn[1])
    return {
        "difference": difference,
        "change": verdict_of(float(difference["low"]), float(difference["high"])),
    }


def classification_compare(
    labels: Labels,
    keys: Callable[[list[str]], list[list[str]]],
    project_id: str,
    pair: tuple[int, int],
    kept: Mapping[str, LabelEntry | None],
    near: Mapping[str, str],
    untagged: bool,
) -> Rows:
    """Compare two classifiers by group on the images both answered.

    Args:
        labels: the label store.
        keys: gives the keys (tags or batch) of some images.
        project_id: the project.
        pair: the versions A and B.
        kept: image id to label index entry (images near an example of either already left out).
        near: image id to near-duplicate group.
        untagged: add the group of the images without a key.

    Returns:
        How many images both answered, and the rows of ``compare_rows`` with the macro-F1.

    Raises:
        GroupsNotAvailable: ``answers_not_kept`` if a version kept no answers.
    """
    project_dir = labels.projects.path_of(project_id)
    first, second = (answered_images(project_dir, number, kept, near) for number in pair)
    common = {image.image_id for image in first} & {image.image_id for image in second}
    first = [image for image in first if image.image_id in common]
    second = [image for image in second if image.image_id in common]
    if not common:
        return 0, []
    parts = image_parts(keys([image.image_id for image in first]), untagged)
    sides = [partial(class_measured, side, resamples=RESAMPLES, seed=SEED) for side in (first, second)]
    difference = partial(class_difference, first, second)
    return len(common), compare_rows(parts, sides[0], sides[1], difference, list(range(len(first))))


def anomaly_compare(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    keys: Callable[[list[str]], list[list[str]]],
    project_id: str,
    annotation_type: str,
    pair: tuple[int, int],
    kept: Mapping[str, LabelEntry | None],
    near: Mapping[str, str],
    untagged: bool,
) -> Rows:
    """Compare two versions of the anomaly type by group on the images both scored.

    Args:
        labels: the label store.
        records: image id to its record (its import folder).
        keys: gives the keys (tags or batch) of some images.
        project_id: the project.
        annotation_type: the annotation type.
        pair: the versions A and B.
        kept: image id to label index entry (images near an example of either already left out).
        near: image id to near-duplicate group.
        untagged: add the group of the images without a key.

    Returns:
        How many images both scored, and the rows of ``compare_rows`` with the image AUROC.

    Raises:
        GroupsNotAvailable: ``answers_not_kept`` if a version kept no scores.
    """
    project_dir = labels.projects.path_of(project_id)
    folders = {image_id: record.group for image_id, record in records.items()}
    parts = part_groups(list(kept), folders, near, parts_were_used(project_dir, annotation_type, list(pair)))
    normal = normal_class(labels.projects.get(project_id), annotation_type)
    first, second = (scored_images(project_dir, number, kept, normal, parts) for number in pair)
    common = {image.image_id for image in first} & {image.image_id for image in second}
    first = [image for image in first if image.image_id in common]
    second = [image for image in second if image.image_id in common]
    if not common:
        return 0, []
    groups = image_parts(keys([image.image_id for image in first]), untagged)
    sides = [partial(anomaly_measured, side, resamples=RESAMPLES, seed=SEED) for side in (first, second)]
    difference = partial(anomaly_difference, first, second)
    return len(common), compare_rows(groups, sides[0], sides[1], difference, list(range(len(first))))


def objects_compare(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    keys: Callable[[list[str]], list[list[str]]] | None,
    project_id: str,
    annotation_type: str,
    pair: tuple[int, int],
    kept: Mapping[str, LabelEntry | None],
    near: Mapping[str, str],
    untagged: bool,
) -> Rows:
    """Compare two versions of boxes or of separate objects by group on the images both answered.

    Args:
        labels: the label store.
        records: image id to its record.
        keys: gives the keys (tags or batch) of some images; None groups by object size.
        project_id: the project.
        annotation_type: the annotation type.
        pair: the versions A and B.
        kept: image id to label index entry (images near an example of either already left out).
        near: image id to near-duplicate group.
        untagged: add the group of the images without a key.

    Returns:
        How many images both answered, and the rows of ``compare_rows`` with the mAP50 (or mask mAP50).

    Raises:
        GroupsNotAvailable: the reasons of ``by_group_read.object_matches``.
    """
    read = partial(object_matches, labels, records, project_id, annotation_type)
    used = [set(read(number, kept, near, False)[0]) for number in pair]
    common = used[0] & used[1]
    if not common:
        return 0, []
    matched = [read(number, kept, near, keys is None, common) for number in pair]
    ids = matched[0][0]
    images = [MeasuredImage(image_id, near.get(image_id)) for image_id in ids]
    parts = object_parts(None if keys is None else keys(ids), len(ids), untagged)
    sides = [
        partial(objects_measured, classes, images, resamples=RESAMPLES, seed=SEED) for _, classes in matched
    ]
    whole = ObjectPart(np.ones(len(ids), dtype=bool))
    difference = partial(objects_difference, (matched[0][1], matched[1][1]), images)
    return len(ids), compare_rows(parts, sides[0], sides[1], difference, whole)


def compare_groups(
    labels: Labels,
    records: Mapping[str, ImageRecord],
    tags: Mapping[str, list[str]],
    project_id: str,
    annotation_type: str,
    pair: tuple[int, int],
    by: str,
    near: Mapping[str, str],
) -> JsonObject:
    """Compare two versions by tag, import batch or object size on the images both answered.

    Args:
        labels: the label store.
        records: image id to its record.
        tags: image id to its tags.
        project_id: the project.
        annotation_type: the annotation type.
        pair: the versions A and B.
        by: ``tag``, ``batch`` or ``size``.
        near: image id to near-duplicate group.

    Returns:
        ``{a, b, by, metric, unit, measured, similar_to_example, floor, groups, resamples, seed}`` and, by
        size, ``sizes`` (the cut-offs as shares of the image); ``measured`` counts the images both
        answered and ``groups`` are the rows of ``by_group.compare_rows``.

    Raises:
        ModelNotFound: if a version does not exist.
        GroupsNotAvailable: as ``by_group_read.group_metrics``, for either version.
    """
    project_dir = labels.projects.path_of(project_id)
    for number in pair:
        version_card(project_dir, annotation_type, number)
    is_objects = annotation_type in BOX_TYPES or annotation_type in SHAPE_TYPES
    if annotation_type not in (CLASSIFICATION, ANOMALY) and not is_objects:
        raise GroupsNotAvailable(pair[0], "type")
    if by == SIZE and not is_objects:
        raise GroupsNotAvailable(pair[0], "size")
    kept, left_out = kept_apart(
        open_entries(labels, project_id, annotation_type), examples_of(project_dir, pair), near
    )
    keys = partial(image_keys, by, records=records, tags=tags)
    untagged = by == TAG
    if annotation_type == ANOMALY:
        count, rows = anomaly_compare(
            labels, records, keys, project_id, annotation_type, pair, kept, near, untagged
        )
        metric, unit, floor = "auroc", "images", FLOOR_PER_SIDE
    elif not is_objects:
        count, rows = classification_compare(labels, keys, project_id, pair, kept, near, untagged)
        metric, unit, floor = "macro_f1", "images", FLOOR_PER_CLASS
    else:
        found = objects_compare(
            labels,
            records,
            None if by == SIZE else keys,
            project_id,
            annotation_type,
            pair,
            kept,
            near,
            untagged,
        )
        count, rows = found
        metric = "map50" if annotation_type in BOX_TYPES else "mask_map50"
        unit, floor = "objects", FLOOR_PER_CLASS
    result: JsonObject = {
        "a": pair[0],
        "b": pair[1],
        "by": by,
        "metric": metric,
        "unit": unit,
        "measured": count,
        "similar_to_example": left_out,
        "floor": floor,
        "groups": rows,
        "resamples": RESAMPLES,
        "seed": SEED,
    }
    if by == SIZE:
        result["sizes"] = {"names": list(SIZES), "small_below": SMALL_BELOW, "large_from": LARGE_FROM}
    return result
