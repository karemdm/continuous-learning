"""Compare two versions by group: tag, import batch or object size, on the images both answered.

The groups are those of ``by_group_read.py``, read from what each version kept (no model runs). The two
versions are judged on exactly the same images: the images kept to measure that **both** answered (scored, for
the anomaly type); an image in the near-duplicate group of an example of either version is left out of both
(``similar_to_example``). Each group gives the metric of the type for A and for B with their intervals, by the
code of the measure of one version and with its floor, and ``change``: ``better`` or ``worse`` when the two
intervals do not overlap, else ``no_clear_difference`` (``by_group.compare_rows``).
"""

from collections.abc import Callable, Mapping
from functools import partial

import numpy as np

from continuous_learning.core.errors_ml import GroupsNotAvailable
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import FLOOR_PER_SIDE
from continuous_learning.ml.anomaly.learn import normal_class
from continuous_learning.ml.anomaly.parts import part_groups, parts_were_used
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.core.groups import kept_apart
from continuous_learning.ml.measure.by_group import (
    LARGE_FROM,
    SIZE,
    SIZES,
    SMALL_BELOW,
    TAG,
    MeasuredImage,
    ObjectPart,
    class_measured,
    compare_rows,
    image_parts,
    object_parts,
    objects_measured,
)
from continuous_learning.ml.measure.by_group_anomaly import anomaly_measured, scored_images
from continuous_learning.ml.measure.by_group_read import answered_images, image_keys, object_matches
from continuous_learning.ml.measure.compare import examples_of
from continuous_learning.ml.measure.measure import FLOOR_PER_CLASS, RESAMPLES, SEED
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.project_models import ANOMALY, CLASSIFICATION

Rows = tuple[int, list[JsonObject]]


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
    return len(common), compare_rows(parts, sides[0], sides[1], list(range(len(first))))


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
    return len(common), compare_rows(groups, sides[0], sides[1], list(range(len(first))))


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
    return len(ids), compare_rows(parts, sides[0], sides[1], whole)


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
