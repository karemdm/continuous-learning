"""The preview of a training set split: the images of each part and class, with the classes that have too few.

It reads the labels of an annotation type (the images learning learns from, plus the images kept to
measure), the near-duplicate groups of the project and the import folder of each image, runs
``split.split_images`` and counts. Nothing is written.
"""

from collections import Counter

from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.split import (
    DIFFERS_POINTS,
    FEW_IMAGES,
    NO_OBJECT,
    PARTS,
    Split,
    SplitImage,
    SplitOptions,
    actual_shares,
    empty_parts,
    few_images,
    part_counts,
    split_images,
)
from continuous_learning.data.groups import measure_groups
from continuous_learning.labeling.classes.filters import teaches
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.project_models import require_type


def classes_of(entry: LabelEntry) -> tuple[str, ...]:
    """Give the classes an image shows in its label, or in its reference when it is kept to measure.

    Args:
        entry: the entry of the index.

    Returns:
        The class ids, each once, sorted: every class of an image with several (iterative stratification
        then counts it once per class); empty for an image with no object or labelled "None of these",
        which then is a stratum of its own.
    """
    if entry.in_evaluation:
        if entry.reference is not None and entry.reference != BOX_REFERENCE:
            return (entry.reference,)
        return tuple(sorted(set(entry.reference_classes)))
    if entry.class_id is not None:
        return tuple(sorted(set(entry.class_ids)))
    return tuple(sorted({class_id for class_id, _ in entry.boxes}))


def collect_images(labels: Labels, project_id: str, annotation_type: str) -> list[SplitImage]:
    """Collect the images a split of an annotation type takes.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type.

    Returns:
        The images learning learns from (``filters.teaches``: not a label accepted in a batch, not an image in
        progress) and the images kept to measure (``measure``), in import order; excluded images are never
        taken.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = labels.projects.get(project_id)
    require_type(project, annotation_type)
    total = max(1, len(labels.images.load(project_id)))
    _, page = labels.list_images(project_id, "all", 0, total, annotation_type=annotation_type)
    near = measure_groups(labels.projects.path_of(project_id), cut=False)  # near-copies, each video whole
    found: list[SplitImage] = []
    for record, entry in page:
        if entry is None:
            continue
        measure = entry.in_evaluation
        if measure or teaches(entry):
            found.append(SplitImage(record.id, classes_of(entry), record.group, near.get(record.id), measure))
    return found


def preview_split(labels: Labels, project_id: str, annotation_type: str, options: SplitOptions) -> JsonObject:
    """Preview the split of an annotation type.

    Args:
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type.
        options: the shares, seed, stratification, grouping and whether the images kept to measure go in.

    Returns:
        ``seed``, ``shares`` (by part, as asked), ``actual`` (by part, the share the split really has, in
        percent), ``differs`` (True when a part is ``split.DIFFERS_POINTS`` points or more from its share),
        ``units`` (groups of images placed together), ``parts`` (by part:
        ``images`` and ``classes``, the images of each class id that has some, and ``no_object``, the images
        without one), ``classes`` (``id`` and ``name`` of the classes of the type with images, in the order of
        the type) and ``few``: ``class``, ``part`` and ``images`` for each class with fewer than
        ``split.FEW_IMAGES`` images in a part that has a share (``minimum`` says how many), and ``empty``:
        ``class`` and ``part`` for each class with that many images in all that a part holds none of (its
        images stay together or are all kept to measure). An empty type
        gives zeros and no warning.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        SplitShares: if the shares are not valid.
    """
    items = collect_images(labels, project_id, annotation_type)
    split = split_images(items, options)
    counts = part_counts(split, items)
    present = {name for counter in counts.values() for name in counter}
    project = labels.projects.get(project_id)
    known = [item for item in project.classes_of(annotation_type) if item.id in present]
    few = few_images(counts, [item.id for item in known], options.shares)
    empty = empty_parts(counts, [item.id for item in known], options.shares)
    asked = dict(zip(PARTS, options.shares, strict=True))
    actual = actual_shares(split)
    return {
        "seed": options.seed,
        "shares": asked,
        "actual": actual,
        "differs": any(abs(actual[part] - asked[part]) >= DIFFERS_POINTS for part in PARTS) and bool(items),
        "units": split.units,
        "parts": {part: part_json(split, counts[part], part) for part in PARTS},
        "classes": [{"id": item.id, "name": item.name} for item in known],
        "few": [{"class": class_id, "part": part, "images": count} for class_id, part, count in few],
        "empty": [{"class": class_id, "part": part} for class_id, part in empty],
        "minimum": FEW_IMAGES,
    }


def part_json(split: Split, counts: Counter[str], part: str) -> JsonObject:
    """Describe one part of a split.

    Args:
        split: the split.
        counts: the images per class of the part.
        part: the part.

    Returns:
        ``images`` (in the part), ``classes`` (images per class id) and ``no_object`` (images without one).
    """
    return {
        "images": len(split.parts[part]),
        "classes": {name: count for name, count in sorted(counts.items()) if name != NO_OBJECT},
        "no_object": counts.get(NO_OBJECT, 0),
    }
