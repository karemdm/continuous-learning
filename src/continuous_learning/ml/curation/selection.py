"""The selection of Curation: the images a lasso, a box, a cluster or a finding picked, and what it holds.

A selection is a list of image ids (the browser makes it from the coordinates it holds, or the server from a
cluster of the map) in a scope (all images or one task). Only images the project still uses count: an excluded
or trashed image is left out. ``summarize`` says what the selection holds by role (taught, kept to measure,
unlabelled), how many classes and which tasks, and the page of images comes from the same label list as the
Images grid, so a selection looks like any list of images.
"""

from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import is_pending
from continuous_learning.ml.curation.map_report import cluster_members
from continuous_learning.ml.curation.regions import RegionNotFound, read_regions
from continuous_learning.projects.tasks import Tasks


def selected_ids(
    images: Images,
    tasks: Tasks,
    project_id: str,
    annotation_type: str,
    ids: Sequence[str] | None,
    cluster: int | None,
    task: int | None,
    regions: Sequence[str] | None = None,
) -> list[str]:
    """Resolve a selection to the ids of active images, in import order.

    Args:
        images: the image store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type (clusters are of the map of the project).
        ids: the images picked, or None.
        cluster: a cluster of the similarity map, or None.
        task: only the images of this task, or None for all.
        regions: the ids of saved regions (the union of what they hold), or None.

    Returns:
        The ids.

    Raises:
        InvalidRequest: if not exactly one of ``ids``, ``cluster`` and ``regions`` is given.
        RegionNotFound: if a region is not in the project.
        ProjectNotFound: if there is no such project.
        TaskNotFound: if ``task`` is not a task of the project.
    """
    if sum(item is not None for item in (ids, cluster, regions)) != 1:
        raise InvalidRequest("ids,cluster,regions")
    known = images.active(project_id)
    if regions is not None:
        wanted = set(region_ids(images.projects.path_of(project_id), regions))
    elif cluster is not None:
        wanted = cluster_members(images, project_id, annotation_type, cluster)
    else:
        wanted = set(ids or [])
    scope = None if task is None else set(tasks.get(project_id, task).images)
    return [item for item in known if item in wanted and (scope is None or item in scope)]


def region_ids(project_dir: Path, wanted: Sequence[str]) -> list[str]:
    """Collect the images that some saved regions hold.

    Args:
        project_dir: the project folder.
        wanted: the region ids.

    Returns:
        The union of their images, in the order the regions keep them (the caller keeps the ones the project
        still uses).

    Raises:
        RegionNotFound: if a region is not in the project.
    """
    _, saved = read_regions(project_dir)
    by_id = {str(item["id"]): item for item in saved}
    found: dict[str, None] = {}
    for region_id in wanted:
        if region_id not in by_id:
            raise RegionNotFound(region_id)
        found.update(dict.fromkeys(by_id[region_id]["ids"]))
    return list(found)


def role_of(entry: LabelEntry | None, measure: Collection[str], image_id: str) -> str:
    """Tell the role of an image.

    Args:
        entry: its label entry, or None.
        measure: the images kept to measure.
        image_id: the image.

    Returns:
        ``measure``, ``taught`` (labeled in the type: a class, or marked complete), ``in_progress`` (work
        started, not marked complete) or ``unlabeled``.
    """
    if image_id in measure:
        return "measure"
    if entry is not None and entry.labeled:
        return "taught"
    return "in_progress" if entry is not None and entry.started else "unlabeled"


def summarize(
    page: Sequence[tuple[str, LabelEntry | None]], measure: Collection[str], member: Mapping[str, int]
) -> JsonObject:
    """Say what a selection holds.

    Args:
        page: every image of the selection with its label entry.
        measure: the images kept to measure.
        member: the task of each image.

    Returns:
        ``count``, ``taught``, ``measure``, ``in_progress``, ``unlabeled``, ``classes`` (the sorted ids of the
        classes the taught images have, as image classes or on their objects; an image kept to measure never
        gives one),
        ``suggested`` (how many wait for an answer to a suggestion, the ones Send to review queues) and
        ``tasks`` (images per task id).
    """
    roles = Counter(role_of(entry, measure, image_id) for image_id, entry in page)
    classes = {
        class_id
        for image_id, entry in page
        if entry is not None and entry.labeled and image_id not in measure
        for class_id in (*entry.class_ids, *(name for name, _ in entry.boxes))
    }
    per_task = Counter(str(member.get(image_id)) for image_id, _ in page if member.get(image_id) is not None)
    return {
        "count": len(page),
        "taught": roles["taught"],
        "measure": roles["measure"],
        "in_progress": roles["in_progress"],
        "unlabeled": roles["unlabeled"],
        "classes": sorted(classes),
        "suggested": sum(1 for _, entry in page if is_pending(entry)),
        "tasks": dict(per_task),
    }
