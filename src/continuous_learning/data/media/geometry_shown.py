"""The geometry issues a screen shows: the findings of the checks less the objects a person ignored.

Shared by the routes of the checks and the image list filter ``geometry_issues``, so the Label strip, the
Data chip and the filters count the same issues.
"""

from collections.abc import Collection
from dataclasses import dataclass

from continuous_learning.data.media.geometry_ignores import GeometryIgnores
from continuous_learning.labeling.checks.issues import Issue, Limits
from continuous_learning.labeling.checks.scan import project_issues
from continuous_learning.labeling.labels import Labels


@dataclass(frozen=True)
class ShownIssue:
    """One finding as a screen shows it.

    Attributes:
        issue: the finding.
        ignored: True when a person chose "Ignore this" on its object.
    """

    issue: Issue
    ignored: bool


def shown_issues(
    labels: Labels,
    ignores: GeometryIgnores,
    where: tuple[str, str],
    limits: Limits,
    include_ignored: bool = False,
    only: Collection[str] | None = None,
) -> dict[str, list[ShownIssue]]:
    """Give the issues of the labelled images of a type, by image.

    Args:
        labels: the label store.
        ignores: the ignored objects.
        where: the project id and the annotation type.
        limits: the thresholds.
        include_ignored: True to keep the issues of ignored objects (marked ``ignored``).
        only: the images to look at (None for every image).

    Returns:
        The issues by image id, in import order, for the images that have any to show.
    """
    project_id, annotation_type = where
    skipped = ignores.ignored(project_id, annotation_type)
    found: dict[str, list[ShownIssue]] = {}
    for image_id, issues in project_issues(labels, project_id, annotation_type, limits, only).items():
        quiet = still_ignored(labels, where, image_id, skipped.get(image_id, {}))
        shown = [
            ShownIssue(item, item.object_id in quiet)
            for item in issues
            if include_ignored or item.object_id not in quiet
        ]
        if shown:
            found[image_id] = shown
    return found


def still_ignored(
    labels: Labels, where: tuple[str, str], image_id: str, ignored: dict[str, str]
) -> frozenset[str]:
    """Give the ignored objects of an image that were not drawn or changed since they were ignored.

    Args:
        labels: the label store.
        where: the project id and the annotation type.
        image_id: the image id.
        ignored: the time each object of the image was ignored, by object id.

    Returns:
        The ids of the objects whose issues stay hidden; an object drawn or changed later (a new object can
        take the id of a deleted one) is left out.
    """
    if not ignored:
        return frozenset()
    project_id, annotation_type = where
    objects = labels.get(project_id, image_id, annotation_type=annotation_type).objects
    made = {str(item.get("id")): str(item.get("at", "")) for item in objects}
    return frozenset(obj for obj, at in ignored.items() if obj in made and made[obj] <= at)
