"""The geometry issues a screen shows: the findings of the checks less the objects a person ignored.

Shared by the routes of the checks (``geometry_issues_api.py``) and the image list filter ``geometry_issues``
(``images_mark_filter.py``), so the Label strip, the Data chip and the filters count the same issues.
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
        quiet = skipped.get(image_id, frozenset())
        shown = [
            ShownIssue(item, item.object_id in quiet)
            for item in issues
            if include_ignored or item.object_id not in quiet
        ]
        if shown:
            found[image_id] = shown
    return found
