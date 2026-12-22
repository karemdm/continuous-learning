"""The flag, check, geometry and note filters of an image list read from a request, and the marks it shows.

The query parameters are ``flagged`` (``true``: only the flagged images; ``false``: only the others),
``checked`` (``true``: only the images whose label in the annotation type of the list is checked and has not
changed since; ``false``: only the others, which with ``state=labeled`` are the labels still to check),
``geometry_issues`` (``true``: only the images with a geometry issue not ignored, with the thresholds of the
project Settings; ``false``: only the others) and ``open_notes`` (``true``: only the images with an open
annotator note in the annotation type of the list; ``false``: only the others). Each composes (AND) with
every other filter of the list and keeps its order (``data/media/image_filters.py``). The filter also
carries the tag filter (``images_tag_filter.py``), so a list reads both from one dependency.
"""

from collections.abc import Iterable
from typing import Annotated

from fastapi import Depends, Request

from continuous_learning.data.media.image_filters import MarkFilter
from continuous_learning.web.api.images.images_schemas import FlagOut, ImageOut
from continuous_learning.web.api.images.images_tag_filter import TagFilterDep, fill_tags


def fill_marks(marks: MarkFilter, project_id: str, annotation_type: str, items: Iterable[ImageOut]) -> None:
    """Give each listed image its tags, its flag and the time its label was checked.

    Args:
        marks: the filter of the list (its stores answer).
        project_id: the project id.
        annotation_type: the annotation type of the list.
        items: the items of the page.
    """
    fill_tags(marks.tags, project_id, items)
    flags = marks.store.flags(project_id)
    checks = marks.checked_times(project_id, annotation_type)
    for item in items:
        flag = flags.get(item.id)
        item.flag = None if flag is None else FlagOut(note=flag.note, at=flag.at)
        item.checked_at = checks.get(item.id)


def mark_filter(
    request: Request,
    tags: TagFilterDep,
    flagged: bool | None = None,
    checked: bool | None = None,
    geometry_issues: bool | None = None,
    open_notes: bool | None = None,
) -> MarkFilter:
    """Read the tag, flag, check, geometry and note filters of a request.

    Args:
        request: the request (the application keeps the mark, image and label stores).
        tags: the tag filter (``tag`` and ``tag_mode``).
        flagged: ``true`` or ``false``; not given for no filter.
        checked: ``true`` or ``false``; not given for no filter.
        geometry_issues: ``true`` or ``false``; not given for no filter.
        open_notes: ``true`` or ``false``; not given for no filter.

    Returns:
        The filter.
    """
    state = request.app.state
    checks = (state.geometry_ignores, state.check_settings)
    return MarkFilter(
        tags,
        state.marks,
        state.images,
        state.labels,
        flagged,
        checked,
        geometry_issues,
        checks,
        open_notes,
        state.notes,
    )


MarkFilterDep = Annotated[MarkFilter, Depends(mark_filter)]
