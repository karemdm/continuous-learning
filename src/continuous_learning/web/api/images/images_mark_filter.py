"""The flag and check filters of an image list, and the flag and check each listed image carries.

The query parameters are ``flagged`` (``true``: only the flagged images; ``false``: only the others) and
``checked`` (``true``: only the images whose label in the annotation type of the list is checked and has not
changed since; ``false``: only the others, which with ``state=labeled`` are the labels still to check). Both
compose (AND) with every other filter of the list and keep its order. See ``data/media/image_marks.py``.
The filter also carries the tag filter (``images_tag_filter.py``), so a list reads both from one dependency.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from continuous_learning.data.media.image_marks import ImageMarks
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.web.api.images.images_schemas import FlagOut, ImageOut
from continuous_learning.web.api.images.images_tag_filter import TagFilter, TagFilterDep


@dataclass(frozen=True)
class MarkFilter:
    """The marks a list asks for, and the stores that answer.

    Attributes:
        tags: the tag filter of the list (applied first).
        store: the mark store.
        images: the image store (the import order of a list without other limits).
        labels: the label store (the ``rev`` a check must still match).
        flagged: True or False to keep the flagged images or the others; None for no filter.
        checked: True or False to keep the checked images or the others; None for no filter.
    """

    tags: TagFilter
    store: ImageMarks
    images: Images
    labels: Labels
    flagged: bool | None
    checked: bool | None

    def narrow(
        self, project_id: str, annotation_type: str, only: tuple[str, ...] | None
    ) -> tuple[str, ...] | None:
        """Keep, of the images a list is limited to, those with the tags and the marks asked for.

        Args:
            project_id: the project id.
            annotation_type: the annotation type of the list.
            only: the images the list is limited to, in order (None for every image, in import order).

        Returns:
            The images to list in order, or ``only`` itself when no tag or mark is asked for.
        """
        only = self.tags.narrow(project_id, only)
        if self.flagged is None and self.checked is None:
            return only
        flags = self.store.flags(project_id)
        checks = self._checks(project_id, annotation_type) if self.checked is not None else {}
        return tuple(
            image
            for image in (self.images.load(project_id) if only is None else only)
            if (self.flagged is None or (image in flags) == self.flagged)
            and (self.checked is None or (image in checks) == self.checked)
        )

    def fill(self, project_id: str, annotation_type: str, items: Iterable[ImageOut]) -> None:
        """Give each listed image its tags, its flag and the time its label was checked.

        Args:
            project_id: the project id.
            annotation_type: the annotation type of the list.
            items: the items of the page.
        """
        self.tags.fill(project_id, items)
        flags = self.store.flags(project_id)
        checks = self._checks(project_id, annotation_type)
        for item in items:
            flag = flags.get(item.id)
            item.flag = None if flag is None else FlagOut(note=flag.note, at=flag.at)
            item.checked_at = checks.get(item.id)

    def _checks(self, project_id: str, annotation_type: str) -> dict[str, str]:
        """Give the checks still valid in an annotation type.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            When each was checked, by image id.
        """
        revisions = self.labels.revisions(project_id, annotation_type)
        return self.store.checked(project_id, annotation_type, revisions)


def mark_filter(
    request: Request, tags: TagFilterDep, flagged: bool | None = None, checked: bool | None = None
) -> MarkFilter:
    """Read the tag, flag and check filters of a request.

    Args:
        request: the request (the application keeps the mark, image and label stores).
        tags: the tag filter (``tag`` and ``tag_mode``).
        flagged: ``true`` or ``false``; not given for no filter.
        checked: ``true`` or ``false``; not given for no filter.

    Returns:
        The filter.
    """
    state = request.app.state
    return MarkFilter(tags, state.marks, state.images, state.labels, flagged, checked)


MarkFilterDep = Annotated[MarkFilter, Depends(mark_filter)]
