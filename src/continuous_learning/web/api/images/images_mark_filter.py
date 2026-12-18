"""The flag and check filters of an image list, and the flag and check each listed image carries.

The query parameters are ``flagged`` (``true``: only the flagged images; ``false``: only the others) and
``checked`` (``true``: only the images whose label in the annotation type of the list is checked and has not
changed since; ``false``: only the others, which with ``state=labeled`` are the labels still to check). Both
compose (AND) with every other filter of the list and keep its order. See ``data/media/image_marks.py``.
``geometry_issues`` (``true``: only the images with a geometry issue not ignored, with the thresholds of the
project Settings; ``false``: only the others) composes the same way (``web/api/labels/geometry_view.py``).
``open_notes`` (``true``: only the images with an open annotator note in the annotation type of the list;
``false``: only the others) composes the same way (``data/media/image_notes.py``).
The filter also carries the tag filter (``images_tag_filter.py``), so a list reads both from one dependency.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated

from fastapi import Depends, Request

from continuous_learning.data.media.geometry_ignores import GeometryIgnores
from continuous_learning.data.media.image_marks import ImageMarks
from continuous_learning.data.media.image_notes import ImageNotes
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.checks.settings import CheckSettings
from continuous_learning.labeling.labels import Labels
from continuous_learning.web.api.images.images_schemas import FlagOut, ImageOut
from continuous_learning.web.api.images.images_tag_filter import TagFilter, TagFilterDep
from continuous_learning.web.api.labels.geometry_view import shown_issues


@dataclass(frozen=True)
class MarkFilter:
    """The marks a list asks for, and the stores that answer.

    Attributes:
        tags: the tag filter of the list (applied first).
        store: the mark store.
        images: the image store (the import order of a list without other limits).
        labels: the label store (the ``rev`` a check must still match).
        flagged: True or False to keep the flagged images or the others; None for no filter.
        checked: True to keep the checked images, False the labelled images not checked yet (as the count of
            the chip); None for no filter.
        geometry: True or False to keep the images with geometry issues or the others; None for no filter.
        checks: the ignored geometry issues and the thresholds of the projects.
        notes: True or False to keep the images with an open note or the others; None for no filter.
        note_store: the note store (needed when ``notes`` is given).
    """

    tags: TagFilter
    store: ImageMarks
    images: Images
    labels: Labels
    flagged: bool | None
    checked: bool | None
    geometry: bool | None = None
    checks: tuple[GeometryIgnores, CheckSettings] | None = None
    notes: bool | None = None
    note_store: ImageNotes | None = None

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
        if self.flagged is None and self.checked is None and self.geometry is None and self.notes is None:
            return only
        flags = self.store.flags(project_id)
        checks = self._checks(project_id, annotation_type) if self.checked is not None else {}
        labelled = self.labels.revisions(project_id, annotation_type) if self.checked is False else {}
        issues = self._issues(project_id, annotation_type) if self.geometry is not None else frozenset()
        noted = self._noted(project_id, annotation_type) if self.notes is not None else frozenset()
        return tuple(
            image
            for image in (self.images.load(project_id) if only is None else only)
            if (self.flagged is None or (image in flags) == self.flagged)
            and (self.checked is None or (image in checks) == self.checked)
            and (self.checked is not False or image in labelled)
            and (self.geometry is None or (image in issues) == self.geometry)
            and (self.notes is None or (image in noted) == self.notes)
        )

    def _noted(self, project_id: str, annotation_type: str) -> frozenset[str]:
        """Give the images of a type with an open annotator note.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The image ids; none when the filter has no note store.
        """
        if self.note_store is None:
            return frozenset()
        return frozenset(self.note_store.open_images(project_id, annotation_type))

    def _issues(self, project_id: str, annotation_type: str) -> frozenset[str]:
        """Give the images of a type with a geometry issue that is not ignored.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            The image ids; none when the filter has no stores of the checks.
        """
        if self.checks is None:
            return frozenset()
        ignores, settings = self.checks
        limits = settings.limits(project_id)
        return frozenset(shown_issues(self.labels, ignores, (project_id, annotation_type), limits))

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
