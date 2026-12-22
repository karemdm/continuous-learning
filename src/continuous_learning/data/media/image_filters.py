"""The tag, flag, check, geometry and note filters of an image list.

Each filter keeps, of the images a list is limited to, those that match, in the same order; they compose (AND)
with every other filter of the list. ``tags``: any or all of some tags (``tags.py``). ``flagged``: the flagged
images or the others. ``checked``: the images whose label in the annotation type is checked and has not
changed since, or the labelled images not checked yet (``image_marks.py``). ``geometry``: the images with a
geometry issue not ignored, with the thresholds of the project Settings, or the others
(``geometry_shown.py``). ``notes``: the images with an open annotator note in the annotation type, or the
others (``image_notes.py``).
"""

from dataclasses import dataclass

from continuous_learning.data.media.geometry_ignores import GeometryIgnores
from continuous_learning.data.media.geometry_shown import shown_issues
from continuous_learning.data.media.image_marks import ImageMarks
from continuous_learning.data.media.image_notes import ImageNotes
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.checks.settings import CheckSettings
from continuous_learning.labeling.labels import Labels


@dataclass(frozen=True)
class TagFilter:
    """The tags a list asks for, and the store that answers.

    Attributes:
        store: the tag store.
        images: the image store (the import order of a list without other limits).
        names: the tags asked for (none: no filter).
        every: True when an image must have all of them.
    """

    store: Tags
    images: Images
    names: tuple[str, ...]
    every: bool

    def narrow(self, project_id: str, only: tuple[str, ...] | None) -> tuple[str, ...] | None:
        """Keep, of the images a list is limited to, those with the tags.

        Args:
            project_id: the project id.
            only: the images the list is limited to, in order (None for every image, in import order).

        Returns:
            The images to list in order, or ``only`` itself when no tag is asked for.
        """
        if not self.names:
            return only
        tagged = self.store.matching(project_id, self.names, self.every)
        return tuple(
            image for image in (self.images.load(project_id) if only is None else only) if image in tagged
        )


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
        checks = self.checked_times(project_id, annotation_type) if self.checked is not None else {}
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

    def checked_times(self, project_id: str, annotation_type: str) -> dict[str, str]:
        """Give the checks still valid in an annotation type.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            When each was checked, by image id.
        """
        revisions = self.labels.revisions(project_id, annotation_type)
        return self.store.checked(project_id, annotation_type, revisions)
