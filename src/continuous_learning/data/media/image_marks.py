"""Image marks: a flag ("fix later", with an optional one-line note) and "Checked" (a second look).

A mark is not a label: it never changes what a model learns or measures, and no reader that learns, measures
or counts reads it. A flag belongs to the image; "Checked" belongs to the label of one annotation type and
keeps the ``rev`` that label had when it was checked. Any change to that label raises its ``rev``
(``labeling/labels.py``), so the image reads as not checked from then on, and the next write drops the old
entry; the label history the change wrote stays in the label file. The marks are stored in
``<project>/marks.json``::

    {"format_version": 1,
     "flags": {"<id>": {"note": "<text>", "at": "<time>"}},
     "checked": {"<type>": {"<id>": {"rev": 3, "at": "<time>"}}}}

The file is written atomically and is not part of the ``rev`` of any label file. Moving an image to the trash
keeps its marks; deleting it for good removes them (``discard``, a removal listener).
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from continuous_learning.core.errors_data import FlagNoteTooLong
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.side_files import SideFile, SideFormat
from continuous_learning.projects.projects import Projects

MARKS_FILE = "marks.json"
FORMAT_VERSION = 1
NOTE_MAX = 200


@dataclass(frozen=True)
class Flag:
    """The flag of an image.

    Attributes:
        note: the note, one line ("" when none).
        at: when it was flagged (UTC, ISO 8601).
    """

    note: str
    at: str


@dataclass(frozen=True)
class Check:
    """The check of the label of an image in an annotation type.

    Attributes:
        rev: the revision of the label when it was checked.
        at: when it was checked (UTC, ISO 8601).
    """

    rev: int
    at: str


@dataclass(frozen=True)
class MarkFile:
    """The marks of a project as the file holds them.

    Attributes:
        flags: the flag of each flagged image, by image id.
        checked: the checks of each annotation type, by image id.
    """

    flags: dict[str, Flag]
    checked: dict[str, dict[str, Check]]


def flag_note(text: str) -> str:
    """Clean a note typed by a person: one line, spaces at the ends removed, runs of spaces made one.

    Args:
        text: what was typed.

    Returns:
        The note ("" when nothing is left).

    Raises:
        FlagNoteTooLong: if it has more than ``NOTE_MAX`` characters.
    """
    note = " ".join(text.split())
    if len(note) > NOTE_MAX:
        raise FlagNoteTooLong(len(note), NOTE_MAX)
    return note


def current_checks(found: Mapping[str, Check], revisions: Mapping[str, int]) -> dict[str, Check]:
    """Keep the checks whose label has not changed since.

    Args:
        found: the checks of an annotation type, by image id.
        revisions: the current ``rev`` of each labelled image of the type.

    Returns:
        The checks of the images still labelled with the ``rev`` they were checked at.
    """
    return {image: check for image, check in found.items() if revisions.get(image) == check.rev}


class ImageMarks:
    """The flags and checks of the images of every project of a workspace; one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects
        self._file = SideFile(projects, MARK_FORMAT)

    def flags(self, project_id: str) -> dict[str, Flag]:
        """Give the flag of each flagged image.

        Args:
            project_id: the project id.

        Returns:
            The flags, by image id.
        """
        return self._file.load(project_id).flags

    def flag(self, project_id: str, image_ids: Iterable[str], text: str = "") -> list[str]:
        """Flag images, or change the note of images already flagged (they keep the time of the flag).

        Args:
            project_id: the project id.
            image_ids: the ids; the caller keeps to ids the project lists.
            text: the note as typed (empty for none).

        Returns:
            The ids flagged now or whose note changed.

        Raises:
            FlagNoteTooLong: if the note is too long.
        """
        note = flag_note(text)
        at = utc_now()
        with self.projects.lock(project_id):
            found = self._file.load(project_id)
            changed = [image for image in dict.fromkeys(image_ids) if _note_of(found.flags, image) != note]
            for image in changed:
                before = found.flags.get(image)
                found.flags[image] = Flag(note, at if before is None else before.at)
            if changed:
                self._file.save(project_id, found)
            return changed

    def unflag(self, project_id: str, image_ids: Iterable[str]) -> list[str]:
        """Take the flag off images.

        Args:
            project_id: the project id.
            image_ids: the ids; ids without a flag are ignored.

        Returns:
            The ids that had a flag.
        """
        with self.projects.lock(project_id):
            found = self._file.load(project_id)
            removed = [image for image in dict.fromkeys(image_ids) if image in found.flags]
            for image in removed:
                del found.flags[image]
            if removed:
                self._file.save(project_id, found)
            return removed

    def checked(self, project_id: str, annotation_type: str, revisions: Mapping[str, int]) -> dict[str, str]:
        """Give the images whose label in an annotation type is checked and has not changed since.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            revisions: the current ``rev`` of each labelled image of the type (``Labels.revisions``).

        Returns:
            When each was checked, by image id.
        """
        found = self._file.load(project_id).checked.get(annotation_type, {})
        return {image: check.at for image, check in current_checks(found, revisions).items()}

    def check(
        self, project_id: str, annotation_type: str, image_ids: Iterable[str], revisions: Mapping[str, int]
    ) -> list[str]:
        """Mark the labels of images as checked; an image without a label in the type is ignored.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_ids: the ids.
            revisions: the current ``rev`` of each labelled image of the type (``Labels.revisions``).

        Returns:
            The ids checked now (an image already checked at its current ``rev`` keeps its time).
        """
        at = utc_now()
        with self.projects.lock(project_id):
            found = self._file.load(project_id)
            kept = current_checks(found.checked.get(annotation_type, {}), revisions)
            added = [image for image in dict.fromkeys(image_ids) if image in revisions and image not in kept]
            for image in added:
                kept[image] = Check(revisions[image], at)
            if added or len(kept) != len(found.checked.get(annotation_type, {})):
                found.checked[annotation_type] = kept
                self._file.save(project_id, found)
            return added

    def uncheck(self, project_id: str, annotation_type: str, image_ids: Iterable[str]) -> list[str]:
        """Take the check off the labels of images.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            image_ids: the ids; ids without a check are ignored.

        Returns:
            The ids that had a check (even one whose label changed since).
        """
        with self.projects.lock(project_id):
            found = self._file.load(project_id)
            checks = found.checked.get(annotation_type, {})
            removed = [image for image in dict.fromkeys(image_ids) if image in checks]
            for image in removed:
                del checks[image]
            if removed:
                self._file.save(project_id, found)
            return removed

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget the marks of images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without marks are ignored.
        """
        self._file.discard(project_id, image_ids)


def _note_of(flags: Mapping[str, Flag], image: str) -> str | None:
    """Give the note of an image's flag.

    Args:
        flags: the flags, by image id.
        image: the image id.

    Returns:
        The note, or None when the image has no flag.
    """
    flag = flags.get(image)
    return None if flag is None else flag.note


def _parse(data: JsonObject) -> MarkFile:
    """Read the marks from the content of the file.

    Args:
        data: the JSON object of the file.

    Returns:
        The marks.
    """
    flags = {str(image): Flag(str(item["note"]), str(item["at"])) for image, item in data["flags"].items()}
    checked = {
        str(kind): {str(image): Check(int(item["rev"]), str(item["at"])) for image, item in checks.items()}
        for kind, checks in data["checked"].items()
    }
    return MarkFile(flags, checked)


def _dump(found: MarkFile) -> JsonObject | None:
    """Give the content of the file, leaving out annotation types without checks.

    Args:
        found: the marks.

    Returns:
        ``flags`` and ``checked``; None when there is no mark (the file is removed).
    """
    checked = {kind: checks for kind, checks in found.checked.items() if checks}
    if not found.flags and not checked:
        return None
    return {
        "flags": {image: {"note": flag.note, "at": flag.at} for image, flag in found.flags.items()},
        "checked": {
            kind: {image: {"rev": check.rev, "at": check.at} for image, check in checks.items()}
            for kind, checks in checked.items()
        },
    }


def _copy(found: MarkFile) -> MarkFile:
    """Copy the marks so the caller may change them.

    Args:
        found: the marks.

    Returns:
        A copy.
    """
    return MarkFile(dict(found.flags), {kind: dict(checks) for kind, checks in found.checked.items()})


def _forget(found: MarkFile, gone: set[str]) -> bool:
    """Drop the marks of images deleted for good.

    Args:
        found: the marks, changed in place.
        gone: the ids of the images.

    Returns:
        True when an image had marks.
    """
    changed = bool(gone & found.flags.keys())
    for image in gone & found.flags.keys():
        del found.flags[image]
    for checks in found.checked.values():
        for image in gone & checks.keys():
            del checks[image]
            changed = True
    return changed


MARK_FORMAT: SideFormat[MarkFile] = SideFormat(
    MARKS_FILE, FORMAT_VERSION, _parse, _dump, _copy, lambda: MarkFile({}, {}), _forget
)
