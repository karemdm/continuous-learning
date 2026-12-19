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
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import FlagNoteTooLong
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.media.side_files import refuse_unreadable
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

    def flags(self, project_id: str) -> dict[str, Flag]:
        """Give the flag of each flagged image.

        Args:
            project_id: the project id.

        Returns:
            The flags, by image id.
        """
        return self._load(project_id).flags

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
            found = self._load(project_id)
            changed = [image for image in dict.fromkeys(image_ids) if _note_of(found.flags, image) != note]
            for image in changed:
                before = found.flags.get(image)
                found.flags[image] = Flag(note, at if before is None else before.at)
            if changed:
                self._write(project_id, found)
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
            found = self._load(project_id)
            removed = [image for image in dict.fromkeys(image_ids) if image in found.flags]
            for image in removed:
                del found.flags[image]
            if removed:
                self._write(project_id, found)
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
        found = self._load(project_id).checked.get(annotation_type, {})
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
            found = self._load(project_id)
            kept = current_checks(found.checked.get(annotation_type, {}), revisions)
            added = [image for image in dict.fromkeys(image_ids) if image in revisions and image not in kept]
            for image in added:
                kept[image] = Check(revisions[image], at)
            if added or len(kept) != len(found.checked.get(annotation_type, {})):
                found.checked[annotation_type] = kept
                self._write(project_id, found)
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
            found = self._load(project_id)
            checks = found.checked.get(annotation_type, {})
            removed = [image for image in dict.fromkeys(image_ids) if image in checks]
            for image in removed:
                del checks[image]
            if removed:
                self._write(project_id, found)
            return removed

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget the marks of images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without marks are ignored.
        """
        gone = set(image_ids)
        with self.projects.lock(project_id):
            found = self._load(project_id)
            flags = {image: flag for image, flag in found.flags.items() if image not in gone}
            checked = {
                kind: {image: check for image, check in checks.items() if image not in gone}
                for kind, checks in found.checked.items()
            }
            if len(flags) != len(found.flags) or checked != found.checked:
                self._write(project_id, MarkFile(flags, checked))

    def _path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/marks.json``.
        """
        return self.projects.path_of(project_id) / MARKS_FILE

    def _load(self, project_id: str) -> MarkFile:
        """Read the marks of a project.

        Args:
            project_id: the project id.

        Returns:
            A copy the caller may change; empty when the project has no file or it cannot be read.
        """
        path = self._path(project_id)
        if not path.is_file():
            return MarkFile({}, {})
        return _read(path)

    def _write(self, project_id: str, found: MarkFile) -> None:
        """Write the file of a project, leaving out annotation types without checks; no marks, no file.

        Args:
            project_id: the project id.
            found: the marks.

        Raises:
            DamagedFile: if the file on disk cannot be read (it is kept as it is).
            UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
        """
        path = self._path(project_id)
        refuse_unreadable(path, FORMAT_VERSION)
        checked = {kind: checks for kind, checks in found.checked.items() if checks}
        if not found.flags and not checked:
            path.unlink(missing_ok=True)
            return
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "flags": {image: {"note": flag.note, "at": flag.at} for image, flag in found.flags.items()},
            "checked": {
                kind: {image: {"rev": check.rev, "at": check.at} for image, check in checks.items()}
                for kind, checks in checked.items()
            },
        }
        write_json(path, data)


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


def _read(path: Path) -> MarkFile:
    """Read a file.

    Args:
        path: the file.

    Returns:
        The marks; empty when the file is damaged (a write then refuses to replace it).
    """
    try:
        data = read_json(path, FORMAT_VERSION)
        flags = {
            str(image): Flag(str(item["note"]), str(item["at"])) for image, item in data["flags"].items()
        }
        checked = {
            str(kind): {
                str(image): Check(int(item["rev"]), str(item["at"])) for image, item in checks.items()
            }
            for kind, checks in data["checked"].items()
        }
    except (AppError, KeyError, TypeError, ValueError, AttributeError):
        return MarkFile({}, {})
    return MarkFile(flags, checked)
