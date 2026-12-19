"""Annotator notes: a reason to come back to an image, or to one of its shapes, written while labelling.

A note is not a label: it never changes what a model learns or measures, no export writes it and no reader
that learns, measures or counts reads it. A note belongs to an image of an annotation type (the image belongs
to one task, so the notes of a task or a job are those of its images) and may name one shape of the label of
that type (``shape``). It is open until someone resolves it. The notes of a project are stored in
``<project>/notes.json``::

    {"format_version": 1, "next_id": 3,
     "notes": [{"id": 1, "image": "<id>", "type": "detection", "shape": "b2" or null, "text": "<text>",
                "author": "you", "created": "<time>", "resolved": "<time>" or null}]}

Ids are sequential in the project and never reused. The file is written atomically; moving an image to the
trash keeps its notes, deleting it for good removes them (``discard``, a removal listener).
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import NoteEmpty, NoteNotFound, NoteTooLong
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.data.media.side_files import refuse_unreadable
from continuous_learning.projects.projects import Projects

NOTES_FILE = "notes.json"
NOTE_STATES = ("open", "resolved", "all")
FORMAT_VERSION = 1
TEXT_MAX = 500
AUTHOR = "you"  # the app has one person; the field keeps room for a name


@dataclass(frozen=True)
class Note:
    """A note of an annotator.

    Attributes:
        id: sequential in the project, never reused.
        image: the image id.
        type: the annotation type it was written in.
        shape: the id of the shape it is about, or None for the whole image.
        text: what it says, one line.
        author: who wrote it.
        created: when it was written (UTC, ISO 8601).
        resolved: when it was resolved, or None while it is open.
    """

    id: int
    image: str
    type: str
    shape: str | None
    text: str
    author: str
    created: str
    resolved: str | None = None

    def to_json(self) -> JsonObject:
        """Give the note as it is saved and answered.

        Returns:
            The JSON object.
        """
        return {
            "id": self.id,
            "image": self.image,
            "type": self.type,
            "shape": self.shape,
            "text": self.text,
            "author": self.author,
            "created": self.created,
            "resolved": self.resolved,
        }


@dataclass(frozen=True)
class NoteFile:
    """The notes of a project as the file holds them.

    Attributes:
        next_id: the id the next note gets.
        notes: the notes in the order they were written.
    """

    next_id: int
    notes: tuple[Note, ...]


def note_text(text: str) -> str:
    """Clean a note typed by a person: one line, spaces at the ends removed, runs of spaces made one.

    Args:
        text: what was typed.

    Returns:
        The text.

    Raises:
        NoteEmpty: if nothing is left.
        NoteTooLong: if it has more than ``TEXT_MAX`` characters.
    """
    clean = " ".join(text.split())
    if not clean:
        raise NoteEmpty()
    if len(clean) > TEXT_MAX:
        raise NoteTooLong(len(clean), TEXT_MAX)
    return clean


class ImageNotes:
    """The notes of the images of every project of a workspace; one small file per project."""

    def __init__(self, projects: Projects) -> None:
        self.projects = projects

    def notes(
        self,
        project_id: str,
        annotation_type: str,
        images: Collection[str] | None = None,
        state: str = "all",
    ) -> list[Note]:
        """Give the notes of an annotation type in the order they were written.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.
            images: keep the notes of these images; None for every image.
            state: ``open``, ``resolved`` or ``all``.

        Returns:
            The notes.

        Raises:
            ValueError: if ``state`` is another word (a programming error).
        """
        if state not in NOTE_STATES:
            raise ValueError(f"unknown note state {state!r}")
        return [
            note
            for note in self._load(project_id).notes
            if note.type == annotation_type
            and (images is None or note.image in images)
            and (state == "all" or (note.resolved is None) == (state == "open"))
        ]

    def open_images(self, project_id: str, annotation_type: str) -> dict[str, int]:
        """Count the open notes of each image of an annotation type.

        Args:
            project_id: the project id.
            annotation_type: the annotation type.

        Returns:
            How many open notes each image with one has, by image id.
        """
        counts: dict[str, int] = {}
        for note in self.notes(project_id, annotation_type, state="open"):
            counts[note.image] = counts.get(note.image, 0) + 1
        return counts

    def add(
        self, project_id: str, image_id: str, annotation_type: str, text: str, shape: str | None = None
    ) -> Note:
        """Write a note; the caller checks that the project lists the image and has the type.

        Args:
            project_id: the project id.
            image_id: the image id.
            annotation_type: the annotation type.
            text: the note as typed.
            shape: the id of the shape it is about, or None for the whole image.

        Returns:
            The note.

        Raises:
            NoteEmpty: if the text is empty.
            NoteTooLong: if the text is too long.
        """
        clean = note_text(text)
        with self.projects.lock(project_id):
            found = self._load(project_id)
            note = Note(found.next_id, image_id, annotation_type, shape or None, clean, AUTHOR, utc_now())
            self._write(project_id, NoteFile(found.next_id + 1, (*found.notes, note)))
            return note

    def resolve(
        self, project_id: str, note_id: int, resolved: bool = True, annotation_type: str | None = None
    ) -> Note:
        """Resolve a note, or open it again; a note already in that state keeps its time.

        Args:
            project_id: the project id.
            note_id: the note id.
            resolved: True to resolve, False to open it again.
            annotation_type: the annotation type the note must be of; None for any.

        Returns:
            The note as written.

        Raises:
            NoteNotFound: if the project has no such note (in the annotation type, when given).
        """
        with self.projects.lock(project_id):
            found = self._load(project_id)
            note = next((item for item in found.notes if item.id == note_id), None)
            if note is None or annotation_type not in (None, note.type):
                raise NoteNotFound(note_id)
            if (note.resolved is not None) == resolved:
                return note
            changed = replace(note, resolved=utc_now() if resolved else None)
            notes = tuple(changed if item.id == note_id else item for item in found.notes)
            self._write(project_id, NoteFile(found.next_id, notes))
            return changed

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Forget the notes of images deleted for good (the image store calls it as a removal listener).

        Args:
            project_id: the project id.
            image_ids: the ids; ids without notes are ignored.
        """
        gone = set(image_ids)
        with self.projects.lock(project_id):
            found = self._load(project_id)
            kept = tuple(note for note in found.notes if note.image not in gone)
            if len(kept) != len(found.notes):
                self._write(project_id, NoteFile(found.next_id, kept))

    def _path(self, project_id: str) -> Path:
        """Give the file of a project.

        Args:
            project_id: the project id.

        Returns:
            ``<project>/notes.json``.
        """
        return self.projects.path_of(project_id) / NOTES_FILE

    def _load(self, project_id: str) -> NoteFile:
        """Read the notes of a project.

        Args:
            project_id: the project id.

        Returns:
            The notes; none when the project has no file or it cannot be read.
        """
        path = self._path(project_id)
        if not path.is_file():
            return NoteFile(1, ())
        return _read(path)

    def _write(self, project_id: str, found: NoteFile) -> None:
        """Write the file of a project (it keeps ``next_id`` even with no note, so ids are never reused).

        Args:
            project_id: the project id.
            found: the notes.

        Raises:
            DamagedFile: if the file on disk cannot be read (it is kept as it is).
            UnsupportedFormatVersion: if the file on disk was written by a newer version (it is kept).
        """
        path = self._path(project_id)
        refuse_unreadable(path, FORMAT_VERSION)
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "next_id": found.next_id,
            "notes": [note.to_json() for note in found.notes],
        }
        write_json(path, data)


def _read(path: Path) -> NoteFile:
    """Read a file.

    Args:
        path: the file.

    Returns:
        The notes; none when the file is damaged (notes never decide what a model learns).
    """
    try:
        data = read_json(path, FORMAT_VERSION)
        notes = tuple(
            Note(
                int(item["id"]),
                str(item["image"]),
                str(item["type"]),
                None if item.get("shape") is None else str(item["shape"]),
                str(item["text"]),
                str(item.get("author") or AUTHOR),
                str(item["created"]),
                None if item.get("resolved") is None else str(item["resolved"]),
            )
            for item in data["notes"]
        )
        next_id = max(int(data["next_id"]), *(note.id + 1 for note in notes), 1)
    except (AppError, KeyError, TypeError, ValueError, AttributeError):
        return NoteFile(1, ())
    return NoteFile(next_id, notes)
