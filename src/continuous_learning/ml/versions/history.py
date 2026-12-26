"""The history of the versions of a project and the note a person keeps on each version.

Files, inside the project folder::

    models/history.json   {"format_version": 1, "events": [{"event", "type", "version", "at"}, ...]}
    models/notes.json     {"format_version": 1, "notes": {"<version>": "<note>"}}

**Events.** Making a version current (``current``), deleting one (``deleted``) and switching learning again
on its own on or off (``auto_learn_on``, ``auto_learn_off``) each add one line, oldest first. The file keeps
the newest ``HISTORY_MAX`` lines, so it outlives the jobs of the queue. A new version is not written here: its
card already says when it was made, and its run whether it learned on its own (``made`` in
``version_history``).

**Notes.** A card never changes after the version is made, so the note of a version ("baseline", "after the
cracks were labelled again") lives in its own file. A version number is never used again, so a note never
moves to another version; deleting a version deletes its note.
"""

from pathlib import Path

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.ml.versions.models import list_cards, models_dir
from continuous_learning.ml.versions.versions import run_path
from continuous_learning.projects.project_models import clean_text

FORMAT_VERSION = 1
HISTORY_FILE = "history.json"
NOTES_FILE = "notes.json"
HISTORY_MAX = 5000  # lines kept: years of a person's work, a few hundred kilobytes
NOTE_MAX = 300  # characters of the note of a version
CURRENT = "current"
DELETED = "deleted"
AUTO_LEARN_ON = "auto_learn_on"
AUTO_LEARN_OFF = "auto_learn_off"
MADE = "made"
AUTO_ORIGIN = "auto"  # the ``origin`` of a run that learned again on its own


def history_path(project_dir: Path) -> Path:
    """Give the file of the events of a project.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/models/history.json``.
    """
    return models_dir(project_dir) / HISTORY_FILE


def notes_path(project_dir: Path) -> Path:
    """Give the file of the notes of the versions of a project.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/models/notes.json``.
    """
    return models_dir(project_dir) / NOTES_FILE


def read_events(project_dir: Path) -> list[JsonObject]:
    """Read the events written so far, oldest first.

    Args:
        project_dir: the project folder.

    Returns:
        The events; none when the file does not exist yet.

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = history_path(project_dir)
    if not path.is_file():
        return []
    events = read_json(path, FORMAT_VERSION).get("events", [])
    if not isinstance(events, list):
        raise DamagedFile(path)
    return [event for event in events if isinstance(event, dict)]


def record_event(project_dir: Path, event: str, annotation_type: str, version: int | None = None) -> None:
    """Add one event at the end of the history (call it under the lock of the project).

    A damaged file starts again with this event, so a broken history never stops the action it records.

    Args:
        project_dir: the project folder.
        event: ``current``, ``deleted``, ``auto_learn_on`` or ``auto_learn_off``.
        annotation_type: the annotation type.
        version: the version, or None for a setting of the type.
    """
    try:
        events = read_events(project_dir)
    except DamagedFile:
        events = []
    events.append({"event": event, "type": annotation_type, "version": version, "at": utc_now()})
    path = history_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, {"format_version": FORMAT_VERSION, "events": events[-HISTORY_MAX:]})


def read_notes(project_dir: Path) -> dict[int, str]:
    """Read the notes of the versions.

    Args:
        project_dir: the project folder.

    Returns:
        The note of each version that has one.

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = notes_path(project_dir)
    if not path.is_file():
        return {}
    notes = read_json(path, FORMAT_VERSION).get("notes", {})
    if not isinstance(notes, dict):
        raise DamagedFile(path)
    return {int(key): str(text) for key, text in notes.items() if str(key).isdigit()}


def write_note(project_dir: Path, number: int, text: str) -> str:
    """Keep the note of a version (call it under the lock of the project); an empty text removes it.

    Args:
        project_dir: the project folder.
        number: the version.
        text: the note as typed.

    Returns:
        The note kept, without spaces at the ends.

    Raises:
        TextTooLong: if the note has more than ``NOTE_MAX`` characters.
    """
    note = clean_text(text, NOTE_MAX)
    try:
        notes = read_notes(project_dir)
    except DamagedFile:
        notes = {}
    notes.pop(number, None)
    if note:
        notes[number] = note
    path = notes_path(project_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(
        path, {"format_version": FORMAT_VERSION, "notes": {str(key): notes[key] for key in sorted(notes)}}
    )
    return note


def drop_note(project_dir: Path, number: int) -> None:
    """Forget the note of a deleted version (call it under the lock of the project).

    Args:
        project_dir: the project folder.
        number: the version.
    """
    if notes_path(project_dir).is_file():
        write_note(project_dir, number, "")


def made_events(project_dir: Path, annotation_type: str | None) -> list[JsonObject]:
    """Give the making of each version still kept, read from its card and its run.

    Args:
        project_dir: the project folder.
        annotation_type: only this annotation type, when given.

    Returns:
        One ``made`` event per version, with ``auto`` true when it learned again on its own.
    """
    events: list[JsonObject] = []
    for card in list_cards(project_dir, annotation_type):
        job = card.get("job")
        origin = None
        if isinstance(job, str):
            try:
                path = run_path(project_dir, job)
                origin = read_json(path, FORMAT_VERSION).get("origin") if path.is_file() else None
            except (DamagedFile, ValueError):
                origin = None
        at = str(card.get("created", ""))
        events.append(
            {
                "event": MADE,
                "type": card.get("type"),
                "version": card.get("number"),
                "at": at,
                "auto": origin == AUTO_ORIGIN,
            }
        )
    return events


def version_history(project_dir: Path, annotation_type: str | None = None) -> list[JsonObject]:
    """Give the history of the versions, newest first: the events written and the making of each version.

    Args:
        project_dir: the project folder.
        annotation_type: only this annotation type, when given.

    Returns:
        The events, each with ``event``, ``type``, ``version`` and ``at`` (``auto`` on ``made``).
    """
    try:
        written = read_events(project_dir)
    except DamagedFile:
        written = []
    if annotation_type is not None:
        written = [event for event in written if event.get("type") == annotation_type]
    # newest first already, so events of the same second keep their order (the sort is stable)
    events = [{**event, "auto": False} for event in reversed(written)] + made_events(
        project_dir, annotation_type
    )[::-1]
    return sorted(events, key=lambda event: str(event.get("at", "")), reverse=True)
