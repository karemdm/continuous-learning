"""The history of the versions of a project (``ml/versions/history.py``) and the note of each version."""

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from continuous_learning.ml.versions.history import read_notes, version_history, write_note
from continuous_learning.ml.versions.models import version_card
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import ProjectsDep, VersionNumber
from continuous_learning.web.api.projects.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class NoteIn(Strict):
    """Body of ``PUT .../models/{number}/note``: the note, at most 300 characters (empty removes it)."""

    note: str


class VersionHistoryOut(BaseModel):
    """Answer of ``GET .../version-history``: the events, newest first, and the note of each version.

    Each event has ``event``, ``type``, ``version`` and ``at`` (``auto`` on ``made``); ``notes`` maps the
    number of a version, as text, to its note.
    """

    events: list[dict[str, Any]]
    notes: dict[str, str]


class NoteOut(BaseModel):
    """Answer of ``PUT .../models/{n}/note``: the version and its note as kept."""

    number: int
    note: str


@router.get("/projects/{project_id}/version-history")
def get_version_history(project_id: str, projects: ProjectsDep, type: str | None = None) -> VersionHistoryOut:
    """Give the history of the versions, newest first, and the note of each version.

    Args:
        project_id: the project.
        projects: the project store.
        type: only the events of this annotation type, when given.

    Returns:
        ``events`` (each with ``event``: ``made``, ``current``, ``deleted``, ``auto_learn_on`` or
        ``auto_learn_off``, and ``type``, ``version``, ``at``, ``auto``) and ``notes`` (version to note);
        404 ``project_not_found``, or ``type_not_found`` for a type the project does not have.
    """
    project = projects.get(project_id)
    if type is not None:
        require_type(project, type)
    project_dir = projects.path_of(project_id)
    with projects.lock(project_id):
        events = version_history(project_dir, type)
        notes = read_notes(project_dir)
    return VersionHistoryOut(events=events, notes={str(number): text for number, text in notes.items()})


@router.put(TYPE_PATH + "/models/{number}/note")
def put_note(
    project_id: str, annotation_type: str, number: VersionNumber, body: NoteIn, projects: ProjectsDep
) -> NoteOut:
    """Keep the note of a version (outside its card, which never changes).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        body: the note.
        projects: the project store.

    Returns:
        ``{"number", "note"}`` as kept; 404 ``model_not_found``; 422 ``text_too_long`` over 300 characters or
        ``hidden_character``.
    """
    require_type(projects.get(project_id), annotation_type)
    project_dir = projects.path_of(project_id)
    with projects.lock(project_id):
        version_card(project_dir, annotation_type, number)
        note = write_note(project_dir, number, body.note)
    return NoteOut(number=number, note=note)
