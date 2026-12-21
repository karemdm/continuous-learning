"""Routes of the annotator notes: write a note on an image or one of its shapes, list the notes, resolve them.

``GET .../types/{type}/notes`` lists the notes of an annotation type (of an image, a task or a job; open,
resolved or all), ``POST .../types/{type}/notes`` writes one, and ``POST .../notes/{id}/resolve`` resolves
it or opens it again. A note never changes what a model learns or measures, so these routes are allowed
while a job uses the project. See ``data/media/image_notes.py``.
"""

from typing import Literal

from fastapi import APIRouter, status
from pydantic import BaseModel, ConfigDict, Field

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.media.image_notes import Note
from continuous_learning.web.api.deps import CheckedTypeDep, ImagesDep, NotesDep, TasksDep
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")

BODY_MAX = 2000  # what a body may carry; the text itself is checked by ``note_text`` (500 characters)
ID_MAX = 100


class NoteIn(BaseModel):
    """Body of ``POST .../notes``: the image, the text and the shape it is about (none: the whole image)."""

    model_config = ConfigDict(extra="forbid")

    image: str = Field(max_length=ID_MAX)
    text: str = Field(max_length=BODY_MAX)
    shape: str | None = Field(default=None, max_length=ID_MAX)


class ResolveIn(BaseModel):
    """Body of ``POST .../notes/{id}/resolve``: False opens the note again."""

    model_config = ConfigDict(extra="forbid")

    resolved: bool = True


class NoteOut(BaseModel):
    """A note, with the file name of its image."""

    id: int
    image: str
    name: str
    type: str
    shape: str | None
    text: str
    author: str
    created: str
    resolved: str | None


class NoteListOut(BaseModel):
    """Answer of ``GET .../notes``: the notes in the order they were written, and how many are open."""

    notes: list[NoteOut]
    open: int


def note_out(note: Note, names: dict[str, str]) -> NoteOut:
    """Turn a note into its JSON shape.

    Args:
        note: the note.
        names: the file name of each image, by id.

    Returns:
        The response model.
    """
    return NoteOut(**note.to_json(), name=names.get(note.image, note.image))


@router.get(TYPE_PATH + "/notes")
def list_notes(
    project_id: str,
    annotation_type: CheckedTypeDep,
    images: ImagesDep,
    notes: NotesDep,
    tasks: TasksDep,
    image: str | None = None,
    task: int | None = None,
    job: int | None = None,
    state: Literal["open", "resolved", "all"] = "all",
) -> NoteListOut:
    """List the notes of an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        images: the image store (the file names).
        notes: the note store.
        tasks: the task store.
        image: keep the notes of this image.
        task: keep the notes of the images of this task.
        job: with ``task``, keep the notes of the images of this job (from 1).
        state: ``open``, ``resolved`` or ``all``.

    Returns:
        The notes; 404 ``task_not_found`` or ``task_job_not_found``; 422 ``job`` without ``task``.

    Raises:
        InvalidRequest: if ``job`` comes without ``task``.
    """
    if job is not None and task is None:
        raise InvalidRequest("job")
    scope: set[str] | None = None
    if task is not None:
        scope = set(tasks.image_ids(project_id, task, job))
    if image is not None:
        scope = {image} if scope is None else scope & {image}
    found = notes.notes(project_id, annotation_type, scope, state)
    names = {key: record.name for key, record in images.load(project_id).items()}
    return NoteListOut(
        notes=[note_out(note, names) for note in found],
        open=sum(1 for note in found if note.resolved is None),
    )


@router.post(TYPE_PATH + "/notes", status_code=status.HTTP_201_CREATED)
def add_note(
    project_id: str, annotation_type: CheckedTypeDep, body: NoteIn, images: ImagesDep, notes: NotesDep
) -> NoteOut:
    """Write a note on an image, or on one of its shapes.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        body: the image, the text and the shape.
        images: the image store.
        notes: the note store.

    Returns:
        The note; 404 ``image_not_found``; 422 ``note_empty`` or ``note_too_long``.
    """
    listed = images.load(project_id)
    if body.image not in listed:
        raise ImageNotFound(body.image)
    note = notes.add(project_id, body.image, annotation_type, body.text, body.shape)
    return note_out(note, {body.image: listed[body.image].name})


@router.post(TYPE_PATH + "/notes/{note_id}/resolve")
def resolve_note(
    project_id: str,
    annotation_type: CheckedTypeDep,
    note_id: int,
    body: ResolveIn,
    images: ImagesDep,
    notes: NotesDep,
) -> NoteOut:
    """Resolve a note, or open it again.

    Args:
        project_id: the project id.
        annotation_type: the annotation type (the note must be of it).
        note_id: the note id.
        body: ``resolved``.
        images: the image store (the file name).
        notes: the note store.

    Returns:
        The note; 404 ``note_not_found``.
    """
    note = notes.resolve(project_id, note_id, body.resolved, annotation_type)
    names = {key: record.name for key, record in images.load(project_id).items()}
    return note_out(note, names)
