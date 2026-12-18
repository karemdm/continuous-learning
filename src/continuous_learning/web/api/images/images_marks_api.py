"""Routes of the image marks: flag images with a note, mark their labels checked, count both.

A flag ("fix later") and a check (a second look confirmed the label) never change what a model learns or
measures, so these routes are allowed while a job uses the project. See ``data/media/image_marks.py``.
"""

from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel, ConfigDict, Field

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.labeling.classes.filters import class_filter
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, MarksDep, NotesDep, TasksDep
from continuous_learning.web.api.images.images_schemas import REMOVE_MAX
from continuous_learning.web.api.images.images_trash_api import IdsOut
from continuous_learning.web.api.projects.projects_api import TYPE_PATH

router = APIRouter(prefix="/api")

TEXT_MAX = 1000  # what a body may carry; the note itself is checked by ``flag_note`` (200 characters)


class FlagIn(BaseModel):
    """Body of ``POST .../flags/add``: the images and the note (empty for none)."""

    model_config = ConfigDict(extra="forbid")

    ids: list[str] = Field(max_length=REMOVE_MAX)
    note: str = Field(default="", max_length=TEXT_MAX)


class MarkIdsIn(BaseModel):
    """Body of ``POST .../flags/remove``, ``.../checked/add`` and ``.../checked/remove``: the images."""

    model_config = ConfigDict(extra="forbid")

    ids: list[str] = Field(max_length=REMOVE_MAX)


class MarkCountsOut(BaseModel):
    """Counts of flagged images, images with open notes, and labelled images checked or not."""

    flagged: int
    labeled: int
    checked: int
    not_checked: int
    open_notes: int = 0


@router.post("/projects/{project_id}/flags/add")
def add_flag(project_id: str, body: FlagIn, images: ImagesDep, marks: MarksDep) -> IdsOut:
    """Flag images, or change the note of images already flagged.

    Args:
        project_id: the project id.
        body: the ids (ids the project does not list are ignored) and the note.
        images: the image store.
        marks: the mark store.

    Returns:
        The ids flagged now or whose note changed; 422 ``flag_note_too_long``.
    """
    listed = images.load(project_id)
    return IdsOut(ids=marks.flag(project_id, [key for key in body.ids if key in listed], body.note))


@router.post("/projects/{project_id}/flags/remove")
def remove_flag(project_id: str, body: MarkIdsIn, images: ImagesDep, marks: MarksDep) -> IdsOut:
    """Take the flag off images.

    Args:
        project_id: the project id.
        body: the ids (ids without a flag are ignored).
        images: the image store (it says the project exists).
        marks: the mark store.

    Returns:
        The ids that had a flag.
    """
    images.projects.get(project_id)
    return IdsOut(ids=marks.unflag(project_id, body.ids))


@router.post(TYPE_PATH + "/checked/add")
def add_checked(
    project_id: str, annotation_type: str, body: MarkIdsIn, labels: LabelsDep, marks: MarksDep
) -> IdsOut:
    """Mark the labels of images in an annotation type as checked, with the time.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        body: the ids (images without a label in the type, or not listed, are ignored).
        labels: the label store.
        marks: the mark store.

    Returns:
        The ids checked now; 404 ``project_not_found`` or ``type_not_found``.
    """
    revisions = labels.revisions(project_id, annotation_type)
    return IdsOut(ids=marks.check(project_id, annotation_type, body.ids, revisions))


@router.post(TYPE_PATH + "/checked/remove")
def remove_checked(
    project_id: str, annotation_type: str, body: MarkIdsIn, labels: LabelsDep, marks: MarksDep
) -> IdsOut:
    """Take the check off the labels of images in an annotation type.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        body: the ids (ids without a check are ignored).
        labels: the label store (it says the project and the type exist).
        marks: the mark store.

    Returns:
        The ids that had a check; 404 ``project_not_found`` or ``type_not_found``.
    """
    labels.revisions(project_id, annotation_type)
    return IdsOut(ids=marks.uncheck(project_id, annotation_type, body.ids))


@router.get(TYPE_PATH + "/marks")
def count_marks(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    marks: MarksDep,
    notes: NotesDep,
    tasks: TasksDep,
    class_id: Annotated[list[str] | None, Query()] = None,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
) -> MarkCountsOut:
    """Count the flagged images, the labelled images of a type that are checked or not, and the noted images.

    Args:
        project_id: the project id.
        annotation_type: the annotation type.
        labels: the label store.
        marks: the mark store.
        notes: the note store (``open_notes`` counts the images with an open note in the type).
        tasks: the task store (``task`` and ``job`` take their images).
        class_id: only the images of these classes (labelled with one, or with a box of one; repeat it for
            several; 422 ``invalid_request`` above 50), as the list of images filters them, so the counts
            agree with the images shown; absent counts every image.
        task: only the images of this task (404 ``task_not_found``).
        job: only the images of this job of the task, from 1 (404 ``task_job_not_found``); it needs ``task``.

    Returns:
        The counts (the images in the trash are left out); 404 ``project_not_found`` or ``type_not_found``.

    Raises:
        InvalidRequest: if ``job`` is given without ``task``.
    """
    if job is not None and task is None:
        raise InvalidRequest("job")
    revisions = labels.revisions(project_id, annotation_type)
    listed = labels.images.active(project_id)
    wanted = class_filter(class_id)
    if wanted:
        listed = {item: listed[item] for item in labels.ids_of_classes(project_id, annotation_type, wanted)}
    if task is not None:
        only = set(tasks.image_ids(project_id, task, job))
        listed = {item: value for item, value in listed.items() if item in only}
    revisions = {item: rev for item, rev in revisions.items() if item in listed}
    checked = len(marks.checked(project_id, annotation_type, revisions))
    flagged = sum(1 for image in marks.flags(project_id) if image in listed)
    noted = sum(1 for image in notes.open_images(project_id, annotation_type) if image in listed)
    return MarkCountsOut(
        flagged=flagged,
        labeled=len(revisions),
        checked=checked,
        not_checked=len(revisions) - checked,
        open_notes=noted,
    )
