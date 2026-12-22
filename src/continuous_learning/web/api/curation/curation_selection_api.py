"""Routes that act on a selection of Curation: read it, send it to review, switch its role.

``POST /api/projects/{id}/curation/selection`` turns a list of ids, a cluster of the map or saved regions
into a page of images (the shape of the Images list) and what the selection holds.
``POST .../curation/review`` sends the images that wait for an answer to a suggestion to the review queue
(``GET`` reads what is still pending,
``DELETE`` empties it). ``POST .../curation/role`` keeps images to measure or teaches with them; without
``confirm`` it only says what it would change, and with it the change is made and the measure of the versions
made before is flagged ``measure_not_comparable``. Nothing here is automatic: every change is a person's
action on a selection they have seen.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.curation.review_queue import read_queue, write_queue
from continuous_learning.ml.curation.roles import record_role_change
from continuous_learning.ml.curation.selection import selected_ids, summarize
from continuous_learning.ml.versions.models import list_cards
from continuous_learning.projects.project_models import default_type
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, TasksDep
from continuous_learning.web.api.images.images_schemas import PAGE_MAX, REMOVE_MAX, ImageListOut
from continuous_learning.web.api.images.images_views import listed_items
from continuous_learning.web.api.projects.projects_api import Strict

router = APIRouter(prefix="/api")


class SelectionIn(Strict):
    """Body of ``POST .../curation/selection``: the ids, or a cluster of the map; the task is the scope."""

    ids: list[str] | None = Field(default=None, max_length=REMOVE_MAX)
    cluster: int | None = Field(default=None, ge=0)
    regions: list[str] | None = Field(default=None, max_length=50)
    task: int | None = Field(default=None, ge=1)
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=120, ge=1, le=PAGE_MAX)
    annotation_type: str | None = Field(default=None, alias="type")


class SelectionOut(ImageListOut):
    """A page of the selection, what it holds and its ids (at most what the action routes accept)."""

    summary: JsonObject
    ids: list[str]
    complete: bool = True


class ReviewIn(Strict):
    """Body of ``POST .../curation/review``."""

    ids: list[str] = Field(max_length=REMOVE_MAX)
    annotation_type: str | None = Field(default=None, alias="type")


class ReviewQueuedOut(BaseModel):
    """Answer of ``POST .../curation/review``: the size of the queue and the ids left out."""

    queued: int
    skipped: list[str]


class ReviewIdsOut(BaseModel):
    """Answer of ``GET`` and ``DELETE .../curation/review``: the queued images still pending."""

    ids: list[str]


class RoleFailureOut(BaseModel):
    """An image whose role could not change, and why."""

    id: str
    reason: str


class RoleOut(BaseModel):
    """Answer of ``POST .../curation/role`` (``failed`` only once the change was applied)."""

    applied: bool
    role: str
    changes: int
    versions: list[int]
    leaving_measure: int
    failed: list[RoleFailureOut] | None = None


class RoleIn(Strict):
    """Body of ``POST .../curation/role``: the images, the role they get, and whether the person confirmed."""

    ids: list[str] = Field(max_length=REMOVE_MAX)
    role: Literal["teach", "measure"]
    confirm: bool = False
    annotation_type: str | None = Field(default=None, alias="type")


@router.post("/projects/{project_id}/curation/selection")
def read_selection(
    project_id: str, body: SelectionIn, images: ImagesDep, labels: LabelsDep, tasks: TasksDep
) -> SelectionOut:
    """Give a page of a selection and what it holds.

    Args:
        project_id: the project id.
        body: ``ids``, ``cluster`` or ``regions`` (exactly one), the ``task`` scope, and the page.
        images: the image store.
        labels: the label store.
        tasks: the task store.

    Returns:
        A page of images in the shape of ``GET .../images`` (``total`` is the size of the selection), its
        ``summary`` (``count``, ``taught``, ``measure``, ``unlabeled``, ``classes``, ``suggested``,
        ``tasks``) and its ``ids`` (see below); 422 ``invalid_request`` unless exactly one of ``ids``,
        ``cluster`` and ``regions`` is given; 404 ``region_not_found``. ``ids`` stops at the most the action
        routes accept; ``complete`` is false when the selection holds more (the rest is read by ``offset``).
    """
    kind = body.annotation_type or default_type(images.projects.get(project_id))
    ids = selected_ids(images, tasks, project_id, kind, body.ids, body.cluster, body.task, body.regions)
    _, everything = labels.list_images(project_id, "all", 0, max(1, len(ids)), annotation_type=kind, only=ids)
    measure = labels.reference_ids(project_id, kind)
    summary = summarize(
        [(item.id, entry) for item, entry in everything], measure, tasks.membership(project_id)
    )
    page = everything[body.offset : body.offset + body.limit]
    items = listed_items(tasks, project_id, page, False, False, {}, annotation_type=kind)
    return SelectionOut(
        total=len(everything),
        offset=body.offset,
        limit=body.limit,
        items=items,
        summary=summary,
        ids=ids[:REMOVE_MAX],
        complete=len(ids) <= REMOVE_MAX,
    )


@router.post("/projects/{project_id}/curation/review")
def send_to_review(project_id: str, body: ReviewIn, images: ImagesDep, labels: LabelsDep) -> ReviewQueuedOut:
    """Send images to the review queue: the ones that wait for an answer to a suggestion.

    Args:
        project_id: the project id.
        body: the ids.
        images: the image store.
        labels: the label store.

    Returns:
        ``queued`` (how many images are in the queue now), ``skipped`` (the ids with no pending suggestion).
    """
    kind = body.annotation_type or default_type(images.projects.get(project_id))
    wanted = [item for item in dict.fromkeys(body.ids)]
    _, pending = labels.list_images(
        project_id, "all", 0, max(1, len(wanted)), annotation_type=kind, only=wanted, suggested=True
    )
    queue = [item.id for item, _ in pending]
    write_queue(images.projects.path_of(project_id), queue)
    queued = set(queue)
    return ReviewQueuedOut(queued=len(queue), skipped=[item for item in wanted if item not in queued])


@router.get("/projects/{project_id}/curation/review")
def read_review(
    project_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
) -> ReviewIdsOut:
    """Give the part of the review queue that still waits for an answer.

    Args:
        project_id: the project id.
        images: the image store.
        labels: the label store.
        annotation_type: the annotation type (the default type of the project when not given).

    Returns:
        ``ids``: the queued images that are still pending, in the order they were sent.
    """
    kind = annotation_type or default_type(images.projects.get(project_id))
    queued = read_queue(images.projects.path_of(project_id))
    _, pending = labels.list_images(
        project_id, "all", 0, max(1, len(queued)), annotation_type=kind, only=queued, suggested=True
    )
    return ReviewIdsOut(ids=[item.id for item, _ in pending])


@router.delete("/projects/{project_id}/curation/review")
def clear_review(project_id: str, images: ImagesDep) -> ReviewIdsOut:
    """Empty the review queue.

    Args:
        project_id: the project id.
        images: the image store.

    Returns:
        ``{"ids": []}``; 404 ``project_not_found``.
    """
    images.projects.get(project_id)
    write_queue(images.projects.path_of(project_id), [])
    return ReviewIdsOut(ids=[])


@router.post("/projects/{project_id}/curation/role", response_model_exclude_none=True)
def switch_role(project_id: str, body: RoleIn, images: ImagesDep, labels: LabelsDep) -> RoleOut:
    """Keep images to measure (``measure``) or teach with them (``teach``): the role of an image switches.

    Without ``confirm`` nothing changes and the answer says what would. With it the labels move (a taught
    image becomes a reference label, a reference label becomes the image's class), the roles are stamped as
    changed, and the measure of every version made before is flagged ``measure_not_comparable``.

    Args:
        project_id: the project id.
        body: the ids, the new role and ``confirm``.
        images: the image store.
        labels: the label store.

    Returns:
        ``applied``, the ``images`` that change (``changes``) or changed, those that cannot
        (``failed``: id and reason), ``versions`` (the numbers of the versions whose measure stops being
        comparable) and, for ``teach``, ``leaving_measure``: images that leave the set kept to measure.
    """
    kind = body.annotation_type or default_type(images.projects.get(project_id))
    folder = images.projects.path_of(project_id)
    known = images.active(project_id)
    wanted = [item for item in dict.fromkeys(body.ids) if item in known]
    measure = labels.reference_ids(project_id, kind)
    teaching = labels.labeled_ids(project_id, kind) - measure  # only a labeled image can be kept to measure
    changing = [item for item in wanted if (item in (measure if body.role == "teach" else teaching))]
    versions = [int(card["number"]) for card in list_cards(folder, kind)]
    leaving = len(changing) if body.role == "teach" else 0
    answer = RoleOut(
        applied=False, role=body.role, changes=len(changing), versions=versions, leaving_measure=leaving
    )
    if not body.confirm or not changing:
        return answer
    if body.role == "measure":
        report = labels.reserve(project_id, changing, annotation_type=kind)
    else:
        report = labels.promote_reference(project_id, changing, annotation_type=kind)
    if report.updated:
        record_role_change(folder)
    failed = [RoleFailureOut(id=item.image_id, reason=item.code) for item in report.failed]
    return answer.model_copy(update={"applied": True, "changes": len(report.updated), "failed": failed})
