"""Routes of the images: import, list, remove and serve the files. Routers only validate and call the domain.

An import is a job of the queue: the route validates, spools the uploaded files, queues the job and answers
202 with it; the interface polls ``/api/jobs/{id}``. The files are served by image id, and only ids that a
project has: an id nobody lists is a 404, so the store is never browsable.
"""

from collections.abc import Mapping
from typing import Annotated, Literal, cast

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.system_folders import ensure_confirmed
from continuous_learning.data.importing.jobs import (
    ensure_no_import,
    submit_import_folder,
    submit_import_uploads,
)
from continuous_learning.data.media.image_collect import check_folder
from continuous_learning.data.media.image_records import ImageRecord
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.masks import region_overlay
from continuous_learning.data.media.thumbnails import THUMB_SIZE, content_type_of
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import has_suggestion, shows_suggestion
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.ranking import LOOKS_NEW, UNSURE, VARIETY
from continuous_learning.ml.versions import read_order, suggesting_version
from continuous_learning.projects.project_models import ANOMALY, DEFECT_COLOR, default_type
from continuous_learning.projects.task_models import parse_job_size
from continuous_learning.projects.tasks import ImportTarget, Tasks
from continuous_learning.web.api.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.labels_api import LabelsDep
from continuous_learning.web.api.projects_api import ProjectsDep, Strict, TasksDep

router = APIRouter(prefix="/api")

LevelName = Literal["likely", "uncertain", "dont_know"]
StatusName = Literal["to_label", "in_progress", "complete", "no_object"]
ReasonName = Literal["unsure", "looks_new", "variety"]
PAGE_DEFAULT = 200
PAGE_MAX = 500
IDS_MAX = 500  # the most image ids the ``ids`` filter takes
IDS_QUERY_MAX = 20000  # the longest ``ids`` text (500 ids with room to spare)
NAME_QUERY_MAX = 200  # the longest text of the file name filter
REMOVE_MAX = 10_000
CACHE_FOREVER = "public, max-age=31536000, immutable"  # the id is the hash of the bytes: it never changes
NOT_MODIFIED = 304
ACCEPTED = 202


class ImageLabelOut(BaseModel):
    """The class of an image in an annotation type, in a list (the whole label: ``GET .../labels/{id}``)."""

    class_id: str
    source: str
    rev: int


class ImageReferenceOut(BaseModel):
    """The reference label of an image: it has one; ``class_id`` only when the request asked to see it."""

    class_id: str | None
    seen: bool


class ImageSuggestionOut(BaseModel):
    """What a model suggests for an image nobody labelled: the class and the level (never a percentage)."""

    class_id: str | None
    level: str | None
    rejected: list[str] = []


class ImageOut(BaseModel):
    """An image of a project.

    ``label`` is null while it has no class, ``reference`` while it has no reference label and ``suggestion``
    while no model guessed for it, a person already labelled it, or it has a reference nobody has seen. Of an
    image whose reference nobody has seen a list never gives the class or the level of the suggestion: with
    ``include_reference`` it gives an empty ``suggestion`` (no class, no level) to say that there is one.
    """

    id: str
    name: str
    aliases: list[str]
    width: int
    height: int
    bytes: int
    added: str
    group: str
    task: int | None = None
    boxes: int = 0
    masks: int = 0
    complete: bool = False
    absent: int = 0
    label: ImageLabelOut | None = None
    reference: ImageReferenceOut | None = None
    suggestion: ImageSuggestionOut | None = None
    reason: ReasonName | None = None


class OrderOut(BaseModel):
    """The most useful order a list follows (``sort=useful``).

    ``ready`` is false while the version whose suggestions are shown kept no order (no version yet, a
    fine-tuned one, or one made before orders were kept): the list then keeps its default order.
    """

    ready: bool
    model: int | None = None


class ImageListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/images``: a page, the total and (``sort=useful``) the order."""

    total: int
    offset: int
    limit: int
    items: list[ImageOut]
    order: OrderOut | None = None


class RemovedOut(BaseModel):
    """Answer of ``DELETE /api/projects/{id}/images``."""

    removed: list[str]


class FolderImport(Strict):
    """Body of ``POST /api/projects/{id}/images/import-folder``."""

    path: str = Field(min_length=1)
    detect_masks: bool = True
    confirmed: bool = False
    task_name: str | None = None
    job_size: int | None = None


class ImageIds(Strict):
    """Body of ``DELETE /api/projects/{id}/images``."""

    ids: list[str] = Field(max_length=REMOVE_MAX)


def get_images(request: Request) -> Images:
    """Give the images of the open workspace.

    Args:
        request: the request.

    Returns:
        The ``Images`` kept in the application state.
    """
    images: Images = request.app.state.images
    return images


ImagesDep = Annotated[Images, Depends(get_images)]


def image_out(
    record: ImageRecord,
    entry: LabelEntry | None = None,
    task: int | None = None,
    show_reference: bool = False,
    include_reference: bool = False,
    reasons: Mapping[str, str | None] | None = None,
) -> ImageOut:
    """Turn an image of the domain into its JSON shape.

    Args:
        record: the image.
        entry: its entry in the label index, or None.
        task: the id of its task, or None.
        show_reference: True to give the class of its reference label (else only that it has one).
        include_reference: True to say that an image whose reference no person has seen has a suggestion (an
            empty ``suggestion``: no class and no level, so the measure stays blind); by default it has none.
        reasons: the reason of each image in a most useful order; an image kept to measure never gets one.

    Returns:
        The response model.
    """
    label = None
    if entry is not None and entry.class_id is not None and entry.source is not None:
        label = ImageLabelOut(class_id=entry.class_id, source=entry.source, rev=entry.rev)
    reference = None
    if entry is not None and entry.reference is not None:
        reference = ImageReferenceOut(class_id=entry.reference if show_reference else None, seen=entry.seen)
    suggestion = None
    if entry is not None and shows_suggestion(entry):
        suggestion = ImageSuggestionOut(
            class_id=entry.suggested, level=entry.level, rejected=list(entry.rejected)
        )
    elif entry is not None and include_reference and has_suggestion(entry):
        suggestion = ImageSuggestionOut(
            class_id=None, level=None
        )  # kept to measure: it has one, the list does not say which
    return ImageOut(
        id=record.id,
        name=record.name,
        aliases=list(record.aliases),
        width=record.width,
        height=record.height,
        bytes=record.bytes,
        added=record.added,
        group=record.group,
        task=task,
        boxes=0 if entry is None else sum(count for _, count in entry.boxes),
        masks=len(record.masks),
        complete=entry is not None and entry.complete,
        absent=0 if entry is None else len(entry.absent),
        reference=reference,
        label=label,
        suggestion=suggestion,
        reason=reason_out(record.id, entry, reasons),
    )


def reason_out(
    image_id: str, entry: LabelEntry | None, reasons: Mapping[str, str | None] | None
) -> ReasonName | None:
    """Give the reason of an image in a most useful order, never for an image kept to measure.

    Args:
        image_id: the image.
        entry: its entry in the label index, or None.
        reasons: the reason of each image of the order, or None outside such an order.

    Returns:
        ``unsure``, ``looks_new``, ``variety`` or None.
    """
    if reasons is None or (entry is not None and entry.in_evaluation):
        return None
    reason = reasons.get(image_id)
    return cast(ReasonName, reason) if reason in (UNSURE, LOOKS_NEW, VARIETY) else None


def file_response(request: Request, path: str, media_type: str, etag: str) -> Response:
    """Serve an immutable file with its cache headers, or a 304 when the browser already has it.

    Args:
        request: the request (its ``If-None-Match`` is checked).
        path: the file to send.
        media_type: its content type.
        etag: the entity tag, without quotes.

    Returns:
        A 304 without body, or the file.
    """
    quoted = '"' + etag + '"'
    headers = {"ETag": quoted, "Cache-Control": CACHE_FOREVER, "X-Content-Type-Options": "nosniff"}
    known = [part.strip().removeprefix("W/") for part in request.headers.get("if-none-match", "").split(",")]
    if quoted in known or "*" in known:
        return Response(status_code=NOT_MODIFIED, headers=headers)
    return FileResponse(path, media_type=media_type, headers=headers)


@router.get("/projects/{project_id}/images/{image_id}/defect-region.png")
def get_defect_region(
    project_id: str, image_id: str, request: Request, images: ImagesDep, labels: LabelsDep
) -> Response:
    """Send the region of the defect that came with an image (its imported mask) as an overlay PNG.

    Args:
        project_id: the project.
        image_id: the image id.
        request: the request.
        images: the image store.
        labels: the label store.

    Returns:
        A PNG of the size of the image: the defect colour where the mask is marked, transparent elsewhere.
        404 when the project has no such image, the image came with no mask, or it is kept to measure (its
        mask would tell its class).
    """
    record = images.load(project_id).get(image_id)
    if record is None or not record.masks:
        raise ImageNotFound(image_id)
    labelled = labels.get(project_id, image_id, annotation_type=ANOMALY)
    if labelled.reference is not None and labelled.reference.seen_at is None and labelled.class_label is None:
        raise ImageNotFound(image_id)
    mask = record.masks[0]
    color = (int(DEFECT_COLOR[1:3], 16), int(DEFECT_COLOR[3:5], 16), int(DEFECT_COLOR[5:7], 16))
    body = region_overlay(images.mask_path(mask.id, mask.ext), color)
    etag = f"{mask.id}-region"
    if f'"{etag}"' in request.headers.get("if-none-match", ""):
        return Response(status_code=NOT_MODIFIED, headers={"ETag": f'"{etag}"'})
    headers = {
        "ETag": f'"{etag}"',
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
    }
    return Response(body, media_type="image/png", headers=headers)


@router.post("/projects/{project_id}/images/import-folder", status_code=ACCEPTED)
def import_folder(
    project_id: str,
    body: FolderImport,
    projects: ProjectsDep,
    images: ImagesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
) -> JobOut:
    """Queue the import of every image of a folder, subfolders included.

    The new images make one new task (closed): ``task_name`` names it and ``job_size`` splits it in jobs.

    Args:
        project_id: the project id.
        body: the path of the folder and ``detect_masks`` (default true: segmentation masks next to their
            images are kept with the images instead of being imported as images) and ``confirmed`` (True after
            the person was warned that the folder is a system folder or the root of a drive), ``task_name``
            (the name of the new task, default ``Task <n>``) and ``job_size`` (images per job, 1 to 100000;
            none is one job with every image).
        projects: the project store.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store.

    Returns:
        The queued ``import_images`` job (202); its result has the counts, the refused files and ``task``
        (the task that got the new images, or null when it added none).

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        FolderIsSystem: (409) for a system folder that was not confirmed.
        FolderIsDriveRoot: (409) for the root of a drive that was not confirmed.
        TaskNameTaken: (409) if another task has the name.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
    """
    projects.get(project_id)
    folder = check_folder(body.path)
    ensure_confirmed(str(folder), body.confirmed)
    target = tasks.target(project_id, body.task_name, body.job_size)
    return job_out(submit_import_folder(scheduler, images, project_id, folder, body.detect_masks, target))


@router.post("/projects/{project_id}/images/upload", status_code=ACCEPTED)
def upload_images(
    project_id: str,
    images: ImagesDep,
    scheduler: SchedulerDep,
    tasks: TasksDep,
    files: Annotated[list[UploadFile], File()],
    detect_masks: Annotated[bool, Form()] = True,
    paths: Annotated[list[str] | None, Form()] = None,
    task_name: Annotated[str | None, Form()] = None,
    job_size: Annotated[str | None, Form()] = None,
    task: Annotated[int | None, Form()] = None,
    keep_open: Annotated[bool, Form(alias="open")] = False,
) -> JobOut:
    """Queue the import of images sent by the browser (``multipart/form-data``, one ``files`` part each).

    The files are copied to a temporary folder before the answer, because the request body ends with it; the
    job imports them and removes the folder. The new images make a new task, or join an open one: a big upload
    sent in batches sends the first with ``open=true``, the next ones with ``task`` (the id in the ``task`` of
    the result of the first) and the last without ``open``, which closes the task.

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store.
        files: the uploaded files.
        detect_masks: as for a folder; a mask is only paired with an image of the same request.
        paths: one ``paths`` part per file, in the same order: its relative path in the chosen or dropped
            folder. Masks are paired by it, as in a folder (``masks/a.png`` with ``images/a.jpg``).
        task_name: the name of the new task (default ``Task <n>``); ignored with ``task``.
        job_size: images per job of the new task (1 to 100000; empty is one job with every image).
        task: the id of an open task to append to, instead of creating one.
        keep_open: the form field ``open``: leave the task open for a next batch (default: close it).

    Returns:
        The queued ``import_images`` job (202), as for a folder.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        TaskNameTaken: (409) if another task has the name.
        TaskNotFound: (404) if ``task`` is not a task of the project.
        TaskClosed: (409) if ``task`` is closed.
        JobSizeInvalid: (422) if ``job_size`` is not a whole number from 1 to 100000.
    """
    return queue_upload(
        project_id,
        images,
        scheduler,
        tasks,
        files,
        detect_masks,
        paths or [],
        tasks.target(project_id, task_name, parse_job_size(job_size), task, keep_open),
    )


def queue_upload(
    project_id: str,
    images: Images,
    scheduler: Scheduler,
    tasks: Tasks,
    files: list[UploadFile],
    detect_masks: bool,
    paths: list[str],
    target: ImportTarget,
) -> JobOut:
    """Copy the files of an upload and queue their import into a task.

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        tasks: the task store (it checks nothing here: ``target`` was checked by ``Tasks.target``).
        files: the uploaded files.
        detect_masks: keep masks with their photos.
        paths: the relative path of each file, in the same order (may be shorter).
        target: where the new images go.

    Returns:
        The queued ``import_images`` job.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
    """
    ensure_no_import(scheduler, images, project_id)  # before copying the files
    uploads = [(item.filename or "", item.file) for item in files]
    spooled = images.spool_uploads(project_id, uploads, paths)
    return job_out(submit_import_uploads(scheduler, images, project_id, spooled, detect_masks, target))


@router.get("/projects/{project_id}/images")
def list_images(
    project_id: str,
    labels: LabelsDep,
    tasks: TasksDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=PAGE_MAX)] = PAGE_DEFAULT,
    state: Literal["all", "unlabeled", "labeled"] = "all",
    class_id: Annotated[list[str] | None, Query()] = None,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
    role: Literal["reference", "support", "unlabeled"] | None = None,
    level: Annotated[list[LevelName] | None, Query()] = None,
    marks: Literal["complete", "boxes", "empty"] | None = None,
    status: Annotated[list[StatusName] | None, Query()] = None,
    show_reference: bool = False,
    suggested: bool | None = None,
    include_reference: bool = False,
    sort: Literal["import", "review", "useful"] = "import",
    check: bool = False,
    q: Annotated[str | None, Query(max_length=NAME_QUERY_MAX)] = None,
    ids: Annotated[str | None, Query(max_length=IDS_QUERY_MAX)] = None,
) -> ImageListOut:
    """List the images of a project, a page at a time, in import order (or the review order).

    The images are shared by the annotation types of the project; the filter and the label of each image are
    those of one annotation type.

    Args:
        project_id: the project id.
        labels: the label store.
        offset: how many images to skip.
        limit: the most images to return (up to 500).
        state: ``all``, ``labeled`` (has a label in the annotation type) or ``unlabeled``; the total counts
            the matching images.
        class_id: only the images of this class: labelled with it or, for boxes, with a box of it (in a
            ``suggested`` or ``level`` list: shown with a suggestion of it); repeat it for several classes
            (``class_id=c001&class_id=c004``), which means any of them, so an image with boxes of both
            counts once; up to 50 (422 ``invalid_request`` above), an unknown id matches nothing. It composes
            (AND) with ``state``, ``suggested``, ``level``, ``task`` and ``job``; ``role`` and ``marks``
            ignore it. An image kept to measure never matches by its hidden suggestion.
        annotation_type: the query parameter ``type``: the annotation type whose labels filter and go with
            the images (``classification`` when not given, or the first type of a project without it); 404
            ``type_not_found`` when the project does not have it.
        tasks: the task store.
        task: only the images of this task (404 ``task_not_found``), in the order of the task.
        job: only the images of this job of the task, from 1 (404 ``task_job_not_found``); it needs ``task``
            (422 ``invalid_request``).
        role: only the images with this role: ``reference`` (has a reference label that no person has seen:
            it measures), ``support`` (has a class: it teaches) or ``unlabeled``; ``state`` and ``class_id``
            are then ignored.
        level: only the images nobody labelled whose suggestion has this level (``likely``, ``uncertain`` or
            ``dont_know``); repeat it for several levels (``level=likely&level=uncertain``); ``state`` is then
            ignored.
        marks: deprecated alias, kept for one release (use ``status``): for an annotation type of boxes, only
        the
            images marked ``complete`` (complete and no object together), with ``boxes`` or ``empty`` (no box
            and not complete); ``state``, ``class_id`` and ``status`` are then ignored.
        status: for an annotation type of boxes, only the images in one of these states: ``to_label`` (no box,
            not complete, no class marked absent, and nothing to review), ``in_progress`` (boxes or an absent
            mark, not complete), ``complete`` (marked complete, with boxes) or ``no_object`` (marked complete,
            no box); repeat it for several (``status=complete&status=no_object``). Each image is in exactly
            one state. It composes (AND) with ``suggested``, ``class_id``, ``task`` and ``job``; 422
            ``invalid_request`` for a type that is not of boxes.
        show_reference: True to give the class of each reference label; by default an image only says that it
            has one, so a screen that must stay blind never receives the answer.
        suggested: True for only the images pending review: no label in the annotation type and a suggestion
            (of ``level`` when given); False for only the images to label (no label and nothing to review: the
            images held back by the reference rule count here unless ``include_reference``); ``state`` and
            ``role`` are then ignored.
        include_reference: True to include the images whose reference no person has seen in ``suggested``
            and to give an empty suggestion for them; by default they are held back (not listed by those
            filters and without ``suggestion`` in any list), so the measure stays blind. Such an image never
            matches ``level`` and goes last with ``sort=review``, so its level cannot be inferred.
        sort: ``import`` (default), ``review`` (only with ``suggested``): Uncertain, Don't know, then
            Likely, import order inside a level, or ``useful`` (only with ``suggested``): the most useful
            order kept by the version whose suggestions are shown (``ml/ranking.py``), each image with its
            ``reason``; images it does not hold follow in import order and the images kept to measure come
            last in import order, without a reason. Without such an order (``order.ready`` false) the list
            keeps its default: import order, or the review order with ``suggested=true``.
        check: with ``suggested=true``, only the images to check: a person marked them as having no object
            (complete with no box, or a class marked absent) and a version found a box there.
        q: only the images whose file name contains this text, ignoring case (and surrounding spaces); blank
            is no filter; 422 ``invalid_request`` above 200 characters. It composes (AND) with every other
            filter.
        ids: only these images: a comma list of image ids (up to 500, 422 ``invalid_request`` above; blank
            items are skipped); an id the project does not have matches nothing. It composes (AND) with every
            other filter, including ``task`` and ``job``; the images come in the order of
            the ids (of the task when it is given).

    Returns:
        The page and the total of matching images, each with its task, its label in the annotation type
        (class and provenance) when it has one, its suggestion when nobody labelled it and its reference (see
        ``show_reference``).
    """
    if job is not None and task is None:
        raise InvalidRequest("job")
    annotation_type = annotation_type or default_type(labels.projects.get(project_id))
    only = None if task is None else tasks.image_ids(project_id, task, job)
    wanted = parse_ids(ids)
    if wanted is not None:
        keep = set(wanted)
        only = tuple(wanted) if only is None else tuple(image_id for image_id in only if image_id in keep)
    useful = sort == "useful" and suggested is not None
    number, kept = useful_of(labels, project_id, annotation_type) if useful else (None, None)
    reasons = dict(kept or [])
    total, page = labels.list_images(
        project_id,
        state,
        offset,
        limit,
        class_id,
        annotation_type=annotation_type,
        only=only,
        role=role,
        level=level,
        marks=marks,
        status=status,
        suggested=suggested,
        include_reference=include_reference,
        review_order=sort == "review" or (useful and kept is None and bool(suggested)),
        useful_order=None if kept is None else [image_id for image_id, _ in kept],
        check=check,
        name=q,
    )
    member = tasks.membership(project_id)
    items = [
        image_out(record, entry, member.get(record.id), show_reference, include_reference, reasons)
        for record, entry in page
    ]
    order = OrderOut(ready=kept is not None, model=number) if useful else None
    return ImageListOut(total=total, offset=offset, limit=limit, items=items, order=order)


def parse_ids(ids: str | None) -> list[str] | None:
    """Read the comma list of the ``ids`` filter.

    Args:
        ids: the query text (None when the filter is not used).

    Returns:
        The ids without blanks or repeats, in the order given (None when the filter is not used).

    Raises:
        InvalidRequest: (422) if the list has more than ``IDS_MAX`` ids.
    """
    if ids is None:
        return None
    wanted = list(dict.fromkeys(part.strip() for part in ids.split(",") if part.strip()))
    if len(wanted) > IDS_MAX:
        raise InvalidRequest("ids")
    return wanted


def useful_of(
    labels: Labels, project_id: str, annotation_type: str
) -> tuple[int | None, list[tuple[str, str | None]] | None]:
    """Find the most useful order of a type: the one kept by the version whose suggestions are shown.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        The version number (None without a version) and its order (None when it kept none).
    """
    project_dir = labels.projects.path_of(project_id)
    number = suggesting_version(project_dir, annotation_type)
    return number, None if number is None else read_order(project_dir, number)


@router.delete("/projects/{project_id}/images")
def remove_images(project_id: str, body: ImageIds, images: ImagesDep) -> RemovedOut:
    """Remove images from a project (the index only; the stored file stays).

    Args:
        project_id: the project id.
        body: the ids; unknown ids are ignored.
        images: the image store.

    Returns:
        The ids that were removed.
    """
    return RemovedOut(removed=images.remove(project_id, body.ids))


@router.get("/images/{image_id}/thumb")
def get_thumbnail(image_id: str, request: Request, images: ImagesDep) -> Response:
    """Send the thumbnail (256 px WebP) of an image that a project has.

    Args:
        image_id: the image id.
        request: the request.
        images: the image store.

    Returns:
        The file, cacheable forever; 404 for an id no project has.
    """
    path = images.thumbnail_of(image_id)
    return file_response(request, str(path), "image/webp", f"{image_id}-{THUMB_SIZE}")


@router.get("/images/{image_id}/file")
def get_file(image_id: str, request: Request, images: ImagesDep) -> Response:
    """Send the original file of an image that a project has.

    Args:
        image_id: the image id.
        request: the request.
        images: the image store.

    Returns:
        The file with the content type of its real format, cacheable forever; 404 for an id no project has.
    """
    record, path = images.original_of(image_id)
    return file_response(request, str(path), content_type_of(record.extension), record.id)
