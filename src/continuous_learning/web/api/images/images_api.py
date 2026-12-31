"""Routes of the images: import, list, remove and serve the files. Routers only validate and call the domain.

An import is a job of the queue: the route validates, spools the uploaded files, queues the job and answers
202 with it; the interface polls ``/api/jobs/{id}``. The files are served by image id, and only ids that a
project has: an id nobody lists is a 404, so the store is never browsable.
"""

from dataclasses import dataclass
from functools import partial
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, Query, Request
from fastapi.responses import FileResponse, Response
from starlette.responses import MalformedRangeHeader

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.data.media.display import displayable_png, needs_conversion
from continuous_learning.data.media.masks import region_overlay
from continuous_learning.data.media.thumbnails import SCREEN_SIZE, THUMB_SIZE, content_type_of
from continuous_learning.labeling.classes.constants import Role
from continuous_learning.projects.image_records import IMAGE_EXCLUDED
from continuous_learning.projects.project_models import ANOMALY, DEFECT_COLOR
from continuous_learning.web.api.deps import ImagesDep, LabelsDep, TasksDep
from continuous_learning.web.api.images.images_mark_filter import MarkFilterDep, fill_marks
from continuous_learning.web.api.images.images_order import ImageOrderDep
from continuous_learning.web.api.images.images_paging import PageQueryDep, start_of
from continuous_learning.web.api.images.images_schemas import (
    CACHE_FOREVER,
    IDS_QUERY_MAX,
    NAME_QUERY_MAX,
    NOT_MODIFIED,
    REGION_ID_MAX,
    ImageIds,
    ImageListOut,
    LevelName,
    OrderOut,
    RemovedOut,
    StatusName,
)
from continuous_learning.web.api.images.images_views import (
    kept_order_of,
    listed_items,
    listing_scope,
)

router = APIRouter(prefix="/api")


def is_fresh(request: Request, etag: str) -> bool:
    """Tell whether the browser already has a file, by its ``If-None-Match``.

    Args:
        request: the request.
        etag: the entity tag of the file, without quotes.

    Returns:
        True when the header names the tag (weak or strong) or is ``*``.
    """
    known = [part.strip().removeprefix("W/") for part in request.headers.get("if-none-match", "").split(",")]
    return f'"{etag}"' in known or "*" in known


class RangedFileResponse(FileResponse):
    """A file response whose malformed ``Range`` header is the error contract, not plain text."""

    @classmethod
    def _parse_range_header(cls, http_range: str, file_size: int) -> list[tuple[int, int]]:
        """Read the ``Range`` header, turning Starlette's malformed-range error into ``InvalidRequest``.

        This overrides a private method of Starlette's ``FileResponse``: if a release renames it, the plain
        text 400 comes back; the malformed-range test of ``test_images_api`` guards it.

        Args:
            http_range: the value of the ``Range`` header.
            file_size: the size of the file in bytes.

        Returns:
            The ``(start, end)`` byte pairs the header asks for.

        Raises:
            InvalidRequest: if the header is malformed.
        """
        try:
            return super()._parse_range_header(http_range, file_size)
        except MalformedRangeHeader as error:
            raise InvalidRequest("range") from error


def file_response(
    request: Request, path: str, media_type: str, etag: str, body: bytes | None = None
) -> Response:
    """Serve an immutable file with its cache headers, or a 304 when the browser already has it.

    Args:
        request: the request (its ``If-None-Match`` is checked).
        path: the file to send.
        media_type: its content type.
        etag: the entity tag, without quotes.
        body: the bytes to send in place of the file (a converted copy); None to send ``path``.

    Returns:
        A 304 without body, or the file.
    """
    headers = {"ETag": f'"{etag}"', "Cache-Control": CACHE_FOREVER, "X-Content-Type-Options": "nosniff"}
    if is_fresh(request, etag):
        return Response(status_code=NOT_MODIFIED, headers=headers)
    if body is not None:
        return Response(body, media_type=media_type, headers=headers)
    return RangedFileResponse(path, media_type=media_type, headers=headers)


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
    if labelled.regions_hidden():
        raise ImageNotFound(image_id)
    mask = record.masks[0]
    etag = f"{mask.id}-region"
    if is_fresh(request, etag):  # before the overlay is drawn
        return Response(status_code=NOT_MODIFIED, headers={"ETag": f'"{etag}"'})
    color = (int(DEFECT_COLOR[1:3], 16), int(DEFECT_COLOR[3:5], 16), int(DEFECT_COLOR[5:7], 16))
    body = region_overlay(images.mask_path(mask.id, mask.ext), color)
    headers = {
        "ETag": f'"{etag}"',
        "Cache-Control": "private, max-age=3600",
        "X-Content-Type-Options": "nosniff",
    }
    return Response(body, media_type="image/png", headers=headers)


@dataclass(frozen=True)
class ReviewQuery:
    """What a list of images shows of the review: suggestions, the reference and the order.

    Attributes:
        show_reference: give the class of each reference label.
        suggested: True for the images pending review, False for the images to label, None for no filter.
        include_reference: include the images whose reference no person has seen.
        sort: ``import``, ``review`` or ``useful``.
        check: only the images marked as having no object where a version found a box.
    """

    show_reference: bool
    suggested: bool | None
    include_reference: bool
    sort: str
    check: bool


def review_query(
    show_reference: bool = False,
    suggested: bool | None = None,
    include_reference: bool = False,
    sort: Literal["import", "review", "useful", "different"] = "import",
    check: bool = False,
) -> ReviewQuery:
    """Read the review parameters of a list of images.

    Args:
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
            order kept by the version whose suggestions are shown (``ml/embeddings/ranking.py``), each image
            with its ``reason``; images it does not hold follow in import order and the images kept to measure
            come last in import order, without a reason. Without such an order (``order.ready`` false) the
            list keeps its default: import order, or the review order with ``suggested=true``. ``different``
            (anomaly only, with ``suggested``) works like ``useful`` with the images the suggesting version
            answered for, the most different from Normal first (by the score of the version, never shown).
        check: with ``suggested=true``, only images marked as having no object where a version found a box.

    Returns:
        The parameters.
    """
    return ReviewQuery(show_reference, suggested, include_reference, sort, check)


ReviewQueryDep = Annotated[ReviewQuery, Depends(review_query)]


@router.get("/projects/{project_id}/images")
def list_images(
    project_id: str,
    labels: LabelsDep,
    tasks: TasksDep,
    marked: MarkFilterDep,
    review: ReviewQueryDep,
    paging: PageQueryDep,
    ordering: ImageOrderDep,
    state: Literal["all", "unlabeled", "labeled"] = "all",
    class_id: Annotated[list[str] | None, Query()] = None,
    annotation_type: Annotated[str | None, Query(alias="type")] = None,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
    role: Role | None = None,
    level: Annotated[list[LevelName] | None, Query()] = None,
    marks: Literal["complete", "boxes", "empty"] | None = None,
    status: Annotated[list[StatusName] | None, Query()] = None,
    image_state: Literal["active", "excluded"] = "active",
    q: Annotated[str | None, Query(max_length=NAME_QUERY_MAX)] = None,
    ids: Annotated[str | None, Query(max_length=IDS_QUERY_MAX)] = None,
    region: Annotated[str | None, Query(max_length=REGION_ID_MAX)] = None,
) -> ImageListOut:
    """List the images of a project, a page at a time (the filter and label are those of one type).

    Args:
        project_id: the project id.
        labels: the label store.
        paging: ``offset``, ``limit`` and ``around``: see ``images_paging.py``.
        ordering: ``order_by`` and ``descending``: see ``images_order.py``.
        state: ``all``, ``labeled`` (has a label in the type) or ``unlabeled``; the total counts the matches.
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
        marked: the tag, flag, check and geometry issue filters: see ``images_mark_filter.py``.
        review: ``show_reference``, ``suggested``, ``include_reference``, ``sort`` and ``check``.
        task: only the images of this task (404 ``task_not_found``), in the order of the task.
        job: only the images of this job of the task, from 1 (404 ``task_job_not_found``, 422 with no task).
        role: only the images with this role: ``taught``, ``measure`` (a reference label no person has
            seen: it is kept to measure), ``in_progress`` or ``unlabeled``; ``state``, ``class_id`` ignored.
        level: only the images nobody labelled whose suggestion has this level (``likely``, ``uncertain`` or
            ``dont_know``); repeat it for several (``level=likely&level=uncertain``); ``state`` is ignored.
        marks: deprecated alias of ``status`` (one release): for a type of boxes, only the images marked
            ``complete``, with ``boxes`` or ``empty`` (neither); ``state``, ``class_id``, ``status`` ignored.
        status: for an annotation type of boxes, only the images in one of these states: ``to_label`` (no box,
            not complete, no class marked absent, and nothing to review), ``in_progress`` (boxes or an absent
            mark, not complete), ``complete`` (marked complete, with boxes) or ``no_object`` (marked complete,
            no box); repeat it for several (``status=complete&status=no_object``). Each image is in exactly
            one state. It composes (AND) with ``suggested``, ``class_id``, ``task`` and ``job``; 422
            ``invalid_request`` for a type that is not of boxes.
        image_state: ``active`` (default) or ``excluded`` (the excluded images are in no other list).
        q: only the images whose file name contains this text, ignoring case and surrounding spaces; blank
            is no filter; 422 above 200 characters. It composes (AND) with every other filter.
        ids: only these images: a comma list of image ids (up to 500, 422 ``invalid_request`` above; blank
            items are skipped); an id the project does not have matches nothing. It composes (AND) with every
            other filter, including ``task`` and ``job``; in the order of the ids (of the task when given).
        region: only the images of a saved region of Curation, any number (a selection too long for ``ids``);
            it composes like ``ids``, in the order of the region; 422 with ``ids``, 404 ``region_not_found``.

    Returns:
        The page and the total of matching images, each with its task, its label in the annotation type
        (class and provenance) when it has one, its suggestion when nobody labelled it and its reference (see
        ``show_reference``), its tags, its flag and when its label was checked.
    """
    annotation_type, only = listing_scope(labels, tasks, project_id, annotation_type, task, job, ids, region)
    useful, number, kept = kept_order_of(labels, project_id, annotation_type, review.sort, review.suggested)
    reasons = dict(kept or [])
    read = partial(
        labels.list_images,
        project_id,
        state,
        class_id=class_id,
        annotation_type=annotation_type,
        only=marked.narrow(project_id, annotation_type, only),
        role=role,
        level=level,
        marks=marks,
        status=status,
        suggested=review.suggested,
        include_reference=review.include_reference,
        review_order=review.sort == "review" or (useful and kept is None and bool(review.suggested)),
        useful_order=None if kept is None else [image_id for image_id, _ in kept],
        check=review.check,
        name=q,
        excluded=image_state == IMAGE_EXCLUDED,
        order=ordering if review.sort == "import" else None,  # a review order asked with ``sort`` wins
    )
    offset = start_of(read, paging)
    total, page = read(offset, paging.limit)
    shown = (review.show_reference, review.include_reference)
    items = listed_items(tasks, project_id, page, *shown, reasons, image_state, annotation_type)
    fill_marks(marked, project_id, annotation_type, items)
    order = OrderOut(ready=kept is not None, model=number) if useful else None
    return ImageListOut(total=total, offset=offset, limit=paging.limit, items=items, order=order)


@router.delete("/projects/{project_id}/images")
def remove_images(project_id: str, body: ImageIds, images: ImagesDep, purge: bool = False) -> RemovedOut:
    """Remove images from a project for good: their labels go; the stored file stays unless ``purge``.

    The Trash (``images_trash_api.py``) is the way to remove images that can be restored.

    Args:
        project_id: the project id.
        body: the ids; unknown ids are ignored while at least one is in the project.
        images: the image store.
        purge: also delete the original, the masks, the thumbnail and the embeddings that no other project
            lists.

    Returns:
        The ids that were removed; 404 ``image_not_found`` when none of the ids is in the project.
    """
    removed = images.remove(project_id, body.ids, free=purge)
    if body.ids and not removed:
        raise ImageNotFound(body.ids[0])
    return RemovedOut(removed=removed)


@router.get("/images/{image_id}/thumb")
@router.head("/images/{image_id}/thumb", include_in_schema=False)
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
@router.head("/images/{image_id}/file", include_in_schema=False)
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


@router.get("/images/{image_id}/view")
@router.head("/images/{image_id}/view", include_in_schema=False)
def get_view(image_id: str, request: Request, images: ImagesDep) -> Response:
    """Send an image as a browser can show it: the original, or a PNG of a wide, TIFF or transparent one.

    Args:
        image_id: the image id.
        request: the request.
        images: the image store.

    Returns:
        The original file (as ``/file``), or a PNG upright and scaled to 8 bits by the range of its pixels
        (the rule of the thumbnail and the models) with transparent pixels on ``display.BACKGROUND``;
        cacheable forever; 404 for an id no project has.
    """
    record, path = images.original_of(image_id)
    if not needs_conversion(path):
        return file_response(request, str(path), content_type_of(record.extension), record.id)
    etag = f"{record.id}-view"
    body = None if is_fresh(request, etag) else displayable_png(path)
    return file_response(request, str(path), "image/png", etag, body)


@router.get("/images/{image_id}/screen")
@router.head("/images/{image_id}/screen", include_in_schema=False)
def get_screen(image_id: str, request: Request, images: ImagesDep) -> Response:
    """Send an image at the size of a screen, so the lightbox does not get a very large picture whole.

    Args:
        image_id: the image id.
        request: the request.
        images: the image store.

    Returns:
        What ``/view`` sends for a picture not bigger than ``SCREEN_SIZE`` px; for a bigger one a JPEG of that
        size (upright, 8 bits, transparent pixels on ``display.BACKGROUND``), made once and kept in the cache;
        cacheable forever; 404 for an id no project has.
    """
    record, _ = images.original_of(image_id)
    if max(record.width, record.height) <= SCREEN_SIZE:
        return get_view(image_id, request, images)
    etag = f"{record.id}-{SCREEN_SIZE}"
    if is_fresh(request, etag):
        return file_response(request, "", "image/jpeg", etag)
    return file_response(request, str(images.screen_of(image_id)), "image/jpeg", etag)
