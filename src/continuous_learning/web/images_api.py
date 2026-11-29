"""Routes of the images: import, list, remove and serve the files. Routers only validate and call the domain.

An import is a job of the queue: the route validates, spools the uploaded files, queues the job and answers
202 with it; the interface polls ``/api/jobs/{id}``. The files are served by image id, and only ids that a
project has: an id nobody lists is a 404, so the store is never browsable.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from continuous_learning.images import ImageRecord, Images, check_folder
from continuous_learning.jobs import ensure_no_import, submit_import_folder, submit_import_uploads
from continuous_learning.label_index import LabelEntry
from continuous_learning.projects import CLASSIFICATION
from continuous_learning.system_folders import ensure_confirmed
from continuous_learning.thumbnails import THUMB_SIZE, content_type_of
from continuous_learning.web.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.labels_api import LabelsDep
from continuous_learning.web.projects_api import ProjectsDep, Strict

router = APIRouter(prefix="/api")

PAGE_DEFAULT = 200
PAGE_MAX = 500
REMOVE_MAX = 10_000
CACHE_FOREVER = "public, max-age=31536000, immutable"  # the id is the hash of the bytes: it never changes
NOT_MODIFIED = 304
ACCEPTED = 202


class ImageLabelOut(BaseModel):
    """The class of an image in an annotation type, in a list (the whole label: ``GET .../labels/{id}``)."""

    class_id: str
    source: str
    rev: int


class ImageOut(BaseModel):
    """An image of a project; ``label`` is null while it has no class."""

    id: str
    name: str
    aliases: list[str]
    width: int
    height: int
    bytes: int
    added: str
    group: str
    label: ImageLabelOut | None = None


class ImageListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/images``: one page and the total."""

    total: int
    offset: int
    limit: int
    items: list[ImageOut]


class RemovedOut(BaseModel):
    """Answer of ``DELETE /api/projects/{id}/images``."""

    removed: list[str]


class FolderImport(Strict):
    """Body of ``POST /api/projects/{id}/images/import-folder``."""

    path: str = Field(min_length=1)
    detect_masks: bool = True
    confirmed: bool = False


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


def image_out(record: ImageRecord, entry: LabelEntry | None = None) -> ImageOut:
    """Turn an image of the domain into its JSON shape.

    Args:
        record: the image.
        entry: its entry in the label index, or None.

    Returns:
        The response model.
    """
    label = None
    if entry is not None and entry.class_id is not None and entry.source is not None:
        label = ImageLabelOut(class_id=entry.class_id, source=entry.source, rev=entry.rev)
    return ImageOut(
        id=record.id,
        name=record.name,
        aliases=list(record.aliases),
        width=record.width,
        height=record.height,
        bytes=record.bytes,
        added=record.added,
        group=record.group,
        label=label,
    )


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


@router.post("/projects/{project_id}/images/import-folder", status_code=ACCEPTED)
def import_folder(
    project_id: str, body: FolderImport, projects: ProjectsDep, images: ImagesDep, scheduler: SchedulerDep
) -> JobOut:
    """Queue the import of every image of a folder of this computer, subfolders included.

    Args:
        project_id: the project id.
        body: the path of the folder and ``detect_masks`` (default true: segmentation masks next to their
            images are kept with the images instead of being imported as images) and ``confirmed`` (True after
            the person was warned that the folder is a system folder or the root of a drive).
        projects: the project store.
        images: the image store.
        scheduler: the job queue.

    Returns:
        The queued ``import_images`` job (202); its result has the counts and the refused files.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
        FolderIsSystem: (409) for a system folder that was not confirmed.
        FolderIsDriveRoot: (409) for the root of a drive that was not confirmed.
    """
    projects.get(project_id)
    folder = check_folder(body.path)
    ensure_confirmed(str(folder), body.confirmed)
    return job_out(submit_import_folder(scheduler, images, project_id, folder, body.detect_masks))


@router.post("/projects/{project_id}/images/upload", status_code=ACCEPTED)
def upload_images(
    project_id: str,
    images: ImagesDep,
    scheduler: SchedulerDep,
    files: Annotated[list[UploadFile], File()],
    detect_masks: Annotated[bool, Form()] = True,
    paths: Annotated[list[str] | None, Form()] = None,
) -> JobOut:
    """Queue the import of images sent by the browser (``multipart/form-data``, one ``files`` part each).

    The files are copied to a temporary folder before the answer, because the request body ends with it; the
    job imports them and removes the folder.

    Args:
        project_id: the project id.
        images: the image store.
        scheduler: the job queue.
        files: the uploaded files.
        detect_masks: as for a folder; a mask is only paired with an image of the same request.
        paths: one ``paths`` part per file, in the same order: its relative path in the chosen or dropped
            folder. Masks are paired by it, as in a folder (``masks/a.png`` with ``images/a.jpg``).

    Returns:
        The queued ``import_images`` job (202), as for a folder.

    Raises:
        ImportInProgress: (409) if the project already has an import queued or running.
    """
    ensure_no_import(scheduler, images, project_id)  # before copying the files
    uploads = [(item.filename or "", item.file) for item in files]
    spooled = images.spool_uploads(project_id, uploads, paths or [])
    return job_out(submit_import_uploads(scheduler, images, project_id, spooled, detect_masks))


@router.get("/projects/{project_id}/images")
def list_images(
    project_id: str,
    labels: LabelsDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=PAGE_MAX)] = PAGE_DEFAULT,
    state: Literal["all", "unlabeled", "labeled"] = "all",
    class_id: str | None = None,
    annotation_type: Annotated[str, Query(alias="type")] = CLASSIFICATION,
) -> ImageListOut:
    """List the images of a project, a page at a time, in import order.

    The images are shared by the annotation types of the project; the filter and the label of each image are
    those of one annotation type.

    Args:
        project_id: the project id.
        labels: the label store.
        offset: how many images to skip.
        limit: the most images to return (up to 500).
        state: ``all``, ``labeled`` (has a label in the annotation type) or ``unlabeled``; the total counts
            the matching images.
        class_id: when given, only the images labelled with this class (``state`` is then ignored).
        annotation_type: the query parameter ``type``: the annotation type whose labels filter and go with
            the images (``classification`` when not given); 404 ``type_not_found`` when the project does not
            have it.

    Returns:
        The page and the total of matching images, each with its label in the annotation type (class and
        provenance) when it has one.
    """
    total, page = labels.list_images(
        project_id, state, offset, limit, class_id, annotation_type=annotation_type
    )
    items = [image_out(record, entry) for record, entry in page]
    return ImageListOut(total=total, offset=offset, limit=limit, items=items)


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
