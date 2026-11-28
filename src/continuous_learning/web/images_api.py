"""Routes of the images: import, list, remove and serve the files. Routers only validate and call the domain.

The import runs inside the request for now (the job queue wraps ``Images.ingest`` later). The files are served
by image id, and only ids that a project has: an id nobody lists is a 404, so the store is never browsable.
"""

from typing import Annotated, Literal

from fastapi import APIRouter, Depends, File, Query, Request, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from continuous_learning.images import ImageRecord, Images, ImportReport, check_folder, collect
from continuous_learning.thumbnails import THUMB_SIZE, content_type_of
from continuous_learning.web.projects_api import ProjectsDep, Strict

router = APIRouter(prefix="/api")

PAGE_DEFAULT = 200
PAGE_MAX = 500
REMOVE_MAX = 10_000
CACHE_FOREVER = "public, max-age=31536000, immutable"  # the id is the hash of the bytes: it never changes
NOT_MODIFIED = 304


class ImageOut(BaseModel):
    """An image of a project."""

    id: str
    name: str
    aliases: list[str]
    width: int
    height: int
    bytes: int
    added: str
    group: str


class ImageListOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/images``: one page and the total."""

    total: int
    offset: int
    limit: int
    items: list[ImageOut]


class AddedOut(BaseModel):
    """An image new to the project."""

    id: str
    name: str


class DuplicateOut(BaseModel):
    """A file whose bytes the project already had."""

    id: str
    name: str
    alias: bool


class RefusedOut(BaseModel):
    """A file that was not imported, with the code of the reason (text: ``error.<code>``)."""

    name: str
    code: str
    params: dict[str, str | int]


class CountsOut(BaseModel):
    """The numbers of an import report."""

    added: int
    duplicates: int
    refused: int
    ignored: int
    total: int


class ReportOut(BaseModel):
    """Answer of an import: what was added, repeated and refused."""

    added: list[AddedOut]
    duplicates: list[DuplicateOut]
    refused: list[RefusedOut]
    ignored: int
    cancelled: bool
    counts: CountsOut


class RemovedOut(BaseModel):
    """Answer of ``DELETE /api/projects/{id}/images``."""

    removed: list[str]


class FolderImport(Strict):
    """Body of ``POST /api/projects/{id}/images/import-folder``."""

    path: str = Field(min_length=1)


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


def image_out(record: ImageRecord) -> ImageOut:
    """Turn an image of the domain into its JSON shape.

    Args:
        record: the image.

    Returns:
        The response model.
    """
    return ImageOut(
        id=record.id,
        name=record.name,
        aliases=list(record.aliases),
        width=record.width,
        height=record.height,
        bytes=record.bytes,
        added=record.added,
        group=record.group,
    )


def report_out(report: ImportReport) -> ReportOut:
    """Turn an import report into its JSON shape, with the counts.

    Args:
        report: the report.

    Returns:
        The response model.
    """
    counts = CountsOut(
        added=len(report.added),
        duplicates=len(report.duplicates),
        refused=len(report.refused),
        ignored=report.ignored,
        total=len(report.added) + len(report.duplicates) + len(report.refused),
    )
    return ReportOut(
        added=[AddedOut(id=item.id, name=item.name) for item in report.added],
        duplicates=[DuplicateOut(id=item.id, name=item.name, alias=item.alias) for item in report.duplicates],
        refused=[RefusedOut(name=item.name, code=item.code, params=item.params) for item in report.refused],
        ignored=report.ignored,
        cancelled=report.cancelled,
        counts=counts,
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


@router.post("/projects/{project_id}/images/import-folder")
def import_folder(project_id: str, body: FolderImport, projects: ProjectsDep, images: ImagesDep) -> ReportOut:
    """Import every image of a folder of this computer, subfolders included.

    Args:
        project_id: the project id.
        body: the path of the folder.
        projects: the project store.
        images: the image store.

    Returns:
        The report: added, duplicates (aliases), refused with a reason, and the counts.
    """
    projects.get(project_id)
    found = collect([check_folder(body.path)])
    return report_out(images.ingest(project_id, found.candidates, ignored=found.ignored))


@router.post("/projects/{project_id}/images/upload")
def upload_images(
    project_id: str, images: ImagesDep, files: Annotated[list[UploadFile], File()]
) -> ReportOut:
    """Import images sent by the browser (``multipart/form-data``, one ``files`` part per image).

    Args:
        project_id: the project id.
        images: the image store.
        files: the uploaded files.

    Returns:
        The report, as for a folder.
    """
    uploads = [(item.filename or "", item.file) for item in files]
    return report_out(images.ingest_uploads(project_id, uploads))


@router.get("/projects/{project_id}/images")
def list_images(
    project_id: str,
    images: ImagesDep,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=PAGE_MAX)] = PAGE_DEFAULT,
    state: Literal["all", "unlabeled"] = "all",
) -> ImageListOut:
    """List the images of a project, a page at a time, in import order.

    Args:
        project_id: the project id.
        images: the image store.
        offset: how many images to skip.
        limit: the most images to return (up to 500).
        state: ``all``, or ``unlabeled``; until the label store exists every image is unlabeled.

    Returns:
        The page and the total.
    """
    total, page = images.page(project_id, offset, limit)
    return ImageListOut(total=total, offset=offset, limit=limit, items=[image_out(item) for item in page])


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
