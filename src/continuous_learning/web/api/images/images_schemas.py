"""The request and answer models of the images, and the limits of their lists."""

from typing import Literal

from pydantic import BaseModel, Field

from continuous_learning.projects.image_records import IMAGE_ACTIVE
from continuous_learning.web.api.schemas import Strict
from continuous_learning.web.api.typed_path import TypedPath

LevelName = Literal["likely", "uncertain", "dont_know"]

StatusName = Literal["to_label", "in_progress", "complete", "no_object"]

ReasonName = Literal["unsure", "looks_new", "variety"]

PAGE_DEFAULT = 200

PAGE_MAX = 500

IDS_MAX = 500  # the most image ids the ``ids`` filter takes

IDS_QUERY_MAX = 20000  # the longest ``ids`` text (500 ids with room to spare)

NAME_QUERY_MAX = 200  # the longest text of the file name filter
REGION_ID_MAX = 40  # the longest id of the ``region`` filter
VIDEO_ID_MAX = 64  # the longest id of the ``video`` filter

REMOVE_MAX = 10_000

CACHE_FOREVER = "public, max-age=31536000, immutable"  # the id is the hash of the bytes: it never changes

NOT_MODIFIED = 304


class ImageLabelOut(BaseModel):
    """The class of an image in an annotation type, in a list (the whole label: ``GET .../labels/{id}``).

    ``classes`` lists every class of the image, ``class_id`` first (several in a project with several classes
    per image; there an image marked "none of these" has no ``label`` and ``complete`` true).
    """

    class_id: str
    source: str
    rev: int
    classes: list[str] = []


class ImageReferenceOut(BaseModel):
    """The reference label of an image: it has one; ``class_id`` only when the request asked to see it.

    ``classes`` (shown with ``class_id``) holds the classes of the reference: every class of the image in a
    project with several classes per image (``class_id`` is then ``boxes``), the classes of the objects for
    boxes, polygons and masks.
    """

    class_id: str | None
    seen: bool
    classes: list[str] = []


class ImageSuggestionOut(BaseModel):
    """What a model suggests for an image nobody labelled: the class and the level (never a percentage)."""

    class_id: str | None
    level: str | None
    rejected: list[str] = []


class FlagOut(BaseModel):
    """The flag of an image: its note ("" when none) and when it was flagged."""

    note: str
    at: str


class ImageVideoOut(BaseModel):
    """Where a frame taken from a video comes from.

    ``id`` is the id of the video, ``frame`` the number of the frame (from 0), ``time`` its time in seconds.
    """

    id: str
    frame: int
    time: float


class ImageOut(BaseModel):
    """An image of a project.

    ``label`` is null while it has no class, ``reference`` while it has no reference label and ``suggestion``
    while no model guessed for it, a person already labelled it, or it has a reference nobody has seen. Of an
    image whose reference nobody has seen a list never gives the class or the level of the suggestion: with
    ``include_reference`` it gives an empty ``suggestion`` (no class, no level) to say that there is one.
    ``group`` is the import batch, named by its folder, never by its path (a path says where the person keeps
    files). ``folder`` is the folder the file came from (empty for a loose upload), to tell apart equal names.
    ``tags`` are the image tags (``data/media/tags.py``), sorted without regard to case.
    ``flag`` is null while the image is not flagged and ``checked_at`` while its label in the annotation type
    of the list is not checked (``data/media/image_marks.py``).
    ``video`` is null unless the image is a frame taken from a video.
    ``held`` counts the objects of ``boxes`` nobody confirmed (a model made them, or a track filled or
    followed them).
    ``status`` is the state of the image in a type of boxes or shapes (``labeling/boxes/status.py``):
    ``to_label``, ``in_progress``, ``complete`` or ``no_object``; null in the other types.
    """

    id: str
    name: str
    image_state: str = IMAGE_ACTIVE
    aliases: list[str]
    width: int
    height: int
    bytes: int
    added: str
    group: str
    folder: str = ""
    task: int | None = None
    boxes: int = 0
    held: int = 0
    masks: int = 0
    complete: bool = False
    absent: int = 0
    status: str | None = None
    label: ImageLabelOut | None = None
    reference: ImageReferenceOut | None = None
    suggestion: ImageSuggestionOut | None = None
    reason: ReasonName | None = None
    tags: list[str] = []
    flag: FlagOut | None = None
    checked_at: str | None = None
    video: ImageVideoOut | None = None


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


class VideoInfoOut(BaseModel):
    """What was read of a video: its file name, frame rate, frame count, length in seconds and size."""

    name: str
    fps: float
    frames: int
    duration: float
    width: int
    height: int


class FramePlanOut(BaseModel):
    """The choices of a plan and what they take.

    ``count`` is how many frames are taken (before the nearly equal ones are skipped, which only reading every
    frame tells), ``first`` and ``last`` their frame numbers, and ``capped`` is true when ``max_frames`` left
    frames out. ``every_seconds`` is null when ``every_frames`` rules.
    """

    every_frames: int | None
    every_seconds: float | None
    start: float
    end: float | None
    max_frames: int
    skip_similar: bool
    count: int
    first: int
    last: int
    capped: bool


class VideoThumbOut(BaseModel):
    """A small picture of a frame: its number, its time in seconds and ``image``, a ``data:`` URL (JPEG)."""

    frame: int
    time: float
    image: str


class VideoPlanOut(BaseModel):
    """Answer of ``POST /api/projects/{id}/images/import-video/plan``.

    ``thumbs`` are spread over the frames taken, and empty unless asked for.
    """

    video: VideoInfoOut
    plan: FramePlanOut
    thumbs: list[VideoThumbOut] = []


class FolderImport(Strict):
    """Body of ``POST /api/projects/{id}/images/import-folder``."""

    path: TypedPath
    detect_masks: bool = True
    confirmed: bool = False
    task_name: str | None = None
    job_size: int | None = None


class ImageIds(Strict):
    """Image ids: the body of ``DELETE .../images`` and ``POST .../images/trash`` (``ExcludeIn`` adds)."""

    ids: list[str] = Field(max_length=REMOVE_MAX)
