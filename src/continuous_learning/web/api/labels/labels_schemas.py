"""The request and answer models of the labels: a label, a batch, a review and the summaries."""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, model_validator

from continuous_learning.labeling.boxes.boxes import FLAGS, TRACK_MAX
from continuous_learning.labeling.classes.reserve import SHARE_MAX, SHARE_MIN
from continuous_learning.labeling.shapes.geometry import POINTS_MAX
from continuous_learning.labeling.shapes.mask_pixels import MASK_BYTES_MAX
from continuous_learning.labeling.shapes.shapes import HOLES_MAX
from continuous_learning.web.api.schemas import Strict

BULK_MAX = 10_000

BOXES_MAX = 2_000  # boxes of one image in one request
CLASSES_MAX = 1_000  # classes of one image in one request

SHAPES_MAX = 2_000  # polygons and masks of one image in one request

PNG_TEXT_MAX = (MASK_BYTES_MAX * 4) // 3 + 4  # base64 of the largest PNG of a mask

PNG_TOTAL_TEXT_MAX = 4 * PNG_TEXT_MAX  # the PNGs of one request together, checked before any is decoded

Coordinate = Annotated[float, Field(allow_inf_nan=False)]

SHAPED_KINDS = ("box", "mask", "region")  # the rejected suggestions that have a box around them
NONE_KIND = "none"  # the kind of a rejected "none of these" (several classes per image)


def check_png_total(items: list[Any]) -> None:
    """Refuse a request whose PNGs are larger together than ``PNG_TOTAL_TEXT_MAX``, before one is decoded.

    Args:
        items: the items of the request, each with a ``png`` (base64 text, or None).

    Raises:
        ValueError: (422 ``invalid_request``) if the PNGs are too large together.
    """
    if sum(len(item.png or "") for item in items) > PNG_TOTAL_TEXT_MAX:
        raise ValueError(f"the PNGs of one request may have at most {PNG_TOTAL_TEXT_MAX} characters together")


class ClassLabelOut(BaseModel):
    """The class of a whole image, with its provenance.

    ``from`` (only for a label made from a suggestion) is the suggestion the person saw: model, run, level and
    class.
    """

    class_id: str
    source: str
    at: str
    via: str | None
    origin: dict[str, Any] | None = Field(default=None, serialization_alias="from")


class RejectionOut(BaseModel):
    """A class a person rejected as the suggestion of an image (``forgotten_at`` once they took it back).

    In a type of boxes each rejected box is one item, with its relative ``bbox``; in segmentation each
    rejected mask or region is one item (``kind`` ``mask`` or ``region``) with the ``bbox`` around its pixels.
    A rejected "none of these" (several classes per image) is ``kind`` ``none``: it rejects no class, and its
    ``class_id`` is only the most probable class the model did not offer.
    """

    class_id: str
    kind: str = "class"
    model: int | None = None
    at: str | None = None
    forgotten_at: str | None = None
    bbox: list[float] | None = None


class LabelOut(BaseModel):
    """The label of one image in an annotation type; ``rev`` (of that type) goes with the next write.

    ``rejected`` lists the classes a person rejected as its suggestion, oldest first (a forgotten one has
    ``forgotten_at``); the next suggestion skips the others. In a type of boxes it lists the rejected boxes.
    ``status`` is the state of the image in a type of boxes or shapes (``labeling/boxes/status.py``); null
    in the other types.
    """

    image_id: str
    type: str
    rev: int
    state: str
    class_id: str | None
    source: str | None
    image_classes: list[ClassLabelOut]
    objects: list[dict[str, Any]]
    suggestions: list[dict[str, Any]]
    updated: dict[str, Any] | None
    has_reference: bool = False
    complete: bool = False
    absent: list[str] = []
    status: str | None = None
    history: list[dict[str, Any]] = []
    rejected: list[RejectionOut] = []


class LabelSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}``.

    ``source`` is ``human`` (default) or ``corrected``: the person changed the class a model suggested.
    ``via`` says how the person picked it on the Label screen (``click`` or ``key``); it is kept in
    ``updated.via`` so a change can be traced.
    """

    class_id: str
    rev: int = Field(ge=0)
    source: Literal["human", "corrected"] = "human"
    via: Literal["click", "key"] | None = None


class ClassesSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}/classes``.

    Every class of the image in a project with several classes per image; an empty list is "none of these".
    """

    classes: list[str] = Field(max_length=CLASSES_MAX)
    rev: int = Field(ge=0)
    via: Literal["click", "key"] | None = None


class ObjectIn(Strict):
    """What a box, a polygon and a mask sent to the label routes share: no ``id`` for a new one."""

    id: str | None = Field(default=None, min_length=1, max_length=32)
    class_id: str
    source: Literal["human", "corrected", "confirmed", "accepted_batch"] = "human"
    occluded: bool | None = None
    truncated: bool | None = None
    difficult: bool | None = None

    def flag_names(self) -> frozenset[str] | None:
        """Name the flags that are on.

        Returns:
            The flags that are true, or None when the client sent none (the stored ones stay).
        """
        sent = {name: getattr(self, name) for name in FLAGS}
        if all(value is None for value in sent.values()):
            return None
        return frozenset(name for name, value in sent.items() if value)


class BoxIn(ObjectIn):
    """A box of ``PUT .../labels/{image_id}/boxes``.

    ``track`` is the track of the box on a frame of a video (0 for none); ``interpolated: false`` confirms an
    interpolated box as it is. Either left out keeps what the stored box has.
    """

    bbox: list[Coordinate] = Field(min_length=4, max_length=4)
    track: int | None = Field(default=None, ge=0, le=TRACK_MAX)
    interpolated: bool | None = None


class BoxesSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}/boxes``."""

    rev: int = Field(ge=0)
    boxes: list[BoxIn] = Field(max_length=BOXES_MAX)
    complete: bool = False
    absent: list[str] = Field(default_factory=list, max_length=BOXES_MAX)


class ShapeIn(ObjectIn):
    """A polygon or mask of ``PUT .../labels/{image_id}/shapes``.

    A polygon has ``points`` (and ``holes``), relative to the image. A mask has its pixels as ``rle`` (the
    uncompressed run-length of COCO, ``{"size": [height, width], "counts": [...]}``) or ``png`` (a PNG of the
    size of the image in base64); a mask with an ``id`` and neither keeps its stored pixels. ``track`` and
    ``interpolated`` work as for a box (``BoxIn``): ``interpolated: false`` confirms a held object as it is.
    """

    kind: Literal["polygon", "mask"]
    points: list[list[Coordinate]] | None = Field(default=None, max_length=POINTS_MAX)
    holes: list[list[list[Coordinate]]] = Field(default_factory=list, max_length=HOLES_MAX)
    rle: dict[str, Any] | None = None
    png: str | None = Field(default=None, max_length=PNG_TEXT_MAX)
    track: int | None = Field(default=None, ge=0, le=TRACK_MAX)
    interpolated: bool | None = None


class ShapesSet(Strict):
    """Body of ``PUT /api/projects/{id}/types/{annotation_type}/labels/{image_id}/shapes``."""

    rev: int = Field(ge=0)
    shapes: list[ShapeIn] = Field(max_length=SHAPES_MAX)
    complete: bool = False
    absent: list[str] = Field(default_factory=list, max_length=SHAPES_MAX)

    @model_validator(mode="after")
    def png_total(self) -> "ShapesSet":
        """Check the size of the PNGs together.

        Returns:
            The body.
        """
        check_png_total(self.shapes)
        return self


class RegionsOut(BaseModel):
    """The regions of an image: for each class with a pixel, the share of the image it covers (0 to 1)."""

    image_id: str
    regions: dict[str, float]


class BulkSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/bulk``."""

    image_ids: list[str] = Field(max_length=BULK_MAX)
    class_id: str


class BulkFailureOut(BaseModel):
    """An image of a bulk label that could not be written."""

    image_id: str
    code: str
    params: dict[str, Any]


class BulkOut(BaseModel):
    """Answer of the bulk label: what was written and what failed."""

    updated: list[str]
    failed: list[BulkFailureOut]


class PromoteOut(BulkOut):
    """Answer of the promotion of references: what moved, what failed and how many boxes became examples."""

    boxes: int


class PromoteSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/promote``."""

    image_ids: list[str] = Field(max_length=BULK_MAX)


class MoveSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/move``: images and both classes."""

    image_ids: list[str] = Field(max_length=BULK_MAX)
    from_class_id: str
    class_id: str


class MoveOut(BulkOut):
    """Answer of the move of a class: the images that changed, those that failed and the objects moved."""

    objects: int


class ReserveSet(Strict):
    """Body of ``POST /api/projects/{id}/types/{annotation_type}/labels/reserve``: the images, or a share."""

    image_ids: list[str] | None = Field(default=None, max_length=BULK_MAX)
    percent: int | None = Field(default=None, ge=SHARE_MIN, le=SHARE_MAX)


class ReservePreviewOut(BaseModel):
    """What keeping a share to measure would do, before anything is kept.

    ``per_class``: the images the share would keep of each class (only the classes that give some);
    ``kept``: the images each class of the type would then have kept to measure (those kept already and the
    new ones); ``floor``: the images kept to measure a class needs for its measure to be shown (null for a
    type whose measure counts something else, such as boxes or the Normal and defect sides).
    """

    percent: int
    images: int
    per_class: dict[str, int]
    kept: dict[str, int]
    floor: int | None


class ReferenceOut(BaseModel):
    """The reference labels of a project: the evaluation set, what left it and how a person agrees with it.

    ``floor`` is the least reference images a class needs before the measure shows a number for it.
    ``same_video`` counts the reference images in a segment of a video cut into segments (too few videos to
    keep each one whole): the examples may come from the same video, so a measure on them can be optimistic.
    """

    total: int
    per_class: dict[str, int]
    seen: int
    paired: int
    agree: int
    floor: int
    same_video: int = 0


class ReviewOut(BaseModel):
    """The images of a scope to label, to review and labelled (they add up to ``total``), per level.

    Counts are of images; a suggestion is never counted as a label. ``held_back`` is the number of images with
    a suggestion that the reference rule keeps out of the review (always counted, so the screen can offer to
    include them); ``batch_accepted`` the labelled images accepted in a batch (they do not teach); ``check``
    the images to review that a person marked as having no object (a part of ``to_review``); ``unseen`` the
    images to label where a person rejected no suggestion (a part of ``to_label``): the ones a version can
    still suggest for.
    ``model`` is the version the suggestions on the images come from (the current one, else the newest), or
    None before the first: a screen that sees it change offers to show the new suggestions. ``orphaned`` is
    True when images wait for review but that version no longer exists (or there is none): the Label screen
    then offers to clear them (``POST .../suggestions/clear``).
    """

    total: int
    to_label: int
    to_review: int
    labeled: int
    likely: int
    uncertain: int
    dont_know: int
    held_back: int
    batch_accepted: int = 0
    kept: int = 0
    check: int = 0
    unseen: int = 0
    model: int | None = None
    orphaned: bool = False


class StatusOut(BaseModel):
    """The images of the scope in the states of boxes.

    With ``suggestions.to_review`` the four counts add up to the images of the scope.
    """

    to_label: int
    in_progress: int
    complete: int
    no_object: int
    kept: int = 0


class ScopeOut(BaseModel):
    """The images of a task or of a job: how many, how many labelled, per class and kept to measure.

    ``references`` counts the images of the evaluation set: they measure the model and are not work to be
    done, so a progress bar counts ``labeled`` against ``total_images - references``.
    """

    total_images: int
    labeled: int
    per_class: dict[str, int]
    references: int


class SummaryOut(BaseModel):
    """Answer of ``GET /api/projects/{id}/types/{annotation_type}/labels/summary``.

    ``suggestions`` and ``scope`` are counted in the scope of the request (``scope`` only for a task or a
    job); the other counts are of the whole project.
    """

    type: str
    total_images: int
    labeled: int
    unlabeled: int
    per_class: dict[str, int]
    reference: ReferenceOut
    damaged: list[str]
    boxes_per_class: dict[str, int] = {}
    complete: int = 0
    teaching_per_class: dict[str, int] = {}
    suggestions: ReviewOut | None = None
    status: StatusOut | None = None
    scope: ScopeOut | None = None
