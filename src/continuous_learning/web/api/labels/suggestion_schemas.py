"""The request and answer models of the suggestions: a suggestion, its answers and the samples of a batch."""

from typing import Annotated, Literal

from pydantic import BaseModel, Field, model_validator

from continuous_learning.labeling.boxes.batch import SAMPLE_MAX
from continuous_learning.web.api.labels.labels_schemas import PNG_TEXT_MAX, check_png_total
from continuous_learning.web.api.labels.mask_suggestions import (
    MaskSuggestionOut,
)
from continuous_learning.web.api.models.learn_schemas import NearOut, TopOut
from continuous_learning.web.api.schemas import Strict

REVIEW_OPS_MAX = 5000  # the most suggestions (boxes, masks or regions) one write of an image answers
UNDO_LIKELY_MAX = 100_000  # the most images one undo of a batch accept takes back


class BoxSuggestionOut(BaseModel):
    """One suggested box of ``GET .../suggestions/{image_id}`` (never a label until a person answers it).

    ``check`` is true for a box a version found on an image a person marked as having no object: accepting it
    takes that mark off. ``score`` is the model score (null on an image kept to measure). ``track`` is the
    track of the box on a frame of a video (``labeling/suggestion_tracks.py``), null when it has none. ``run``
    is the run that found the box (a version's or a text's): the answer to it sends it back. ``text`` is the
    text a box found from a text answers (null for a box of a version).
    """

    id: str
    class_id: str
    bbox: list[float]
    score: float | None
    level: str
    check: bool = False
    track: int | None = None
    run: str | None = None
    text: str | None = None


class SuggestionOut(BaseModel):
    """Answer of ``GET .../suggestions/{image_id}``.

    ``has_suggestion`` is false for an image with no guess or that a person already labelled. ``level`` is
    ``likely``, ``uncertain`` or ``dont_know`` (for ``dont_know`` ``class_id`` is the closest class, which the
    screen does not offer to accept). ``run`` is the run that made it: the screen sends it back with its
    answer, so an answer to a suggestion that a newer version replaced meanwhile is refused (409
    ``suggestion_changed``). ``classes``, in a project with several classes per image, lists every class whose
    score reaches its threshold (empty: "none of these"); null otherwise. ``rejected_none`` says that it
    offers a class because a person rejected "none of these" on the image (the rejection still stands).
    ``score`` is the model score a screen shows beside the level, never a probability: the score of the
    first class, or in the anomaly type how different from Normal the image is, with ``threshold`` the
    threshold of the version on that scale (null without one). Every score is null on an image kept to
    measure, even when ``include_reference`` gives its suggestion.
    """

    image_id: str
    has_suggestion: bool
    model: int | None
    class_id: str | None
    level: str | None
    top: list[TopOut]
    near: list[NearOut]
    rev: int
    run: str | None = None
    rejected: list[str] = []
    boxes: list[BoxSuggestionOut] = []
    rejected_boxes: int = 0
    masks: list[MaskSuggestionOut] = []
    rejected_masks: int = 0
    provides_scores: bool | None = None
    classes: list[TopOut] | None = None
    rejected_none: bool = False
    score: float | None = None
    threshold: float | None = None


class AcceptSet(Strict):
    """The revision of the label the client saw."""

    rev: int


class UndoIn(AcceptSet):
    """Body of ``POST .../suggestions/{image_id}/undo``: the revision the client saw and the answer to undo.

    ``answer`` counts for a class of the whole image only; without it, the last write of the image is undone.
    """

    answer: Literal["accept", "correct", "reject"] | None = None


class AcceptIn(AcceptSet):
    """Body of ``POST .../suggestions/{image_id}/accept``: the revision and the run of the suggestion seen."""

    run: str | None = Field(default=None, min_length=1, max_length=64)


class ForgetIn(Strict):
    """Body of ``POST .../suggestions/{image_id}/forget``: the revision, the class and ``restore`` (Undo).

    A null ``class_id`` forgets a rejected "none of these" (several classes per image).
    """

    rev: int = Field(ge=0)
    class_id: str | None = Field(default=None, min_length=1, max_length=32)
    restore: bool = False


class ReviewOpIn(Strict):
    """One answer of ``POST .../suggestions/{image_id}/review``: ``class_id`` for ``correct``.

    With several classes per image, ``reject`` with ``class_id`` rejects only that class of the suggested set
    (the suggestion stays, without it).

    ``bbox`` (boxes only, relative ``[x, y, w, h]``) is the box after the person moved or resized the
    suggestion: the answer is then ``corrected``. ``png`` (segmentation only, with ``correct``) is the
    pixels after the person edited the suggestion: a PNG of the size of the image in base64. ``run`` is the
    run of the suggestion answered, when the suggestions of the image come from several runs (boxes from a
    version and from a text); it counts instead of the ``run`` of the request.
    """

    id: str = Field(min_length=1, max_length=32)
    action: Literal["accept", "correct", "reject"]
    class_id: str | None = None
    bbox: list[Annotated[float, Field(allow_inf_nan=False)]] | None = Field(
        default=None, min_length=4, max_length=4
    )
    png: str | None = Field(default=None, max_length=PNG_TEXT_MAX)
    run: str | None = Field(default=None, min_length=1, max_length=64)


class BoxLikelyOut(BaseModel):
    """Whether the version that suggests can call a box Likely, and what is missing when it cannot.

    ``status`` is the one of its calibration (``calibrated``, ``too_few_examples`` or ``unreachable``), or
    ``from_text`` when every suggestion of the scope was found from a text (always Uncertain, no version);
    ``more_images`` is about how many more checked images would let it calibrate if its boxes stay as they
    are (``ml/detection/box_levels.missing_images``), null when no such number can be given;
    ``wrong_too_often`` is true when no such number exists because even its best boxes are wrong too often;
    ``images_left`` is how many images of the project were still to label when the version was made (null on
    an older version), so the screen can tell when that number is more than the project holds.
    """

    status: str
    more_images: int | None = None
    images_left: int | None = None
    wrong_too_often: bool = False


class BoxAboveOut(BaseModel):
    """What "Accept all above" a score would accept in a scope: the suggestions and their images."""

    boxes: int
    images: int


class BoxSummaryOut(BaseModel):
    """Answer of ``GET .../suggestions/summary``: the suggested boxes, masks or regions of a scope.

    ``boxes`` and ``images`` count per level (``likely`` and ``uncertain``; for segmentation ``boxes`` counts
    masks and regions); ``thresholds`` are the cutoffs of the slider of the Label screen, ascending
    from 0 and placed by rank of the scores of the scope; ``likely`` is the calibration of the version that
    suggests (null without one); ``provides_scores`` (segmentation only) says whether that version gives
    real scores, so the cutoffs mean something (null when it cannot be told). ``likely_from`` is the score
    from which that version calls a suggestion Likely (null while it cannot call any). ``above`` counts the
    suggestions with a score of at least the ``above`` asked (null when none was asked). Never labels.
    """

    model: int | None
    boxes: dict[str, int]
    images: dict[str, int]
    thresholds: list[float]
    likely: BoxLikelyOut | None = None
    provides_scores: bool | None = None
    likely_from: float | None = None
    above: BoxAboveOut | None = None


class BoxSampleItem(BaseModel):
    """One box of a sample: where it is (image and suggestion) and what it says."""

    image_id: str
    id: str
    class_id: str
    bbox: list[float]
    level: str
    run: str | None = None


class BoxSampleOut(BaseModel):
    """Answer of ``GET .../suggestions/sample``: ``boxes`` in the order drawn.

    ``runs`` names the runs the suggestions of the level come from in the whole scope: the batch accept sends
    them back, so it is refused when a newer version replaced the suggestions after the draw.
    """

    level: str
    seed: int
    boxes: list[BoxSampleItem]
    runs: list[str] = Field(default_factory=list)


class MaskSampleItem(BaseModel):
    """One mask or region of a sample: where it is (image and suggestion) and what it says."""

    image_id: str
    id: str
    kind: str
    class_id: str
    bbox: list[float]
    level: str
    run: str | None = None


class MaskSampleOut(BaseModel):
    """Answer of ``GET .../suggestions/sample`` for the segmentation type: ``masks`` in the order drawn.

    ``runs`` names the runs the suggestions of the level come from in the whole scope (as for boxes).
    """

    level: str
    seed: int
    masks: list[MaskSampleItem]
    runs: list[str] = Field(default_factory=list)


class BoxBoundOut(BaseModel):
    """Answer of ``GET .../suggestions/bound``: ``k`` of "up to about 1 in k may still be wrong".

    With the size of the batch (``total``), ``unchecked`` counts the suggestions accepted without a check and
    ``most`` how many of them may still be wrong; ``k`` is null when nothing is left unchecked.
    """

    checked: int
    wrong: int
    k: int | None
    total: int | None = None
    unchecked: int | None = None
    most: int | None = None


class CheckedIn(Strict):
    """One suggestion a person marked right in the sample of a batch accept: its image, its id and its run."""

    image_id: str = Field(min_length=1, max_length=64)
    id: str = Field(min_length=1, max_length=64)
    run: str | None = Field(default=None, min_length=1, max_length=64)


class AcceptLikelyIn(Strict):
    """Body of ``POST .../suggestions/accept-likely``: the scope, the opt-in to teach, the sample answers.

    ``leave_out`` lists the images whose suggestion the person marked wrong in the sample; ``checked`` the
    suggestions marked right in it, written as ``confirmed`` (they teach) and not as batch-accepted.
    ``runs`` are the runs of the sample (``runs`` of the sample answer): when given, the accept is refused if
    the Likely suggestions of the scope now come from other runs. ``min_score`` (boxes, masks and regions)
    accepts every suggestion with a score of at least it instead of the Likely ones, Uncertain ones too; it
    goes without a sample, so without ``checked``, ``runs`` and ``use_as_example``.
    """

    task: int | None = Field(default=None, ge=1)
    job: int | None = Field(default=None, ge=1)
    use_as_example: bool = False
    leave_out: list[Annotated[str, Field(min_length=1, max_length=64)]] = Field(
        default_factory=list, max_length=SAMPLE_MAX
    )
    checked: list[CheckedIn] = Field(default_factory=list, max_length=SAMPLE_MAX)
    runs: list[Annotated[str, Field(min_length=1, max_length=64)]] | None = Field(
        default=None, max_length=SAMPLE_MAX
    )
    min_score: float | None = Field(default=None, ge=0.0, le=1.0, allow_inf_nan=False)


class WrittenIn(Strict):
    """One image a batch accept wrote: its id and the revision the batch left."""

    image_id: str = Field(min_length=1, max_length=64)
    rev: int = Field(ge=0)


class UndoLikelyIn(Strict):
    """Body of ``POST .../suggestions/undo-likely``: the images of the batch accept to take back."""

    images: list[WrittenIn] = Field(min_length=1, max_length=UNDO_LIKELY_MAX)


class SkippedOut(BaseModel):
    """An image a batch action could not write, with the code of the reason."""

    image_id: str
    code: str


class UndoLikelyOut(BaseModel):
    """The answer of taking back a batch accept: how many images are pending review again, and the others."""

    undone: int
    skipped: list[SkippedOut]


class ReviewSet(Strict):
    """Body of ``POST .../suggestions/{image_id}/review``.

    ``batch`` is only for the batch action: ``accept`` then writes ``accepted_batch``; with
    ``use_as_example`` (boxes, with ``batch``) the box also teaches. ``run`` is the run of
    the suggestion the screen showed (``GET .../suggestions/{image_id}``); a body without it is not checked.
    """

    rev: int = Field(ge=0)
    ops: list[ReviewOpIn] = Field(min_length=1, max_length=REVIEW_OPS_MAX)
    batch: bool = False
    use_as_example: bool = False
    run: str | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def png_total(self) -> "ReviewSet":
        """Check the size of the PNGs together.

        Returns:
            The body.
        """
        check_png_total(self.ops)
        return self


class ClearOut(BaseModel):
    """The answer of clearing the suggestions whose version no longer exists."""

    cleared: int
