"""Routes of learning from examples: learn and suggest, model cards, the suggestions of an image, accept.

The routes are ``/api/projects/{id}/types/{annotation_type}/...``. A suggestion is a guess of a model kept in
the ``suggestions`` of the label of an image: it is never a label until a person accepts it (``confirmed``) or
corrects it (``corrected``). ``POST .../suggestions/{image_id}/review`` is the one write of a review for every
annotation type (accept, correct or reject, with the provenance copied from the stored suggestion) and
``POST .../suggestions/{image_id}/undo`` takes the last one back; ``.../accept`` is kept as an alias.
"""

from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
from fastapi import APIRouter, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_ml import NoAnomalyMap
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import LIGHT
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.box_accept import (
    ACCEPT_LIKELY,
    ACCEPT_LIKELY_MASKS,
    run_accept_likely,
)
from continuous_learning.labeling.boxes.box_batch import (
    SAMPLE_DEFAULT,
    SAMPLE_MAX,
    error_bound,
    sample,
    summarize,
)
from continuous_learning.labeling.boxes.box_review import standing_rejections
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    CLASSIFIER_TYPES,
    SHAPE_TYPES,
    SUGGESTION_ID,
)
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.classes.review import ACCEPT, ReviewOp, rejected_classes
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml import anomaly_learn, derived
from continuous_learning.ml.advice import finetune_advice
from continuous_learning.ml.anomaly import Threshold, map_values
from continuous_learning.ml.anomaly_learn import ANOMALY_FAMILY, MAPS_FOLDER
from continuous_learning.ml.detect import box_learn_state
from continuous_learning.ml.devices import AUTO
from continuous_learning.ml.families import families_to_reinstall
from continuous_learning.ml.finetune import open_entries
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.learn import FAMILY_ID, LearnState, learn_state, memory_family, submit_learn
from continuous_learning.ml.models import list_cards, read_card, read_support, version_dir
from continuous_learning.ml.segment import segment_learn_state
from continuous_learning.ml.segment_derived import is_stale
from continuous_learning.ml.versions import list_runs, read_current, run_of, suggesting_version
from continuous_learning.projects.project_models import ANOMALY, DETECTION
from continuous_learning.web.api.auto_learn_state import AfterLabelWrite, AutoOut, auto_out
from continuous_learning.web.api.images_api import ImagesDep
from continuous_learning.web.api.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.labels_api import PNG_TEXT_MAX, LabelOut, LabelsDep, label_out
from continuous_learning.web.api.mask_suggestions import (
    MaskSuggestionOut,
    decoded_pixels,
    live_masks,
    provides_scores_of,
    rejected_count,
    suggestion_png,
    version_gives_scores,
)
from continuous_learning.web.api.ml_api import ComponentsDep, DevicesDep, FamiliesDep
from continuous_learning.web.api.projects_api import TYPE_PATH, Strict, TasksDep

router = APIRouter(prefix="/api")
ACCEPTED = 202
BOX_OPS_MAX = 300  # the most suggested boxes one write of "Accept Likely in this image" answers

HeadName = Literal["auto", "prototype", "ridge", "knn"]


class LearnIn(Strict):
    """Body of ``POST .../learn``; everything has a default.

    ``consent`` must be true when the weights are not downloaded yet and some images must be embedded:
    the answer is then 409 ``weights_consent_required`` with the size (``mb``) and the licence to show
    first.
    ``no_orientation`` is for images that have no up (textures, parts, microscopy): the embedding of each
    image is the mean over its ``symmetries`` (4 rotations, or 8 with the mirror images); the two variants
    are cached side by side.
    ``family`` is the ``memory`` classification family (``cls-memory-dinov2`` by default,
    ``cls-memory-siglip2`` or ``cls-memory-timm``); ``variant`` is a variant of the family, which names
    its backbone (``convnext-t`` or ``efficientnet-b0``), or of the backbone; without a variant the backbone
    is the first component of the family, unless ``component`` names another one.
    ``params`` are the parameters of an anomaly family the person changed (``steps``, ``coreset_ratio``,
    ``shots``...); they are checked against its schema, and ``size`` is the ``resolution`` among them.
    """

    consent: bool = False
    family: str = FAMILY_ID
    component: str | None = None
    variant: str | None = None
    device: str = AUTO
    size: int | None = None
    params: dict[str, Any] | None = None
    head: HeadName = "auto"
    no_orientation: bool = False
    symmetries: Literal[4, 8] = 4


class LearnStateOut(BaseModel):
    """What a type can do now: whether it can learn, and how many examples came after its last model."""

    support: int
    per_class: dict[str, int]
    classes_ready: int
    can_learn: bool
    latest: int | None
    new_since_last: int
    unit: str
    min_classes: int
    reason: str | None = None
    needed: int | None = None
    detection_ready: bool = False
    advice: dict[str, Any] | None = None
    auto: AutoOut | None = None
    derived: dict[str, Any] | None = None


class ModelsOut(BaseModel):
    """Answer of ``GET .../models``: the cards, newest first, the state of the type and the current version.

    ``current`` is the number of the version a person made current, or None while none was (then the newest
    version is the one that writes the suggestions).
    """

    models: list[dict[str, Any]]
    state: LearnStateOut
    current: int | None = None


class TopOut(BaseModel):
    """One of the best classes of a suggestion."""

    class_id: str
    score: float


class NearOut(BaseModel):
    """A labelled example that looks like the image."""

    image_id: str
    class_id: str
    similarity: float


class BoxSuggestionOut(BaseModel):
    """One suggested box of ``GET .../suggestions/{image_id}`` (never a label until a person answers it).

    ``check`` is true for a box a version found on an image a person marked as having no object: accepting it
    takes that mark off.
    """

    id: str
    class_id: str
    bbox: list[float]
    score: float
    level: str
    check: bool = False


class SuggestionOut(BaseModel):
    """Answer of ``GET .../suggestions/{image_id}``.

    ``has_suggestion`` is false for an image with no guess or that a person already labelled. ``level`` is
    ``likely``, ``uncertain`` or ``dont_know`` (for ``dont_know`` ``class_id`` is the closest class, which the
    screen does not offer to accept). ``run`` is the run that made it: the screen sends it back with its
    answer, so an answer to a suggestion that a newer version replaced meanwhile is refused (409
    ``suggestion_changed``).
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


class AcceptSet(Strict):
    """Body of ``POST .../suggestions/{image_id}/undo``: the revision the client saw."""

    rev: int


class AcceptIn(AcceptSet):
    """Body of ``POST .../suggestions/{image_id}/accept``: the revision and the run of the suggestion seen."""

    run: str | None = Field(default=None, min_length=1, max_length=64)


class ForgetIn(Strict):
    """Body of ``POST .../suggestions/{image_id}/forget``: the revision, the class and ``restore`` (Undo)."""

    rev: int = Field(ge=0)
    class_id: str = Field(min_length=1, max_length=32)
    restore: bool = False


class ReviewOpIn(Strict):
    """One answer of ``POST .../suggestions/{image_id}/review``: ``class_id`` only for ``correct``.

    ``bbox`` (boxes only, relative ``[x, y, w, h]``) is the box after the person moved or resized the
    suggestion: the answer is then ``corrected``. ``png`` (segmentation only, with ``correct``) is the
    pixels after the person edited the suggestion: a PNG of the size of the image in base64.
    """

    id: str = Field(min_length=1, max_length=32)
    action: Literal["accept", "correct", "reject"]
    class_id: str | None = None
    bbox: list[Annotated[float, Field(allow_inf_nan=False)]] | None = Field(
        default=None, min_length=4, max_length=4
    )
    png: str | None = Field(default=None, max_length=PNG_TEXT_MAX)


SCOPE_TYPES = BOX_TYPES | SHAPE_TYPES  # the types whose suggestions a scope can count, sample and accept


class BoxLikelyOut(BaseModel):
    """Whether the version that suggests can call a box Likely, and what is missing when it cannot.

    ``status`` is the one of its calibration (``calibrated``, ``too_few_examples`` or ``unreachable``);
    ``more_images`` is about how many more checked images would let it calibrate if its boxes stay as they
    are (``ml/box_levels.missing_images``), null when no such number can be given; ``images_left`` is how many
    images of the project were still to label when the version was made (null on an older version), so the
    screen can tell when that number is more than the project holds.
    """

    status: str
    more_images: int | None = None
    images_left: int | None = None


class BoxSummaryOut(BaseModel):
    """Answer of ``GET .../suggestions/summary``: the suggested boxes, masks or regions of a scope.

    ``boxes`` and ``images`` count per level (``likely`` and ``uncertain``; for segmentation ``boxes`` counts
    masks and regions); ``thresholds`` are the cutoffs of the slider of the Label screen, ascending
    from 0 and placed by rank of the scores of the scope; ``likely`` is the calibration of the version that
    suggests (null without one); ``provides_scores`` (segmentation only) says whether that version gives
    real scores, so the cutoffs mean something (null when it cannot be told). Never labels.
    """

    model: int | None
    boxes: dict[str, int]
    images: dict[str, int]
    thresholds: list[float]
    likely: BoxLikelyOut | None = None
    provides_scores: bool | None = None


def likely_of(project_dir: Path, number: int | None) -> BoxLikelyOut | None:
    """Read the calibration of Likely of a version of boxes.

    Args:
        project_dir: the project folder.
        number: the version, or None.

    Returns:
        Its status and what is missing; None without a version or a calibration on its card.
    """
    if number is None:
        return None
    try:
        card = read_card(project_dir, number)
    except AppError:
        return None
    found = card.get("levels", {}).get("likely")
    if not isinstance(found, dict) or not isinstance(found.get("status"), str):
        return None
    more = found.get("more_images")
    left = found.get("images_left")
    return BoxLikelyOut(
        status=found["status"],
        more_images=more if isinstance(more, int) else None,
        images_left=left if isinstance(left, int) else None,
    )


class BoxSampleItem(BaseModel):
    """One box of a sample: where it is (image and suggestion) and what it says."""

    image_id: str
    id: str
    class_id: str
    bbox: list[float]
    level: str


class BoxSampleOut(BaseModel):
    """Answer of ``GET .../suggestions/sample``: ``boxes`` in the order drawn."""

    level: str
    seed: int
    boxes: list[BoxSampleItem]


class MaskSampleItem(BaseModel):
    """One mask or region of a sample: where it is (image and suggestion) and what it says."""

    image_id: str
    id: str
    kind: str
    class_id: str
    bbox: list[float]
    level: str


class MaskSampleOut(BaseModel):
    """Answer of ``GET .../suggestions/sample`` for the segmentation type: ``masks`` in the order drawn."""

    level: str
    seed: int
    masks: list[MaskSampleItem]


class BoxBoundOut(BaseModel):
    """Answer of ``GET .../suggestions/bound``: ``k`` of "up to about 1 in k may still be wrong"."""

    checked: int
    wrong: int
    k: int


class AcceptLikelyIn(Strict):
    """Body of ``POST .../suggestions/accept-likely``: the scope and the explicit opt-in to teach."""

    task: int | None = Field(default=None, ge=1)
    job: int | None = Field(default=None, ge=1)
    use_as_example: bool = False


class ReviewSet(Strict):
    """Body of ``POST .../suggestions/{image_id}/review``.

    ``batch`` is only for the batch action: ``accept`` then writes ``accepted_batch``; with
    ``use_as_example`` (boxes, with ``batch``) the box also teaches. ``run`` is the run of
    the suggestion the screen showed (``GET .../suggestions/{image_id}``); a body without it is not checked.
    """

    rev: int = Field(ge=0)
    ops: list[ReviewOpIn] = Field(min_length=1, max_length=BOX_OPS_MAX)
    batch: bool = False
    use_as_example: bool = False
    run: str | None = Field(default=None, min_length=1, max_length=64)


def state_out(state: LearnState) -> LearnStateOut:
    """Turn the state of a type into its JSON shape.

    Args:
        state: the state.

    Returns:
        The response model.
    """
    return LearnStateOut(
        support=state.support,
        per_class=state.per_class,
        classes_ready=state.classes_ready,
        can_learn=state.can_learn,
        latest=state.latest,
        new_since_last=state.new_since_last,
        unit=state.unit,
        min_classes=state.min_classes,
        reason=state.reason,
        needed=state.needed,
        detection_ready=state.detection_ready,
    )


def live_suggestion(record: LabelRecord, include_reference: bool = True) -> dict[str, Any] | None:
    """Give the suggestion of an image that is still open: it has a guess and nobody labelled it.

    Args:
        record: the label of the image.
        include_reference: False to hide the guess of an image whose reference no person has seen (it is
            held back, so the measure stays blind).

    Returns:
        The first suggestion, or None.
    """
    if record.class_label is not None or not record.suggestions:
        return None
    reference = record.reference
    if not include_reference and reference is not None and reference.seen_at is None:
        return None
    return dict(record.suggestions[0])


def suggestion_out(
    record: LabelRecord, images: Images, project_id: str, include_reference: bool = False
) -> SuggestionOut:
    """Turn the suggestion of an image into its JSON shape (examples that left the project are dropped).

    Args:
        record: the label of the image.
        images: the image store.
        project_id: the project.
        include_reference: True to give the guess of an image whose reference no person has seen.

    Returns:
        The response model; ``rejected`` lists only the rejections that still stand (not the forgotten ones),
        as the image list does.
    """
    guess = live_suggestion(record, include_reference)
    if guess is None:
        return SuggestionOut(
            image_id=record.image_id,
            has_suggestion=False,
            model=None,
            class_id=None,
            level=None,
            top=[],
            near=[],
            rev=record.rev,
        )
    known = images.load(project_id)
    standing = rejected_classes(record.rejected_suggestions)  # a rejection a person forgot no longer counts
    return SuggestionOut(
        image_id=record.image_id,
        has_suggestion=True,
        model=guess.get("model"),
        class_id=guess.get("class"),
        level=guess.get("level"),
        top=[TopOut(class_id=item["class"], score=item["score"]) for item in guess.get("top", [])],
        near=[
            NearOut(image_id=item["image"], class_id=item["class"], similarity=item["similarity"])
            for item in guess.get("near", [])
            if item["image"] in known
        ],
        rev=record.rev,
        run=guess.get("run"),
        rejected=[str(name) for name in guess.get("rejected", []) if name in standing],
    )


def box_suggestion_out(record: LabelRecord, include_reference: bool = False) -> SuggestionOut:
    """Turn the suggested boxes of an image into their JSON shape (``boxes``, in review order).

    Args:
        record: the label of the image in an annotation type of boxes.
        include_reference: True to give the boxes of an image whose reference no person has seen.

    Returns:
        The response model: ``has_suggestion`` is true when at least one box waits for an answer, ``model``
        and ``run`` are those of the first one; ``rejected_boxes`` counts the ones a person
        refused before and did not forget.
        An image kept to measure that nobody has seen gives none unless ``include_reference``.
    """
    reference = record.reference
    held = not include_reference and reference is not None and reference.seen_at is None
    guesses = [] if held else [item for item in record.suggestions if item.get("kind") == "box"]
    first = guesses[0] if guesses else {}
    return SuggestionOut(
        image_id=record.image_id,
        has_suggestion=bool(guesses),
        model=first.get("model"),
        class_id=None,
        level=first.get("level"),
        top=[],
        near=[],
        rev=record.rev,
        run=first.get("run"),
        boxes=[
            BoxSuggestionOut(
                id=str(item["id"]),
                class_id=str(item["class"]),
                bbox=[float(value) for value in item["bbox"]],
                score=float(item["score"]),
                level=str(item["level"]),
                check=bool(item.get("check")),
            )
            for item in guesses
        ],
        rejected_boxes=len(standing_rejections(record.rejected_suggestions)),
    )


def mask_suggestion_out(
    record: LabelRecord, project_dir: Path, include_reference: bool = False
) -> SuggestionOut:
    """Turn the suggested masks and regions of an image into their JSON shape (``masks``, in review order).

    Args:
        record: the label of the image in the segmentation type.
        project_dir: the project folder (the card of the version says whether it gives real scores).
        include_reference: True to give the suggestions of an image whose reference no person has seen.

    Returns:
        The response model: ``has_suggestion`` is true when at least one suggestion waits for an answer,
        ``model`` and ``run`` are those of the first one; ``provides_scores`` says whether that version gives
        real scores (a screen shows its threshold slider and region levels only when it is true);
        ``rejected_masks`` counts the rejections that were not forgotten. No pixels are sent.
    """
    shown = live_masks(record, include_reference)
    first = next((item for item in record.suggestions if item.get("id") == shown[0].id), {}) if shown else {}
    return SuggestionOut(
        image_id=record.image_id,
        has_suggestion=bool(shown),
        model=first.get("model"),
        class_id=None,
        level=first.get("level"),
        top=[],
        near=[],
        rev=record.rev,
        run=first.get("run"),
        masks=shown,
        rejected_masks=rejected_count(record),
        provides_scores=provides_scores_of(project_dir, record) if shown else None,
    )


@router.post(TYPE_PATH + "/learn", status_code=ACCEPTED)
def learn(
    project_id: str,
    annotation_type: str,
    body: LearnIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    labels: LabelsDep,
    components: ComponentsDep,
    devices: DevicesDep,
    families: FamiliesDep,
) -> JobOut:
    """Learn from the examples of a type and suggest for the other images.

    Images without an embedding are embedded first (the job ``ml_embed``; its result has ``next_job``, the
    learning, when it finishes); when every image has one the job is ``learn_and_suggest`` at once.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: consent to download the weights, family, component, variant, device, size, head and orientation.
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        components: the component catalogue.
        devices: the device probe.
        families: the family catalogue.

    Returns:
        202 with the queued job (poll ``/api/jobs/{id}``); 404 ``project_not_found``, ``type_not_found``,
        ``family_not_found`` or ``component_not_found``, 409 ``not_enough_examples``,
        ``weights_consent_required``, ``component_not_installed`` or ``device_unavailable``, 422
        ``family_not_memory``, ``type_not_available`` or ``invalid_request``, 503 ``ml_python_unavailable``.
        The anomaly type learns its bank (``ml/anomaly_learn.py``; ``family`` defaults to ``ano-anomalydino``,
        ``size`` is the ``resolution`` of the family; ``head`` and the orientation do not apply): 409
        ``not_enough_normal`` without a Normal image, 422 ``family_not_trainable`` for a family that is not an
        anomaly family and ``family_params_invalid`` for a size it does not have.
    """
    if annotation_type == ANOMALY:
        anomaly_job = anomaly_learn.submit_learn(
            scheduler,
            images,
            labels,
            families,
            devices,
            components,
            project_id,
            annotation_type,
            ANOMALY_FAMILY if body.family == FAMILY_ID else body.family,
            body.variant,
            body.device,
            {**(body.params or {}), **({} if body.size is None else {"resolution": body.size})} or None,
            consent=body.consent,
        )
        return job_out(anomaly_job)
    family = memory_family(families, body.family, body.component, body.variant)
    job = submit_learn(
        scheduler,
        images,
        labels,
        components,
        devices,
        project_id,
        annotation_type,
        family.component,
        family.variant,
        body.device,
        body.consent,
        body.size,
        body.head,
        views=body.symmetries if body.no_orientation else 1,
        family=family,
    )
    return job_out(job)


@router.get(TYPE_PATH + "/models")
def models(
    request: Request,
    project_id: str,
    annotation_type: str,
    images: ImagesDep,
    labels: LabelsDep,
    families: FamiliesDep,
    devices: DevicesDep,
    family: str | None = None,
) -> ModelsOut:
    """List the models learned for a type (their cards, with what was measured) and whether it can learn.

    Args:
        request: the request.
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe (which families lack their extra).
        family: the family the person chose (anomaly only): the state asks the Normal images it needs, which
            is none for a family that works from prompts; an unknown family gives the default minimum.

    Returns:
        The cards, newest first (each with ``run``: the ``{job, seq}`` of the run that made it, and
        ``needs_reinstall``: its family lost its extra, so it cannot suggest until it is installed again;
        ``stale``: a version that derives boxes follows an older region version), the
        state (examples, per class, whether it can learn now and how many came after the newest model) and
        the number of the current version, if one was chosen. For a type of boxes the examples per class are
        boxes (``unit`` ``boxes``), for polygons and masks objects (``unit`` ``objects``); for anomaly
        the state says what is missing (``reason`` ``need_normal`` or ``need_normal_for_suggestions``, with
        ``needed`` Normal images more). For a classification type the state has ``advice``: whether
        fine-tuning is recommended now (``ml/advice.py``), and ``auto``: what learning again on its own
        is doing (``off``, ``counting``, ``queued``, ... see ``AutoOut``; None for boxes). For a type of
        boxes the state has ``derived``: ``{available, reason, model}`` (is ``det-derived-regions`` offered).
    """
    if annotation_type in BOX_TYPES:
        state = box_learn_state(images, labels, project_id, annotation_type)
    elif annotation_type in SHAPE_TYPES:
        state = segment_learn_state(images, labels, project_id, annotation_type)
    elif annotation_type == ANOMALY:
        needed = (
            anomaly_learn.minimum_normal(families.families[family]) if family in families.families else None
        )
        state = anomaly_learn.learn_state(
            images,
            labels,
            project_id,
            annotation_type,
            anomaly_learn.MIN_NORMAL_TO_LEARN if needed is None else needed,
        )
    else:
        state = learn_state(images, labels, project_id, annotation_type)
    project_dir = images.projects.path_of(project_id)
    project_types = images.projects.get(project_id).types
    known = images.load(project_id)
    made_by = run_of(list_runs(project_dir, annotation_type))
    stored = list_cards(project_dir, annotation_type)
    advice = None
    if annotation_type in CLASSIFIER_TYPES:
        found = load_groups(project_dir)
        entries = open_entries(labels, project_id, annotation_type)
        groups = {} if found is None else found.by_image
        advice = finetune_advice(project_dir, annotation_type, state.per_class, stored, entries, groups)
    reinstall = families_to_reinstall(families, devices.get())
    source = (
        derived.availability(images.projects.get(project_id), project_dir, families, annotation_type)
        if annotation_type in BOX_TYPES
        else None
    )
    cards = []
    for card in stored:
        support = read_support(project_dir, int(card["number"]))
        # how many of the images it learned from the project no longer has (None: the list was not kept)
        gone = None if support is None else sum(1 for image_id in support if image_id not in known)
        cards.append(
            {
                **card,
                "support_missing": gone,
                "run": made_by.get(int(card["number"])),
                "needs_reinstall": card.get("family") in reinstall,
                "source_stale": is_stale(project_dir, card, DETECTION in project_types),
                "stale": derived.stale(project_dir, families, card),
            }
        )
    return ModelsOut(
        models=list(reversed(cards)),
        state=state_out(state).model_copy(
            update={
                "advice": advice,
                "auto": auto_out(request, project_id, annotation_type),
                "derived": source,
            }
        ),
        current=read_current(project_dir, annotation_type),
    )


def scope_pool(
    labels: LabelsDep,
    tasks: TasksDep,
    project_id: str,
    annotation_type: str,
    task: int | None,
    job: int | None,
) -> list[tuple[str, tuple[dict[str, Any], ...]]]:
    """Read the suggested boxes, masks or regions of the images pending review in a project, task or job.

    Args:
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type (of boxes, or of polygons and masks).
        task: the task, or None for the whole project.
        job: the job of the task, or None.

    Returns:
        ``[(image_id, suggestions)]``.

    Raises:
        InvalidRequest: if the type is not of boxes or of masks, or ``job`` comes without ``task``.
    """
    if annotation_type not in SCOPE_TYPES or (job is not None and task is None):
        raise InvalidRequest("annotation_type" if annotation_type not in SCOPE_TYPES else "job")
    only = None if task is None else tasks.image_ids(project_id, task, job)
    if annotation_type in SHAPE_TYPES:
        return labels.pending_mask_suggestions(project_id, annotation_type, only)
    return labels.pending_box_suggestions(project_id, annotation_type, only)


@router.get(TYPE_PATH + "/suggestions/summary")
def get_box_summary(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    tasks: TasksDep,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
) -> BoxSummaryOut:
    """Count the suggested boxes, masks or regions of a scope per level and place the steps of the slider.

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, or of polygons and masks).
        labels: the label store.
        tasks: the task store.
        task: count only this task (404 ``task_not_found``).
        job: count only this job of the task, from 1; it needs ``task``.

    Returns:
        Boxes and images per level, the thresholds and the version the suggestions come from. An image kept
        to measure is never counted. 422 ``invalid_request`` for a type that is not of boxes or of masks.
    """
    pool = scope_pool(labels, tasks, project_id, annotation_type, task, job)
    found = summarize(pool)
    folder = labels.projects.path_of(project_id)
    model = suggesting_version(folder, annotation_type)
    return BoxSummaryOut(
        model=model,
        boxes=found.boxes,
        images=found.images,
        thresholds=list(found.thresholds),
        likely=likely_of(folder, model),
        provides_scores=version_gives_scores(folder, model) if annotation_type in SHAPE_TYPES else None,
    )


@router.get(TYPE_PATH + "/suggestions/sample")
def get_box_sample(
    project_id: str,
    annotation_type: str,
    labels: LabelsDep,
    tasks: TasksDep,
    level: Literal["likely", "uncertain"] = "likely",
    n: Annotated[int, Query(ge=1, le=SAMPLE_MAX)] = SAMPLE_DEFAULT,
    seed: Annotated[int, Query(ge=0)] = 0,
    task: Annotated[int | None, Query(ge=1)] = None,
    job: Annotated[int | None, Query(ge=1)] = None,
) -> BoxSampleOut | MaskSampleOut:
    """Draw a seeded sample of the suggested boxes, masks or regions of a level, a few of every class.

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, or of polygons and masks).
        labels: the label store.
        tasks: the task store.
        level: ``likely`` (default) or ``uncertain``.
        n: how many boxes at most (default 30).
        seed: the seed; the same seed gives the same sample.
        task: draw only from this task.
        job: draw only from this job of the task; it needs ``task``.

    Returns:
        The boxes (``boxes``) or the masks and regions (``masks``) drawn, class by class in turn; fewer than
        ``n`` when the scope has fewer.
    """
    pool = scope_pool(labels, tasks, project_id, annotation_type, task, job)
    if annotation_type in SHAPE_TYPES:
        return MaskSampleOut(
            level=level,
            seed=seed,
            masks=[MaskSampleItem(**item) for item in sample(pool, level, n, seed)],
        )
    return BoxSampleOut(
        level=level, seed=seed, boxes=[BoxSampleItem(**item) for item in sample(pool, level, n, seed)]
    )


@router.get(TYPE_PATH + "/suggestions/bound")
def get_box_bound(
    annotation_type: str,
    checked: Annotated[int, Query(ge=1, le=SAMPLE_MAX)],
    wrong: Annotated[int, Query(ge=0, le=SAMPLE_MAX)] = 0,
) -> BoxBoundOut:
    """Say how rare the wrong boxes or masks of a batch may still be after a sample was checked.

    Args:
        annotation_type: the annotation type (of boxes, or of polygons and masks).
        checked: how many of the sample the person checked.
        wrong: how many of them were wrong (at most ``checked``).

    Returns:
        ``k`` for "up to about 1 in k may still be wrong": the rule of three for no wrong one, the Wilson 95%
        bound otherwise. 422 ``invalid_request`` for a type that is not of boxes or of masks or ``wrong``
        above ``checked``.
    """
    if annotation_type not in SCOPE_TYPES or wrong > checked:
        raise InvalidRequest("annotation_type" if annotation_type not in SCOPE_TYPES else "wrong")
    return BoxBoundOut(checked=checked, wrong=wrong, k=error_bound(checked, wrong) or 1)


@router.post(TYPE_PATH + "/suggestions/accept-likely", status_code=202)
def accept_likely(
    project_id: str,
    annotation_type: str,
    body: AcceptLikelyIn,
    labels: LabelsDep,
    tasks: TasksDep,
    scheduler: SchedulerDep,
) -> JobOut:
    """Queue the light job that accepts every Likely suggestion of a scope as it is (never one click each).

    Args:
        project_id: the project.
        annotation_type: the annotation type (of boxes, or of polygons and masks).
        body: the scope (task and job) and ``use_as_example``, the explicit opt-in that the boxes also teach
            (boxes only: masks and regions never teach this way).
        labels: the label store.
        tasks: the task store.
        scheduler: the job queue.

    Returns:
        The queued ``box_accept_likely`` (or ``mask_accept_likely``) job; its result has ``accepted``,
        ``images`` and ``skipped`` (images that could not be written, with the reason). 404 ``task_not_found``
        for a task the project lacks, 422 ``invalid_request`` for a type that is not of boxes or of masks, a
        ``job`` without a ``task``, or ``use_as_example`` for masks.
    """
    if annotation_type not in SCOPE_TYPES or (body.job is not None and body.task is None):
        raise InvalidRequest("annotation_type" if annotation_type not in SCOPE_TYPES else "job")
    if annotation_type in SHAPE_TYPES and body.use_as_example:
        raise InvalidRequest("use_as_example")
    only = None if body.task is None else tasks.image_ids(project_id, body.task, body.job)
    run = partial(run_accept_likely, labels, project_id, annotation_type, only, body.use_as_example)
    params: dict[str, Any] = {"type": annotation_type, "use_as_example": body.use_as_example}
    if body.task is not None:
        params["task"] = body.task
    if body.job is not None:
        params["job"] = body.job
    kind = ACCEPT_LIKELY_MASKS if annotation_type in SHAPE_TYPES else ACCEPT_LIKELY
    return job_out(scheduler.submit(kind, run, project_id, params, lane=LIGHT))


@router.get(TYPE_PATH + "/suggestions/{image_id}")
def get_suggestion(
    project_id: str,
    annotation_type: str,
    image_id: str,
    images: ImagesDep,
    labels: LabelsDep,
    include_reference: bool = False,
) -> SuggestionOut:
    """Give the suggestion of an image: its best classes with the level and the examples it looks like.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        images: the image store.
        labels: the label store.
        include_reference: True to give the suggestion of an image whose reference no person has seen (by
            default it is held back, so the measure stays blind).

    Returns:
        The suggestion; ``has_suggestion`` is false when there is none, a person already labelled the image
        or it is held back.
    """
    record = labels.get(project_id, image_id, annotation_type=annotation_type)
    if annotation_type in BOX_TYPES:
        return box_suggestion_out(record, include_reference)
    if annotation_type in SHAPE_TYPES:
        return mask_suggestion_out(record, labels.projects.path_of(project_id), include_reference)
    return suggestion_out(
        record,
        images,
        project_id,
        include_reference,
    )


def edited_size(
    labels: Labels, project_id: str, image_id: str, annotation_type: str, body: ReviewSet
) -> tuple[int, int] | None:
    """Give the size in pixels of an image when an answer carries edited pixels (only the segmentation type).

    Args:
        labels: the label store.
        project_id: the project.
        image_id: the image.
        annotation_type: the annotation type.
        body: the answers.

    Returns:
        The width and height, or None when no answer carries pixels.

    Raises:
        InvalidRequest: if an answer carries ``png`` in a type without masks.
        ImageNotFound: if the project does not list the image.
    """
    if not any(item.png is not None for item in body.ops):
        return None
    if annotation_type not in SHAPE_TYPES:
        raise InvalidRequest("png")
    record = labels.images.load(project_id).get(image_id)
    if record is None:
        raise ImageNotFound(image_id)
    return record.width, record.height


@router.get(TYPE_PATH + "/suggestions/{image_id}/masks/{suggestion_id}.png")
def get_suggestion_mask(
    project_id: str,
    annotation_type: str,
    image_id: str,
    suggestion_id: str,
    labels: LabelsDep,
    include_reference: bool = False,
) -> FileResponse:
    """Send the 1-bit PNG of a suggested mask or region of an image (the size of the image).

    Args:
        project_id: the project.
        annotation_type: the annotation type (of polygons and masks).
        image_id: the image.
        suggestion_id: the suggestion.
        labels: the label store.
        include_reference: True to send the pixels of an image kept to measure that nobody has seen (by
            default they are held back, so the measure stays blind).

    Returns:
        The PNG; 409 ``no_suggestion`` when the image has no such suggestion, a person answered it or it is
        held back; 422 ``type_not_available`` for a type without masks.
    """
    if annotation_type not in SHAPE_TYPES:
        raise TypeNotAvailable(annotation_type, "segmentation")
    record = labels.get(project_id, image_id, annotation_type=annotation_type)
    path = suggestion_png(labels.projects.path_of(project_id), record, suggestion_id, include_reference)
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})


@router.post(TYPE_PATH + "/suggestions/{image_id}/review", dependencies=[AfterLabelWrite])
def review_suggestion(
    project_id: str, annotation_type: str, image_id: str, body: ReviewSet, labels: LabelsDep
) -> LabelOut:
    """Answer the suggestion of an image: accept it, correct it with another class, or reject it.

    The server copies the class, model, run and level of the stored suggestion into the label (``from``), so a
    client cannot forge a ``confirmed`` label: accept is ``confirmed`` (``accepted_batch`` with ``batch``),
    correct is ``corrected``, reject moves the guess to ``rejected_suggestions`` (never a negative example).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw, the answers (one for the class of an image), ``batch`` and the
            ``run`` of the suggestion shown.
        labels: the label store.

    Returns:
        The label with its new ``rev``; 409 ``no_suggestion`` when there is no such suggestion, or it is a
        "Don't know" that is accepted, corrected or rejected (a class chosen there is a plain label), 409
        ``suggestion_changed`` (nothing written; ``params`` has the new ``model``, ``run`` and ``suggestion``)
        when a newer version replaced the suggestion shown, 409 ``label_conflict`` when ``rev`` is old, 422
        ``invalid_request`` for a correction to the suggested class or without a class, or ``batch`` with
        anything but accept.
    """
    size = edited_size(labels, project_id, image_id, annotation_type, body)
    ops = [
        ReviewOp(
            item.id,
            item.action,
            item.class_id,
            None if item.bbox is None else (item.bbox[0], item.bbox[1], item.bbox[2], item.bbox[3]),
            None if item.png is None or size is None else decoded_pixels(item.png, *size),
        )
        for item in body.ops
    ]
    return label_out(
        labels.review(
            project_id,
            image_id,
            body.rev,
            ops,
            batch=body.batch,
            annotation_type=annotation_type,
            run=body.run,
            use_as_example=body.use_as_example,
        )
    )


@router.post(TYPE_PATH + "/suggestions/{image_id}/undo", dependencies=[AfterLabelWrite])
def undo_review(
    project_id: str, annotation_type: str, image_id: str, body: AcceptSet, labels: LabelsDep
) -> LabelOut:
    """Take back the last review of an image: the label it made is removed, or the rejected guess comes back.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw.
        labels: the label store.

    Returns:
        The label with its new ``rev`` (the image is pending review again); 409 ``nothing_to_undo`` when the
        last write of the image is not a review, 409 ``label_conflict`` when ``rev`` is old.
    """
    return label_out(labels.undo_review(project_id, image_id, body.rev, annotation_type=annotation_type))


@router.post(TYPE_PATH + "/suggestions/{image_id}/forget")
def forget_rejection(
    project_id: str, annotation_type: str, image_id: str, body: ForgetIn, labels: LabelsDep
) -> LabelOut:
    """Forget the rejections of a class on an image (the next suggestion may offer it again), or undo that.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw, the class and ``restore`` (the Undo of the toast).
        labels: the label store.

    Returns:
        The label with its new ``rev``; the rejections stay in ``rejected_suggestions`` with ``forgotten_at``;
        409 ``nothing_to_undo`` when there is no such rejection, 409 ``label_conflict`` when ``rev`` is old.
    """
    return label_out(
        labels.forget_rejection(
            project_id,
            image_id,
            body.rev,
            body.class_id,
            restore=body.restore,
            annotation_type=annotation_type,
        )
    )


@router.post(TYPE_PATH + "/suggestions/{image_id}/accept", dependencies=[AfterLabelWrite])
def accept_suggestion(
    project_id: str, annotation_type: str, image_id: str, body: AcceptIn, labels: LabelsDep
) -> LabelOut:
    """Accept the suggestion of an image as ``confirmed`` (an alias of ``review`` with one ``accept``).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        image_id: the image.
        body: the revision the client saw and the ``run`` of the suggestion shown.
        labels: the label store.

    Returns:
        The label with its new ``rev``; 409 ``no_suggestion`` when the image has no suggestion, the model said
        "Don't know" or a person already labelled it, 409 ``suggestion_changed`` when a newer version replaced
        the suggestion shown, 409 ``label_conflict`` when ``rev`` is old.
    """
    ops = [ReviewOp(SUGGESTION_ID, ACCEPT)]
    return label_out(
        labels.review(project_id, image_id, body.rev, ops, annotation_type=annotation_type, run=body.run)
    )


class AnomalyMapOut(BaseModel):
    """Answer of ``GET .../maps/{image_id}``: the score map of an image on the fixed scale of its version.

    ``values`` are the patch grid row by row, from 0 (like the median Normal image) to 1 (most different),
    never stretched per image; ``grid`` is ``[rows, columns]``.
    """

    image_id: str
    model: int
    grid: list[int]
    values: list[float]


@router.get(TYPE_PATH + "/maps/{image_id}")
def get_anomaly_map(project_id: str, annotation_type: str, image_id: str, labels: LabelsDep) -> AnomalyMapOut:
    """Give the score map of an image of the anomaly type, from the version that suggests (read only).

    Args:
        project_id: the project.
        annotation_type: the annotation type (``anomaly``).
        image_id: the image.
        labels: the label store.

    Returns:
        The map; 404 ``no_anomaly_map`` with ``reason`` ``kept_to_measure`` for an image kept to measure (it
        never shows a map), ``no_version`` before the first version, ``no_map`` when the version did not
        suggest for the image; 422 ``type_not_available`` for another type.
    """
    if annotation_type != ANOMALY:
        raise TypeNotAvailable(annotation_type, ANOMALY)
    record = labels.get(project_id, image_id, annotation_type=annotation_type)
    reference = record.reference
    if reference is not None and reference.seen_at is None and record.class_label is None:
        raise NoAnomalyMap(image_id, "kept_to_measure")
    project_dir = labels.projects.path_of(project_id)
    number = suggesting_version(project_dir, annotation_type)
    if number is None:
        raise NoAnomalyMap(image_id, "no_version")
    path = version_dir(project_dir, number) / MAPS_FOLDER / f"{image_id}.npy"
    if not path.is_file():
        raise NoAnomalyMap(image_id, "no_map")
    levels = read_card(project_dir, number).get("levels") or {}
    threshold = Threshold(
        levels.get("threshold"), levels.get("median"), int(levels.get("normal_images") or 0)
    )
    patches = np.load(path).astype(np.float64)
    values = map_values(patches, threshold)
    return AnomalyMapOut(
        image_id=image_id,
        model=number,
        grid=[int(size) for size in patches.shape],
        values=[round(float(value), 3) for value in values.reshape(-1)],
    )
