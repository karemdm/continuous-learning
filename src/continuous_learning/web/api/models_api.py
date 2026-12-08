"""Routes of the model versions of a type: train, follow, predict, make current, compare and export them.

The routes are ``/api/projects/{id}/types/{annotation_type}/...``. A version is ``m<N>`` with its card
(``GET .../models`` lists them, ``learn_api``); a training (``POST .../train``) makes a new one with a
fine-tuning family; only the **current** version, chosen by a person (``POST .../models/{n}/current``), writes
suggestions; ``DELETE .../models/{n}`` removes a version that is not the current one (``GET
.../models/{n}/impact`` says what goes first); ``GET .../models/compare?a=&b=`` judges two versions on the
same reference images; a fine-tuned version is exported to ONNX with ``POST .../models/{n}/export``.
"""

from functools import partial
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Query, Response, status
from pydantic import BaseModel, Field

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import ErrorsNotAvailable, RunNotFound
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.scheduler import DONE, FAILED, LIGHT, Scheduler
from continuous_learning.core.system_folders import ensure_confirmed
from continuous_learning.core.workspace import now_iso
from continuous_learning.labeling.classes.constants import BOX_TYPES, SHAPE_TYPES
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml import detect, segment
from continuous_learning.ml.anomaly_learn import normal_class, part_groups, parts_were_used
from continuous_learning.ml.box_errors import errors_page
from continuous_learning.ml.box_errors_cache import CACHE, fingerprint
from continuous_learning.ml.box_matching import ImageBoxes
from continuous_learning.ml.compare import compare_versions
from continuous_learning.ml.compare_anomaly import compare_anomaly
from continuous_learning.ml.compare_boxes import saved_threshold
from continuous_learning.ml.compare_boxes_cache import (
    BUDGET_SECONDS,
    COMPARE_JOB,
    box_sides,
    compare_key,
    read_cached,
    run_compare,
)
from continuous_learning.ml.compare_segment import compare_segment
from continuous_learning.ml.delete import delete_version, version_impact
from continuous_learning.ml.devices import AUTO
from continuous_learning.ml.finetune import (
    DEFAULT_FAMILY,
    open_entries,
    submit_predict,
    submit_train,
    version_card,
)
from continuous_learning.ml.groups import load_groups
from continuous_learning.ml.model_export import submit_model_export
from continuous_learning.ml.models import list_cards
from continuous_learning.ml.promote import make_current
from continuous_learning.ml.rounds import round_stats
from continuous_learning.ml.versions import (
    list_runs,
    read_answers,
    read_current,
    rebuild_runs,
    reconcile_runs,
    record_reference_look,
    run_of,
    run_summary,
    runs_page,
)
from continuous_learning.projects.project_models import ANOMALY, require_type
from continuous_learning.web.api.images_api import ImagesDep
from continuous_learning.web.api.jobs_api import JobOut, SchedulerDep, job_out
from continuous_learning.web.api.labels_api import LabelsDep
from continuous_learning.web.api.ml_api import ComponentsDep, DevicesDep, FamiliesDep
from continuous_learning.web.api.projects_api import TYPE_PATH, Strict

router = APIRouter(prefix="/api")


class TrainIn(Strict):
    """Body of ``POST .../train``; everything has a default (the family's defaults for the device).

    ``consent`` must be true when the pretrained weights are not downloaded yet: the answer is then 409
    ``weights_consent_required`` with the size and the licence to show first.
    """

    family: str = DEFAULT_FAMILY
    variant: str | None = None
    device: str = AUTO
    params: dict[str, Any] = Field(default_factory=dict)
    consent: bool = False


class PredictIn(Strict):
    """Body of ``POST .../predict``: the version (the current one; none takes it) and the device."""

    model: int | None = Field(default=None, ge=1)
    device: str = AUTO


class ModelExportIn(Strict):
    """Body of ``POST .../models/{n}/export``: a folder (new or empty, out of the workspace)."""

    folder: str = Field(min_length=1)
    confirmed: bool = False


class RunsOut(BaseModel):
    """Answer of ``GET .../runs``: one page of the learnings, newest first, the total and the next page."""

    runs: list[dict[str, Any]]
    total: int = 0
    next: int | None = None


class RoundOut(BaseModel):
    """What a person did with the suggestions of one round (one version)."""

    model: int
    accepted: int
    corrected: int
    reviewed: int
    fraction: float
    strategy: str


class RoundsOut(BaseModel):
    """The rounds of a type with at least one suggestion answered one by one, oldest first."""

    rounds: list[RoundOut]


class CurrentOut(BaseModel):
    """The current version of a type and the job that writes its suggestions (None when there is nothing)."""

    current: int | None
    job: JobOut | None = None


@router.post(TYPE_PATH + "/train", status_code=status.HTTP_202_ACCEPTED)
def train(
    project_id: str,
    annotation_type: str,
    body: TrainIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    labels: LabelsDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Train a new version with a fine-tuning family on every example of the type.

    For a type of boxes the family is a detector (``produces: boxes``) and the job is the detection training
    of ``ml/detect.py``: its version answers with boxes and is measured on the reference boxes. For polygons
    and masks the family is a segmenter (``produces: instance_masks`` or ``region_probs``) and the job is the
    segmentation training of ``ml/segment.py``.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: family, variant, device, parameters and the consent to download the pretrained weights.
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_train`` job (its history per epoch is in ``GET .../runs``); 404
        ``project_not_found``, ``type_not_found`` or ``family_not_found``; 409 ``not_enough_examples``,
        ``weights_consent_required``, ``family_not_installed``, ``family_device_not_supported`` or
        ``device_unavailable``; 422 ``family_not_trainable``, ``family_params_invalid`` or
        ``type_not_available``; 503 ``ml_python_unavailable``.
    """
    if annotation_type in SHAPE_TYPES:
        return job_out(
            segment.submit_train(
                scheduler,
                images,
                labels,
                families,
                devices,
                project_id,
                annotation_type,
                body.family,
                body.variant,
                body.device,
                body.params,
                consent=body.consent,
            )
        )
    if annotation_type in BOX_TYPES:
        job = detect.submit_train(
            scheduler,
            images,
            labels,
            families,
            devices,
            project_id,
            annotation_type,
            body.family,
            body.variant,
            body.device,
            body.params,
            components=components,
            consent=body.consent,
        )
        return job_out(job)
    job = submit_train(
        scheduler,
        images,
        labels,
        families,
        components,
        devices,
        project_id,
        annotation_type,
        body.family,
        body.variant,
        body.device,
        body.params,
        body.consent,
    )
    return job_out(job)


@router.get(TYPE_PATH + "/runs")
def runs(
    project_id: str,
    annotation_type: str,
    images: ImagesDep,
    scheduler: SchedulerDep,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    before: Annotated[int | None, Query(ge=1)] = None,
) -> RunsOut:
    """List every learning of a type with its state and, for a training, its history per epoch.

    Before reading, under the project lock, the versions made before runs were kept get their run (rebuilt
    from the card) and a run left ``running`` by a closed app becomes ``failed`` (``interrupted``).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        scheduler: the job queue (which jobs still run).
        limit: the most runs in the page.
        before: only the runs with a lower ``seq`` (the ``next`` of the page before).

    Returns:
        One page of runs, newest first: ``seq``, ``kind``, ``origin``, family, variant, device, parameters,
        ``state`` (``running``, ``done``, ``cancelled`` or ``failed`` with ``error``), ``step``, ``history``
        (loss and validation macro-F1 per epoch of a training), ``epochs`` and ``best``, the version made
        (``model``, ``model_exists``) with what it measured and suggested (from its card); ``total`` and
        ``next``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    active = {job.id for job in scheduler.list(project_id) if job.state in ("queued", "running")}
    with images.projects.lock(project_id):
        rebuild_runs(project_dir, annotation_type, active)
        reconcile_runs(project_dir, annotation_type, active, now_iso())
    found = list_runs(project_dir, annotation_type)
    cards = {int(card["number"]): card for card in list_cards(project_dir, annotation_type)}
    rows, following = runs_page(found, cards, limit, before)
    # the history stays in the rows until the screen reads it from runs/{job}
    full = {str(run.get("job")): run.get("history", []) for run in found}
    return RunsOut(
        runs=[{**row, "history": full.get(str(row.get("job")), [])} for row in rows],
        total=len(found),
        next=following,
    )


@router.get(TYPE_PATH + "/runs/{job}")
def get_run(project_id: str, annotation_type: str, job: str, images: ImagesDep) -> dict[str, Any]:
    """Give one run with its history per epoch and what its version measured and suggested.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        job: the job of the run (``m<N>`` for a rebuilt run without its job).
        images: the image store.

    Returns:
        The row of the run (as in ``GET .../runs``) with ``history``; 404 ``run_not_found``.

    Raises:
        RunNotFound: if the type has no run with this job.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    found = next((run for run in list_runs(project_dir, annotation_type) if run.get("job") == job), None)
    if found is None:
        raise RunNotFound(job)
    cards = {int(card["number"]): card for card in list_cards(project_dir, annotation_type)}
    return {**run_summary(found, cards), "history": found.get("history", [])}


@router.get(TYPE_PATH + "/models/current")
def get_current(project_id: str, annotation_type: str, images: ImagesDep) -> CurrentOut:
    """Tell which version writes the suggestions of a type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.

    Returns:
        The current version, None while no version was made current (the newest learning by examples writes
        the suggestions then).
    """
    require_type(images.projects.get(project_id), annotation_type)
    return CurrentOut(current=read_current(images.projects.path_of(project_id), annotation_type))


@router.get(TYPE_PATH + "/review/rounds")
def review_rounds(project_id: str, annotation_type: str, labels: LabelsDep) -> RoundsOut:
    """Tell, for each round, the fraction of the suggestions a person accepted without edit.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        labels: the label store.

    Returns:
        ``{rounds}``: per version ``{model, accepted, corrected, reviewed, fraction, strategy}`` (the
        strategy of the order that round suggested, ``explore`` or ``refine``); empty for a type whose label
        is not the class of the whole image. Batch accepts and rejections are not counted (``ml/rounds.py``).
    """
    try:
        origins = labels.reviewed_origins(project_id, annotation_type)
    except TypeNotAvailable:
        origins = []
    return RoundsOut(rounds=[RoundOut(**item) for item in round_stats(origins)])


@router.get(TYPE_PATH + "/models/compare")
def compare(
    project_id: str,
    annotation_type: str,
    images: ImagesDep,
    labels: LabelsDep,
    scheduler: SchedulerDep,
    response: Response,
    a: Annotated[int, Query(ge=1)],
    b: Annotated[int, Query(ge=1)],
) -> dict[str, Any]:
    """Compare two versions on the reference images both answered: is B better than A?

    Classification, the anomaly type and segmentation are answered at once. Boxes are answered from the cache
    of the pair when it is still valid, else by the light job ``ml_compare`` when it ends within
    ``BUDGET_SECONDS``; otherwise the answer is 202 with the job, and the client asks again once it is done.
    Nothing but that cache is written.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        labels: the label store.
        scheduler: the job queue.
        response: the response (its status becomes 202 while the job runs).
        a: the version compared against.
        b: the version judged.

    Returns:
        Both versions, ``primary`` (``macro_f1`` for classification, ``map50`` for boxes, ``auroc`` for the
        anomaly type, ``ml/compare_anomaly.py``, ``mask_map50`` or ``miou`` for segmentation,
        ``ml/compare_segment.py``), the difference of
        the primary metric (B - A) with its paired group-bootstrap interval, the ``verdict`` (``better``,
        ``no_clear_difference``, ``worse`` or ``not_enough_data``), ``n`` and ``groups``
        (``ml/compare.py``, ``ml/compare_boxes.py``); 202 ``{job}`` while a comparison of boxes runs; 404
        ``model_not_found``; 409 ``models_not_comparable``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    found = load_groups(project_dir)
    groups = {} if found is None else found.by_image
    if annotation_type in BOX_TYPES:
        answer = compare_boxes_answer(labels, scheduler, project_id, annotation_type, a, b, groups)
        if "job" in answer:
            response.status_code = status.HTTP_202_ACCEPTED
        return answer
    entries = open_entries(labels, project_id, annotation_type)
    if annotation_type in SHAPE_TYPES:
        return compare_segment(
            labels,
            images.load(project_id),
            project_id,
            annotation_type,
            a,
            b,
            entries,
            groups,
            found is not None,
        )
    if annotation_type == ANOMALY:
        normal = normal_class(images.projects.get(project_id), annotation_type)
        ids = [image_id for image_id, entry in entries.items() if entry is not None and entry.in_evaluation]
        folders = {image_id: record.group for image_id, record in images.load(project_id).items()}
        by_part = parts_were_used(project_dir, annotation_type, [a, b])
        parts = part_groups(ids, folders, groups, by_part)
        return compare_anomaly(project_dir, annotation_type, a, b, entries, parts, normal)
    return compare_versions(project_dir, annotation_type, a, b, entries, groups)


def compare_boxes_answer(
    labels: Labels,
    scheduler: Scheduler,
    project_id: str,
    annotation_type: str,
    a: int,
    b: int,
    groups: dict[str, str],
) -> dict[str, Any]:
    """Answer a comparison of boxes from the cache, from a short job, or with the job still running.

    Args:
        labels: the label store.
        scheduler: the job queue.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        a: the version compared against.
        b: the version judged.
        groups: image id to near-duplicate group.

    Returns:
        The comparison, or ``{job}`` while it runs (or after it was cancelled).

    Raises:
        AppError: the error the job ended with (``models_not_comparable`` and others).
    """
    project_dir = labels.projects.path_of(project_id)
    box_sides(project_dir, annotation_type, a, b)
    key = compare_key(
        project_dir, annotation_type, a, b, labels.evaluation_stamps(project_id, annotation_type)
    )
    cached = read_cached(project_dir, a, b, key)
    if cached is not None:
        return cached
    params: dict[str, Any] = {"type": annotation_type, "a": a, "b": b, "key": key}
    job = scheduler.find_active(COMPARE_JOB, project_id, params)
    if job is None:
        run = partial(run_compare, labels, project_id, annotation_type, a, b, key, groups)
        job = scheduler.submit(COMPARE_JOB, run, project_id, params, lane=LIGHT)
    job = scheduler.wait(job.id, BUDGET_SECONDS)
    if job.state == FAILED:
        raise AppError(job.error_code or "unknown", job.error_params)
    if job.state == DONE and job.result is not None and "cancelled" not in job.result:
        return job.result
    return {"job": job_out(job).model_dump()}


def read_view(
    labels: Labels, project_id: str, annotation_type: str, number: int
) -> tuple[list[ImageBoxes], dict[str, list[str]]]:
    """Read what the errors of a version are worked out from: its answers and the reference boxes.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.

    Returns:
        The frozen subset of the evaluation and the level of each predicted box.

    Raises:
        ErrorsNotAvailable: if the version has no answers.
    """
    project_dir = labels.projects.path_of(project_id)
    answers = read_answers(project_dir, number)
    if answers is None:
        raise ErrorsNotAvailable(number)
    found = load_groups(project_dir)
    return detect.reference_boxes(
        labels, project_id, annotation_type, answers, {} if found is None else found.by_image
    )


@router.get(TYPE_PATH + "/models/{number}/errors")
def model_errors(
    project_id: str,
    annotation_type: str,
    number: int,
    images: ImagesDep,
    labels: LabelsDep,
    threshold: Annotated[float | None, Query(ge=0.0, le=1.0)] = None,
    class_id: Annotated[list[str] | None, Query()] = None,
    kind: Annotated[
        list[Literal["extra", "duplicate", "wrong_class", "poor_fit", "missed"]] | None, Query()
    ] = None,
    sort: Literal["worst", "missed", "extra"] = "worst",
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> dict[str, Any]:
    """Give one page of the errors of a version of boxes on the reference images (read only).

    The errors are worked out on demand from the answers of the version and the reference boxes of the images
    still in the evaluation (the frozen subset of the measure). No label or threshold is written; the first
    look at the errors of a version is recorded once (``models/m<N>/looked.json``).

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.
        images: the image store.
        labels: the label store.
        threshold: the score from which a box is shown (looking only); never under the saved threshold, the
            least score the answers keep.
        class_id: only the errors of these classes (repeat the parameter).
        kind: only these kinds (repeat the parameter).
        sort: ``worst``, ``missed`` or ``extra``.
        offset: the images skipped.
        limit: the most images given.

    Returns:
        ``{total, counts_by_kind, images, threshold, saved_threshold, looked}`` (``ml/box_errors.py``;
        ``looked``: when the reference of this version was first looked at); 404
        ``model_not_found``; 409 ``errors_not_available`` for a version made before its answers were kept;
        422 ``type_not_available`` for a type that is not of boxes.

    Raises:
        ErrorsNotAvailable: if the version has no answers.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    saved = saved_threshold(card)
    looking = saved if threshold is None else max(saved, threshold)
    key = (
        str(project_dir),
        annotation_type,
        number,
        fingerprint(project_dir, number, labels.evaluation_stamps(project_id, annotation_type)),
    )

    view = CACHE.get(key, partial(read_view, labels, project_id, annotation_type, number))
    page = errors_page(
        view.images, view.levels, looking, class_id or (), kind or (), sort, offset, limit, view.matches
    )
    looked = record_reference_look(project_dir, number)
    return {**page, "threshold": looking, "saved_threshold": saved, "looked": looked}


@router.get(TYPE_PATH + "/models/{number}/image-errors/{image_id}")
def image_errors(
    project_id: str,
    annotation_type: str,
    number: int,
    image_id: str,
    images: ImagesDep,
    labels: LabelsDep,
) -> dict[str, Any]:
    """Compare what a version answered with the boxes a person drew on one image (read only; Label's layer).

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.
        image_id: the image.
        images: the image store.
        labels: the label store.

    Returns:
        ``{available, saved_threshold, image}``: ``image`` has ``reference`` (the boxes of the person),
        ``model``, ``errors`` and ``counts`` as in Evaluate; ``available`` is false (``image`` None)
        when the version kept no answer for the image, the person drew no box on it, or it is still kept to
        measure (blind); 404 ``model_not_found``; 422 ``type_not_available`` for a type that is not of boxes.
    """
    require_type(images.projects.get(project_id), annotation_type)
    ensure_box_type(annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    saved = saved_threshold(card)
    answers = read_answers(project_dir, number) or {}
    row = detect.image_errors(labels, project_id, annotation_type, image_id, answers, saved)
    return {"available": row is not None, "saved_threshold": saved, "image": row}


@router.get(TYPE_PATH + "/models/{number}")
def get_model(project_id: str, annotation_type: str, number: int, images: ImagesDep) -> dict[str, Any]:
    """Give the card of a version (with the history per epoch of a fine-tuned one).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        images: the image store.

    Returns:
        The card with ``run`` (``{job, seq}`` of the run that made it, or None); 404 ``model_not_found``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    return {**card, "run": run_of(list_runs(project_dir, annotation_type)).get(number)}


@router.get(TYPE_PATH + "/models/{number}/impact")
def model_impact(
    project_id: str, annotation_type: str, number: int, scheduler: SchedulerDep, images: ImagesDep
) -> dict[str, Any]:
    """Say what deleting a version takes, and whether it can be deleted now.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        scheduler: the job queue.
        images: the image store.

    Returns:
        The examples it learned from, the answers it kept, the bytes of its weights and of its folder, whether
        it is the current version and ``busy`` (the kinds of the jobs that use it, or None); 404
        ``model_not_found``.
    """
    return version_impact(scheduler, images, project_id, annotation_type, number)


@router.delete(TYPE_PATH + "/models/{number}")
def remove_model(
    project_id: str, annotation_type: str, number: int, scheduler: SchedulerDep, images: ImagesDep
) -> dict[str, Any]:
    """Delete a version: its card, answers and weights. Labels and suggestions stay; its number is not reused.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        scheduler: the job queue.
        images: the image store.

    Returns:
        The number deleted and the bytes freed; 404 ``model_not_found``; 409 ``model_is_current`` (make
        another one current first) or ``model_in_use`` (a job uses it; ``params.reason`` says which).
    """
    return delete_version(scheduler, images, project_id, annotation_type, number)


@router.post(TYPE_PATH + "/models/{number}/current")
def set_current(
    project_id: str,
    annotation_type: str,
    number: int,
    scheduler: SchedulerDep,
    images: ImagesDep,
    labels: LabelsDep,
    families: FamiliesDep,
    devices: DevicesDep,
) -> CurrentOut:
    """Make a version the current one: from now on only it writes the suggestions of the type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue (polygons and masks: their prediction job needs it).
        devices: the device probe (polygons and masks: their prediction job needs it).

    Returns:
        The current version and the queued ``ml_apply_model`` job that writes its answers as suggestions
        (for polygons and masks the ``ml_predict`` job, which answers again; None for a version that kept no
        answers or cannot predict); 404 ``model_not_found``.
    """
    job = make_current(scheduler, images, labels, project_id, annotation_type, number, families, devices)
    return CurrentOut(current=number, job=None if job is None else job_out(job))


@router.post(TYPE_PATH + "/predict", status_code=status.HTTP_202_ACCEPTED)
def predict(
    project_id: str,
    annotation_type: str,
    body: PredictIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    labels: LabelsDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Run the current fine-tuned, detection or segmentation version on the images nobody labelled.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        body: the version (the current one) and the device.
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_predict`` job; 404 ``model_not_found``; 409 ``model_not_current`` or
        ``model_not_predictable`` (a version of the memory family: learn again instead).
    """
    if annotation_type in SHAPE_TYPES:
        return job_out(
            segment.submit_predict(
                scheduler,
                images,
                labels,
                families,
                devices,
                project_id,
                annotation_type,
                body.model,
                body.device,
            )
        )
    if annotation_type in BOX_TYPES:
        job = detect.submit_predict(
            scheduler,
            images,
            labels,
            families,
            devices,
            project_id,
            annotation_type,
            body.model,
            body.device,
            components=components,
        )
        return job_out(job)
    job = submit_predict(
        scheduler,
        images,
        labels,
        families,
        components,
        devices,
        project_id,
        annotation_type,
        body.model,
        body.device,
    )
    return job_out(job)


@router.post(TYPE_PATH + "/models/{number}/measure", status_code=status.HTTP_202_ACCEPTED)
def measure_again(
    project_id: str,
    annotation_type: str,
    number: int,
    body: PredictIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    labels: LabelsDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Measure a version again on the reference images it has now (a new prediction run).

    Images leave the reference when a person labels them, so the measure of the card can be older than the
    reference. No label, suggestion or threshold changes; the new measure (and, for polygons and masks, its
    views) replaces the one the card shows.

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes, polygons or masks.
        number: the version.
        body: the device (``model`` is ignored: the version is the one of the path).
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_measure`` job; 404 ``model_not_found``; 409 ``model_not_predictable``; 422
        ``type_not_available`` for a type that is not of boxes, polygons or masks.
    """
    if annotation_type in SHAPE_TYPES:
        return job_out(
            segment.submit_measure(
                scheduler, images, labels, families, devices, project_id, annotation_type, number, body.device
            )
        )
    job = detect.submit_measure(
        scheduler,
        images,
        labels,
        families,
        devices,
        project_id,
        annotation_type,
        number,
        body.device,
        components=components,
    )
    return job_out(job)


@router.post(TYPE_PATH + "/models/{number}/export", status_code=status.HTTP_202_ACCEPTED)
def export_model(
    project_id: str,
    annotation_type: str,
    number: int,
    body: ModelExportIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Export a fine-tuned version to ONNX (``model.onnx`` and ``model.json``) in a folder.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        body: the folder (new or empty, outside the workspace; nothing is overwritten) and ``confirmed`` (True
            after the person was warned that it is a system folder or the root of a drive).
        scheduler: the job queue.
        images: the image store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.

    Returns:
        202 with the queued ``ml_export_model`` job (its result says whether ONNX Runtime checked the file);
        404 ``model_not_found``; 409 ``model_not_predictable``, ``export_folder_not_empty`` or
        ``export_not_installed``; 422 ``export_folder_inside_workspace`` or ``export_parent_not_found``.
    """
    ensure_confirmed(body.folder, body.confirmed)
    job = submit_model_export(
        scheduler, images, families, components, devices, project_id, annotation_type, number, body.folder
    )
    return job_out(job)
