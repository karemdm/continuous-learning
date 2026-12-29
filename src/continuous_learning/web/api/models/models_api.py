"""Routes of the model versions of a type: train, follow, predict, make current, compare and export them.

The routes are ``/api/projects/{id}/types/{annotation_type}/...``. A version is ``m<N>`` with its card
(``GET .../models`` lists them, ``learn_api``); a training (``POST .../train``) makes a new one with a
fine-tuning family; only the **current** version, chosen by a person (``POST .../models/{n}/current``), writes
suggestions; ``DELETE .../models/{n}`` removes a version that is not the current one (``GET
.../models/{n}/impact`` says what goes first); ``GET .../models/compare?a=&b=`` judges two versions on the
same reference images; a fine-tuned version, a memory version with its head or a version of regions with a
dense head or a fine-tuned network is exported to ONNX with ``POST .../models/{n}/export``.
"""

from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Query, status

from continuous_learning.core.errors_ml import RunNotFound
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.core.system_folders import ensure_confirmed
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    CLASSIFIER_TYPES,
    OBJECT_TYPES,
    SHAPE_TYPES,
)
from continuous_learning.ml.catalog.family_type import check_family_type, default_trainer
from continuous_learning.ml.core.delete import delete_version, version_impact
from continuous_learning.ml.core.run_delete import STOPPED_RUNS, delete_run, delete_stopped_runs, run_bytes
from continuous_learning.ml.detection import detect
from continuous_learning.ml.detection import measure as detect_measure
from continuous_learning.ml.detection import predict as detect_predict
from continuous_learning.ml.learning.finetune import submit_predict, submit_train
from continuous_learning.ml.learning.queued_runs import (
    embedding_starts,
    forget_attempt,
    live_progress,
    old_attempts,
    queued_rows,
)
from continuous_learning.ml.learning.rounds import round_stats
from continuous_learning.ml.segmentation import measuring, segment
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.versions.card_warnings import shown_warnings
from continuous_learning.ml.versions.model_export import submit_model_export
from continuous_learning.ml.versions.models import list_cards, version_card
from continuous_learning.ml.versions.promote import make_current
from continuous_learning.ml.versions.versions import (
    clear_deleted_runs,
    list_runs,
    read_current,
    run_of,
    run_summary,
    runs_page,
)
from continuous_learning.projects.project_models import require_type
from continuous_learning.web.api.deps import (
    CheckedTypeDep,
    ComponentsDep,
    DevicesDep,
    FamiliesDep,
    ImagesDep,
    LabelsDep,
    SchedulerDep,
    VersionNumber,
)
from continuous_learning.web.api.models.learn_api import default_family_of
from continuous_learning.web.api.models.model_schemas import (
    CardOut,
    ClearedRunsOut,
    CurrentOut,
    DeletedModelOut,
    DeletedRunsOut,
    ImpactOut,
    MeasureIn,
    ModelExportIn,
    PredictIn,
    RoundOut,
    RoundsOut,
    RunOut,
    RunsOut,
    TrainIn,
)
from continuous_learning.web.api.projects.projects_api import TYPE_PATH
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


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
    of ``ml/detection/detect.py``: its version answers with boxes and is measured on the reference boxes.
    For polygons and masks the family is a segmenter (``produces: instance_masks`` or ``region_probs``) and
    the job is the segmentation training of ``ml/segmentation/segment.py``.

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
        ``device_unavailable``; 422 ``family_not_of_type`` (a family of another type),
        ``family_not_trainable``, ``family_params_invalid``, ``family_param_out_of_range`` or
        ``type_not_available``; 503 ``ml_python_unavailable``. With no family the type trains with its
        default family (boxes and shapes: the first that can train now, ``family_type.default_family``).
    """
    family = body.family or (
        default_family_of(images, families, devices, project_id, annotation_type)
        if annotation_type in OBJECT_TYPES
        else default_trainer(annotation_type)
    )
    if annotation_type in CLASSIFIER_TYPES | OBJECT_TYPES:
        check_family_type(families, family, annotation_type)  # a family of another type says so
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
                family,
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
            family,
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
        family,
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

    Only reads: the runs are brought up to date when the app starts, when a project is imported and when a
    job ends (``ml/core/resume.py``).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        scheduler: the job queue (which jobs still run).
        limit: the most runs in the page.
        before: only the runs with a lower ``seq`` (the ``next`` of the page before).

    Returns:
        One page of runs, newest first, after the learnings still queued (first page only, see
        ``queued_rows``): ``seq``, ``kind``, ``origin``, family, variant, device, parameters, ``state``
        (``queued``, ``running``, ``done``, ``cancelled`` or ``failed`` with ``error``), ``step``, ``history``
        (loss and checking score per epoch of a training), ``epochs`` and ``best``, the version made
        (``model``, ``model_exists``) with what it measured and suggested (from its card), ``resumed`` (how
        many times the app was restarted while its job ran and the job started again), ``progress``,
        ``eta_seconds`` and ``cancel_requested`` while its job runs (``live_progress``), ``kept_bytes`` for a
        cancelled or failed run (what deleting it frees), ``resumable`` for a run whose job was paused and can
        go on (``POST /api/jobs/{job}/resume``); ``total`` and ``next``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    root = images.projects.workspace.root
    jobs = scheduler.list(project_id)
    restarted = {job.id: job.resumed for job in jobs if job.resumed}
    embedding = embedding_starts(jobs)
    queued_ids = {job.id for job in jobs if job.state == "queued"}
    live = live_progress(jobs)
    paused = {job.id for job in jobs if job.resumable}
    found = list_runs(project_dir, annotation_type)
    old = old_attempts(jobs, found)
    found = [run for run in found if not (run.get("job") in old and run.get("job") in queued_ids)]
    cards = {int(card["number"]): card for card in list_cards(project_dir, annotation_type)}
    rows, following = runs_page(found, cards, limit, before)
    # the history stays in the rows until the screen reads it from runs/{job}
    full = {str(run.get("job")): run.get("history", []) for run in found}
    queued = queued_rows(jobs, annotation_type, set(full), scheduler.list())
    return RunsOut(
        runs=(queued if before is None else [])
        + [
            (forget_attempt if row.get("job") in old else dict)(
                {
                    **row,
                    "started": embedding.get(str(row.get("job")), row.get("started")),
                    "history": full.get(str(row.get("job")), []),
                    "resumed": restarted.get(str(row.get("job")), 0),
                    **kept_bytes(root, project_dir, row),
                    "resumable": row.get("job") in paused,
                    **live.get(str(row.get("job")), {}),
                }
            )
            for row in rows
        ],
        total=len(found) + len(queued),
        next=following,
    )


@router.delete(TYPE_PATH + "/runs/deleted")
def clear_runs(project_id: str, annotation_type: CheckedTypeDep, images: ImagesDep) -> ClearedRunsOut:
    """Remove the runs whose version was deleted since (their measure and suggestions went with it).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.

    Returns:
        ``removed``: how many runs left the list.
    """
    project_dir = images.projects.path_of(project_id)
    with images.projects.lock(project_id):
        numbers = {int(card["number"]) for card in list_cards(project_dir, annotation_type)}
        return ClearedRunsOut(removed=clear_deleted_runs(project_dir, annotation_type, numbers))


@router.delete(TYPE_PATH + "/runs/stopped")
def delete_stopped(
    project_id: str, annotation_type: CheckedTypeDep, images: ImagesDep, scheduler: SchedulerDep
) -> DeletedRunsOut:
    """Delete every cancelled or failed run of a type with what it owns (``ml/core/resume.py``).

    A run whose job waits or runs again stays.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.
        scheduler: the job queue.

    Returns:
        How many runs were deleted and the bytes freed.
    """
    project_dir = images.projects.path_of(project_id)
    with images.projects.lock(project_id):
        freed = delete_stopped_runs(scheduler, images.projects.workspace.root, project_dir, annotation_type)
    return DeletedRunsOut(removed=len(freed), freed=sum(freed))


@router.delete(TYPE_PATH + "/runs/{job}")
def delete_one_run(
    project_id: str, annotation_type: CheckedTypeDep, job: str, images: ImagesDep, scheduler: SchedulerDep
) -> DeletedRunsOut:
    """Delete a cancelled or failed run with what it owns: Activity row, working files, checkpoint, log.

    Downloaded weights, embeddings, thumbnails and versions stay.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        job: the job of the run.
        images: the image store.
        scheduler: the job queue.

    Returns:
        One run deleted and the bytes freed; 404 ``run_not_found``, 409 ``job_active`` while its job waits or
        runs, 409 ``run_not_deletable`` for a run that made a version.

    Raises:
        RunNotFound: if the type has no run with this job.
    """
    project_dir = images.projects.path_of(project_id)
    with images.projects.lock(project_id):
        found = next((run for run in list_runs(project_dir, annotation_type) if run.get("job") == job), None)
        if found is None:
            raise RunNotFound(job)
        freed = delete_run(scheduler, images.projects.workspace.root, project_dir, found)
    return DeletedRunsOut(removed=1, freed=freed)


def kept_bytes(root: Path, project_dir: Path, run: dict[str, Any]) -> dict[str, int]:
    """Give what deleting a cancelled or failed run frees, for the row of the run.

    Args:
        root: the workspace.
        project_dir: the project folder.
        run: the row of the run.

    Returns:
        ``{"kept_bytes": n}`` for a cancelled or failed run, else nothing.
    """
    if run.get("state") not in STOPPED_RUNS:
        return {}
    return {"kept_bytes": run_bytes(root, project_dir, str(run.get("job")))}


@router.get(TYPE_PATH + "/runs/{job}")
def get_run(
    project_id: str, annotation_type: CheckedTypeDep, job: str, images: ImagesDep, scheduler: SchedulerDep
) -> RunOut:
    """Give one run with its history per epoch and what its version measured and suggested.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        job: the job of the run (``m<N>`` for a rebuilt run without its job).
        images: the image store.
        scheduler: the job queue (a restarted job shows nothing of its first attempt).

    Returns:
        The row of the run (as in ``GET .../runs``) with ``history``; 404 ``run_not_found``.

    Raises:
        RunNotFound: if the type has no run with this job.
    """
    project_dir = images.projects.path_of(project_id)
    found = next((run for run in list_runs(project_dir, annotation_type) if run.get("job") == job), None)
    if found is None:
        raise RunNotFound(job)
    cards = {int(card["number"]): card for card in list_cards(project_dir, annotation_type)}
    jobs = scheduler.list(project_id)
    summary = run_summary(found, cards)
    row = {
        **summary,
        **kept_bytes(images.projects.workspace.root, project_dir, summary),
        "resumable": any(item.id == job and item.resumable for item in jobs),
        "started": embedding_starts(jobs).get(job, summary.get("started")),
        "history": found.get("history", []),
    }
    restarted = job in old_attempts(jobs, [found])
    return RunOut.model_validate(forget_attempt(row) if restarted else row)


@router.get(TYPE_PATH + "/models/current")
def get_current(project_id: str, annotation_type: CheckedTypeDep, images: ImagesDep) -> CurrentOut:
    """Tell which version writes the suggestions of a type.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        images: the image store.

    Returns:
        The current version, None while no version was made current (the newest learning by examples writes
        the suggestions then).
    """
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
        is not the class of the whole image. Batch accepts and rejections are not counted
        (``ml/learning/rounds.py``).
    """
    try:
        origins = labels.reviewed_origins(project_id, annotation_type)
    except TypeNotAvailable:
        origins = []
    return RoundsOut(rounds=[RoundOut(**item) for item in round_stats(origins)])


@router.get(TYPE_PATH + "/models/{number}")
def get_model(project_id: str, annotation_type: str, number: VersionNumber, images: ImagesDep) -> CardOut:
    """Give the card of a version (with the history per epoch of a fine-tuned one).

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        images: the image store.

    Returns:
        The card with ``run`` (``{job, seq}`` of the run that made it, or None), ``warned`` (the warnings it
        kept, empty for a card made before they were kept) and ``params_used`` (the parameters the worker
        used instead of the ones asked, ``ml/versions/card_warnings.py``); 404 ``model_not_found``.
    """
    require_type(images.projects.get(project_id), annotation_type)
    project_dir = images.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    run = run_of(list_runs(project_dir, annotation_type)).get(number)
    return CardOut.model_validate({**card, **shown_warnings(card), "run": run})


@router.get(TYPE_PATH + "/models/{number}/impact")
def model_impact(
    project_id: str, annotation_type: str, number: VersionNumber, scheduler: SchedulerDep, labels: LabelsDep
) -> ImpactOut:
    """Say what deleting a version takes, and whether it can be deleted now.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        scheduler: the job queue.
        labels: the label store.

    Returns:
        The examples it learned from, the answers it kept, the images that lose a pending suggestion of it,
        whether it is the current version and ``busy`` (the kinds of the jobs that use it, or None); 404
        ``model_not_found``.
    """
    return ImpactOut.model_validate(version_impact(scheduler, labels, project_id, annotation_type, number))


@router.delete(TYPE_PATH + "/models/{number}")
def remove_model(
    project_id: str, annotation_type: str, number: VersionNumber, scheduler: SchedulerDep, labels: LabelsDep
) -> DeletedModelOut:
    """Delete a version: its card, answers, weights and pending suggestions; labels stay, the number retires.

    Args:
        project_id: the project.
        annotation_type: the annotation type.
        number: the version.
        scheduler: the job queue.
        labels: the label store.

    Returns:
        The number deleted and the images that lost a suggestion of it; 404
        ``model_not_found``; 409 ``model_is_current`` (make another one current first) or ``model_in_use``
        (a job uses it; ``params.reason`` says which).
    """
    deleted = delete_version(scheduler, labels, project_id, annotation_type, number)
    return DeletedModelOut.model_validate(deleted)


@router.post(TYPE_PATH + "/models/{number}/current")
def set_current(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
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
    """Run the current version on the images nobody labelled (one of examples answers the ones it has not).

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
        202 with the queued ``ml_predict`` job; 404 ``model_not_found``; 409 ``model_not_current`` (another
        version is current), ``no_current_version`` (none is) or ``model_not_predictable`` (a version that
        cannot answer by itself: learn again instead).
    """
    if annotation_type in SHAPE_TYPES:
        return job_out(
            segment_predict.submit_predict(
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
        )
    if annotation_type in BOX_TYPES:
        job = detect_predict.submit_predict(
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
    number: VersionNumber,
    scheduler: SchedulerDep,
    images: ImagesDep,
    labels: LabelsDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    body: MeasureIn | None = None,
) -> JobOut:
    """Measure a version again on the reference images it has now (a new prediction run).

    Images leave the reference when a person labels them, so the measure of the card can be older than the
    reference. No label, suggestion or threshold changes; the new measure (and, for polygons and masks, its
    views) replaces the one the card shows.

    Args:
        project_id: the project.
        annotation_type: the annotation type of boxes, polygons or masks.
        number: the version.
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        body: the device; no body means ``auto``.

    Returns:
        202 with the queued ``ml_measure`` job; 404 ``model_not_found``; 409 ``model_not_predictable``; 422
        ``type_not_available`` for a type that is not of boxes, polygons or masks (naming all of those).
    """
    if annotation_type not in OBJECT_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(sorted(OBJECT_TYPES)))
    device = (body or MeasureIn()).device
    if annotation_type in SHAPE_TYPES:
        return job_out(
            measuring.submit_measure(
                scheduler,
                images,
                labels,
                families,
                devices,
                project_id,
                annotation_type,
                number,
                device,
                components=components,
            )
        )
    job = detect_measure.submit_measure(
        scheduler,
        images,
        labels,
        families,
        devices,
        project_id,
        annotation_type,
        number,
        device,
        components=components,
    )
    return job_out(job)


@router.post(TYPE_PATH + "/models/{number}/export", status_code=status.HTTP_202_ACCEPTED)
def export_model(
    project_id: str,
    annotation_type: str,
    number: VersionNumber,
    body: ModelExportIn,
    scheduler: SchedulerDep,
    images: ImagesDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
) -> JobOut:
    """Export a version to ONNX (``model.onnx`` and ``model.json``) in a folder.

    A fine-tuned version, a memory version with its head and a version of regions with a dense head or a
    fine-tuned network (``sem-finetune-*``) export; a version whose family has no network of its own (by
    example, matching, derived) answers 409 ``family_not_exportable``, one learned before its head or network
    was kept 409 ``model_not_exportable`` (an anomaly version ``anomaly_not_exportable``, one of several
    classes per image ``multi_label_not_exportable``).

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
