"""Learn for the anomaly type (``ano-anomalydino``): the bank version, its suggestions, measure and maps.

The learning of the anomaly type is a job of kind ``learn_and_suggest`` (the same kind as classification, so
the screens, the auto-learn and the runs follow it as they are) on the lane of its device, since the worker
needs the network. Its steps, written in the run log (kind ``memory``: the bank is learned, not trained):

1. **Reading** the images: the examples are the labels a person made, corrected or confirmed
   (``Labels.support``): the images labelled **Normal** build the bank, the images labelled with a defect
   class are scored by it (they are never in the bank, so their scores are out of sample). It needs
   ``MIN_NORMAL_TO_LEARN`` (1) Normal image; ``MIN_NORMAL`` (5) for a threshold, below which nothing is
   suggested (``learn_state`` says so with ``need_normal`` and ``need_normal_for_suggestions``).
2. **Learning** what Normal looks like: the worker ``fit`` keeps the patch tokens of the Normal images and
   scores each one leaving out its **whole physical part** (``leave_out_groups``), not only its
   near-duplicates: two views of one part look alike without being near-duplicates, so the bank of the other
   views would make its score low and the threshold and the levels too optimistic for a part never seen.
3. **Measuring**: the worker ``predict`` scores the images nobody labelled (those kept to measure among them)
   and the defect images; ``ml/anomaly/anomaly.py`` chooses the threshold and the levels from the
   out-of-sample answers, weighted by the share of defect images expected among the images to predict
   (estimated from their scores, never from those kept to measure), and measures the image AUROC on the
   images kept to measure, with the shares at the threshold (defects found, Normal images flagged) and their
   Wilson intervals.
4. **Writing** the suggestions: every image nobody labelled, but the ones kept to measure, gets the side and
   the level of ``ml/anomaly/anomaly.py`` and a class (``defect_class_of``); its score map is kept with the
   version (``maps/<image id>.npy``, float16 patch grid). The images kept to measure get no suggestion, no
   level and no map. A person's label is never touched (``Labels.suggest_many`` skips a labelled image). A
   rejection weighs on the suggestion of its image only (``review.side_rejections``): a rejected "abnormal"
   is suggested Normal, a rejected Normal its defect class, both at most Uncertain, and the card counts
   those images in ``rejections``. A rejection is never an example: the bank is only the images a person
   labelled Normal, and the measure reads the scores, never the suggestions. The version also keeps the
   score of each image kept to measure (``reference_scores.json``, never shown), which Compare reads
   (``ml/anomaly/compare_anomaly.py``). The most useful order (``ml/anomaly/order.py``, on the
   global embeddings the worker wrote with the scores, never with an image kept to measure) is kept only
   while ``WRITES_ORDER`` is on; it is off because the replay found no saving against random order.

The card (``models/m<N>/card.json``) has the artefact ``bank`` (``bank.npz``), the levels (cut points, the
leave-one-out scores' median and threshold), the measure and the Normal images whose leave-one-out score is
above the threshold (bank hygiene: a defect labelled Normal widens the bank).
"""

import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import NotEnoughNormal
from continuous_learning.core.phases import MEASURE, SUGGEST, WRITE, announce, download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Job, JobContext, Scheduler
from continuous_learning.core.storage import JsonObject, utc_now
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import shown_level_counts, side_rejections
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.anomaly.anomaly import (
    MIN_NORMAL,
    calibrate_levels,
)
from continuous_learning.ml.anomaly.choice import (
    ANOMALY_FAMILY,
    AnomalyChoice,
    choose,
    component_spec,
)
from continuous_learning.ml.anomaly.compare_anomaly import write_reference_scores
from continuous_learning.ml.anomaly.parts import BY_PART, leave_out_groups, part_groups
from continuous_learning.ml.anomaly.run import AnomalyRun, learn_card, learn_result
from continuous_learning.ml.anomaly.scores import (
    MAPS_FOLDER,
    OUT,
    WRITES_ORDER,
    bank_ids,
    defect_class_of,
    guess_of,
    kept_to_measure,
    measure_anomaly,
    nearest_defects,
    order_of,
    read_scores,
    read_vectors,
)
from continuous_learning.ml.anomaly.threshold_choice import (
    counted_apart,
    saved_goal,
    sides_of,
    threshold_used,
)
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families, Family
from continuous_learning.ml.catalog.weights import DownloadCancelled, ensure_weights, require_consent_all
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.groups import kept_apart, load_groups
from continuous_learning.ml.core.operation import operation_spec
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import Limits, run_worker
from continuous_learning.ml.envs.devices import AUTO, DeviceProbe
from continuous_learning.ml.learning.learn import (
    LEARN,
    LEARNING,
    MEASURING,
    READING,
    WRITING,
)
from continuous_learning.ml.learning.state import IMAGES_UNIT, LearnState
from continuous_learning.ml.measure.coverage_read import measured_entries
from continuous_learning.ml.measure.likely_target import anomaly_level
from continuous_learning.ml.versions.lineage import version_lineage
from continuous_learning.ml.versions.models import (
    check_ids,
    list_cards,
    reserve_number,
    version_dir,
    write_card,
)
from continuous_learning.ml.versions.versions import (
    CANCELLED,
    DONE,
    FAILED,
    MEMORY_RUN,
    RUNNING,
    TRAIN_ORIGIN,
    RunLog,
    write_answers,
    write_order,
    writes_suggestions,
)
from continuous_learning.ml.workers._common import BANK_FILE, NORMAL_VECTORS_FILE, VECTORS_FILE
from continuous_learning.projects.project_models import ANOMALY, Project, require_type

RESUME_LEARN = "anomaly.learn"  # how ``submit_learn`` is named in the ``Resume`` of its job

MIN_NORMAL_TO_LEARN = 1  # Normal images the bank needs


NEED_NORMAL = "need_normal"  # reasons of ``learn_state``


NEED_NORMAL_FOR_SUGGESTIONS = "need_normal_for_suggestions"


def normal_class(project: Project, annotation_type: str = ANOMALY) -> str:
    """Give the id of the reserved Normal class of the anomaly type.

    Args:
        project: the project.
        annotation_type: the annotation type.

    Returns:
        The class id.

    Raises:
        StopIteration: never for a type made by the app (it always has Normal).
    """
    return next(item.id for item in project.classes_of(annotation_type) if item.reserved)


def minimum_normal(family: Family) -> int:
    """Give the Normal images a family needs to learn.

    Args:
        family: the family.

    Returns:
        ``needs.min_per_class`` of the manifest (0 for a family that works from its prompts alone, such as
        ``ano-winclip``), ``MIN_NORMAL_TO_LEARN`` when it names none.
    """
    return max(0, int(family.needs.get("min_per_class", MIN_NORMAL_TO_LEARN)))


def learn_state(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str = ANOMALY,
    minimum: int = MIN_NORMAL_TO_LEARN,
) -> LearnState:
    """Say whether the anomaly type can learn, can suggest, and how far it is from its last version.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        minimum: the Normal images the chosen family needs (``minimum_normal``).

    Returns:
        The state: ``can_learn`` from ``minimum`` Normal images; ``reason`` ``need_normal`` before
        it (``needed`` Normal images more), ``need_normal_for_suggestions`` while there are fewer than
        ``MIN_NORMAL`` (no threshold, so no suggestion), else None. ``per_class`` counts images.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    support = labels.support(project_id, annotation_type=annotation_type)
    counts = Counter(support.values())
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    normal = per_class.get(normal_class(project, annotation_type), 0)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    reason, needed = None, None
    if normal < minimum:
        reason, needed = NEED_NORMAL, minimum - normal
    elif normal < MIN_NORMAL and minimum > 0:
        reason, needed = NEED_NORMAL_FOR_SUGGESTIONS, MIN_NORMAL - normal
    return LearnState(
        support=len(support),
        per_class=per_class,
        classes_ready=sum(1 for count in per_class.values() if count > 0),
        can_learn=normal >= minimum,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, len(support) - learned),
        unit=IMAGES_UNIT,
        min_classes=minimum,
        reason=reason,
        needed=needed,
    )


def anomaly_run(annotation_type: str, choice: AnomalyChoice, support: int, origin: str) -> JsonObject:
    """Give the first run log of a learning of the anomaly type.

    Args:
        annotation_type: the annotation type.
        choice: the learning choice.
        support: the examples it starts from.
        origin: ``train`` or ``auto``.

    Returns:
        The log, ``running`` at its first step.
    """
    return {
        "type": annotation_type,
        "kind": MEMORY_RUN,
        "origin": origin,
        "family": choice.family.id,
        "variant": choice.variant["id"],
        "device": choice.device,
        "params": choice.params,
        "state": RUNNING,
        "step": READING,
        "started": utc_now(),
        "support": {"images": support},
        "model": None,
    }


def worker_op(
    python: Path,
    choice: AnomalyChoice,
    op: str,
    component: JsonObject,
    inputs: JsonObject,
    folder: Path,
    context: JobContext,
    limits: Limits | None,
) -> JsonObject | None:
    """Run one operation of the worker.

    Args:
        python: the ML Python.
        choice: the learning choice.
        op: ``fit`` or ``predict``.
        component: the backbone (``component_spec``).
        inputs: the inputs of the operation.
        folder: the run folder (the worker writes in its ``out``).
        context: the job context.
        limits: the watchdog times.

    Returns:
        The result of the worker, or None when the job was cancelled.
    """
    spec = operation_spec(context.job_id, choice, choice.device, op, component, inputs)
    outcome = run_worker(python, spec, folder, context, limits)
    if outcome.cancelled or context.cancelled():
        return None
    return outcome.result


def run_learn(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: AnomalyChoice,
    limits: Limits | None,
    context: JobContext,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> JsonObject:
    """Run a learning of the anomaly type (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the family, variant, backbone, device and parameters.
        limits: the watchdog times; None uses the defaults.
        context: the job context.
        consent: whether the person agreed to download the weights of the backbone.
        origin: ``train`` (a person asked) or ``auto``; it goes in the run log.

    Returns:
        What ``learn_steps`` returns. The run log (kind ``memory``) is written at the start, at each step and
        at the end, ``failed`` with the code of the error; the run folder is always removed.

    Raises:
        NotEnoughNormal: if no image is labelled Normal when the job starts.
    """
    project_dir = images.projects.path_of(project_id)
    support = labels.support(project_id, annotation_type=annotation_type)
    log = RunLog(project_dir, context.job_id, anomaly_run(annotation_type, choice, len(support), origin))
    log.write()
    folder = run_dir(images.projects.workspace.root, context.job_id)
    try:
        result = learn_steps(
            images, labels, python, project_id, annotation_type, choice, limits, context, consent, log, folder
        )
    except AppError as error:
        log.write(state=FAILED, finished=utc_now(), error=error.code)
        raise
    finally:
        shutil.rmtree(folder, ignore_errors=True)
    if result["cancelled"]:
        if not context.resumes_later():  # the run log stays running for the job that goes on
            log.write(state=CANCELLED, finished=utc_now())
    else:
        log.write(state=DONE, finished=utc_now(), model=result["model"])
    return result


def read_examples(run: AnomalyRun) -> None:
    """Read the labelled examples, the groups of the Normal images and the images nobody labelled.

    Args:
        run: the state; it gets the support, the Normal images, the groups and the images to predict.

    Raises:
        NotEnoughNormal: if too few images are labelled Normal.
    """
    images, project_id = run.images, run.project_id
    run.project = images.projects.get(project_id)
    run.normal = normal_class(run.project, run.annotation_type)
    run.support = run.labels.support(project_id, annotation_type=run.annotation_type)
    run.normal_ids = [image_id for image_id, class_id in run.support.items() if class_id == run.normal]
    run.defects = {image_id: class_id for image_id, class_id in run.support.items() if class_id != run.normal}
    if len(run.normal_ids) < minimum_normal(run.choice.family):
        raise NotEnoughNormal(len(run.normal_ids), minimum_normal(run.choice.family))
    run.records = images.active(project_id)
    found = load_groups(run.project_dir)
    run.near = {} if found is None else found.by_image
    folders = {i: run.records[i].group for i in run.normal_ids if i in run.records}
    run.groups, run.left_out = leave_out_groups(run.normal_ids, folders, run.near)
    run.entries = open_entries(run.labels, project_id, run.annotation_type)
    run.todo = [i for i, entry in run.entries.items() if entry is None or entry.class_id is None]


def fetch_component(run: AnomalyRun) -> bool:
    """Download the weights of the component and its extras and make the component spec.

    Args:
        run: the state; it gets the component spec.

    Returns:
        False when the person cancelled the download.
    """
    choice, context = run.choice, run.context
    try:
        weights = ensure_weights(
            run.root,
            choice.component,
            choice.component_variant,
            run.consent,
            download_progress(context),
            context.cancelled,
        )
        extra_files = {}
        for extra, extra_variant in choice.extras:
            found_file = ensure_weights(
                run.root, extra, extra_variant, run.consent, download_progress(context), context.cancelled
            )
            if found_file is not None:
                extra_files[extra.id] = found_file
    except DownloadCancelled:
        return False
    run.component = component_spec(weights, choice, extra_files)
    return True


def score_images(run: AnomalyRun) -> bool:
    """Learn the bank, then score the images nobody labelled and the defect images.

    Args:
        run: the state; it gets the leave-out scores, the vectors and the scores.

    Returns:
        False when the job was cancelled.
    """
    run.log.write(step=LEARNING)
    items = items_of(run.images, run.project_id, run.normal_ids)
    bank_items = [{**item, "group": run.groups[str(item["id"])]} for item in items]
    ask = (run.python, run.choice, "fit", run.component)
    fitted = worker_op(*ask, {"images": bank_items}, run.folder, run.context, run.limits)
    if fitted is None:
        return False
    run.fitted = fitted
    run.out = run.folder / OUT
    run.leave_one_out = read_scores(run.out, "normal_scores.npy", "normal_ids.json")
    run.vectors = read_vectors(run.out, NORMAL_VECTORS_FILE, bank_ids(run.out))
    run.log.write(step=MEASURING)
    inputs: JsonObject = {
        "images": items_of(run.images, run.project_id, [*run.todo, *run.defects]),
        "bank": str(run.out / BANK_FILE),
    }
    ask = (run.python, run.choice, "predict", run.component)
    if worker_op(*ask, inputs, run.folder, run.context, run.limits) is None:
        return False
    run.scores = read_scores(run.out, "image_scores.npy", "ids.json")
    run.leave_one_out = read_scores(run.out, "normal_scores.npy", "normal_ids.json") or run.leave_one_out
    run.vectors.update(read_vectors(run.out, VECTORS_FILE, list(run.scores)))
    return True


def calibrate_and_measure(run: AnomalyRun) -> None:
    """Choose the threshold and the levels and measure the images kept to measure.

    The Likely abnormal level is the one of the target share right chosen last in Evaluate, on the images kept
    to measure of this version, or its own without a level that reaches it (``ml/measure/likely_target.py``).
    The threshold is the one that meets the goal chosen last in Evaluate on the images kept to measure of this
    version, or its own below the floor of the measure (``threshold_choice.py``); the shares at a threshold
    that came from a goal, and the Likely level that came from a target, are counted with cross-fitting
    (``ml/measure/crossfit.py``).

    Args:
        run: the state; it gets the images to predict, the levels, the Likely level and the threshold used,
            the threshold and the measure.
    """
    announce(run.context, MEASURE)
    scores, entries = run.scores, run.entries
    run.to_predict = [
        image_id for image_id in run.todo if not kept_to_measure(entries.get(image_id)) and image_id in scores
    ]
    kept, left_out = kept_apart(entries, run.support, run.near)  # nearly the same as an example: not measured
    run.measured_ids = kept_ids(kept, run.todo, scores)
    measured = ({image_id: scores[image_id] for image_id in run.measured_ids}, measured_entries(kept))
    chosen, run.threshold_level = threshold_used(
        saved_goal(run.project_dir),
        sides_of(measured[0], measured[1], run.normal),
    )
    run.levels = calibrate_levels(
        list(run.leave_one_out.values()),
        [scores[image_id] for image_id in run.defects if image_id in scores],
        [scores[image_id] for image_id in run.to_predict],
        chosen,
    )
    run.threshold = run.levels.threshold.value
    folders = {i: run.records[i].group for i in run.measured_ids if i in run.records}
    parts = part_groups(run.measured_ids, folders, run.near, run.left_out == BY_PART)
    run.levels, run.likely_level = anomaly_level(
        run.project_dir, run.annotation_type, run.levels, measured, parts, run.normal
    )
    run.measured = measure_kept(kept, run.measured_ids, scores, run.normal, parts, run.threshold)
    counted_apart(run.measured, run.threshold_level, measured, run.normal, parts)
    run.measured["similar_to_example"] = left_out


def make_guesses(run: AnomalyRun) -> None:
    """Reserve the number of the version, write its bank and maps and make the suggestions.

    Args:
        run: the state; it gets the number, the folder of the version and the suggestions.
    """
    run.log.write(step=WRITING)
    announce(run.context, WRITE)
    run.number = reserve_number(run.project_dir, run.context.job_id)
    run.target = version_dir(run.project_dir, run.number)
    shutil.copyfile(run.out / BANK_FILE, run.target / BANK_FILE)
    run.suggested_ids = [] if run.threshold is None else run.to_predict
    run.defect_classes = [
        item.id for item in run.project.classes_of(run.annotation_type) if not item.reserved
    ]
    many = len(run.defect_classes) > 1
    nearest = nearest_defects(run.vectors, run.suggested_ids, run.defects) if many else {}
    run.guesses = [
        (
            image_id,
            guess_of(
                run.scores[image_id],
                run.levels,
                run.normal,
                defect_class_of(image_id, run.defect_classes, nearest),
                run.number,
                run.context.job_id,
            ),
        )
        for image_id in run.suggested_ids
    ]
    keep_maps(run.out, run.target, run.suggested_ids)
    run.rejected = {
        image_id: side_rejections(entry.rejected, run.defect_classes)
        for image_id, entry in run.entries.items()
        if entry is not None and entry.rejected
    }
    run.counts = shown_level_counts(dict(run.guesses), run.rejected)


def write_version(run: AnomalyRun) -> JsonObject:
    """Write the card, the answers, the reference scores, the order and the suggestions of the version.

    Args:
        run: the state, after the suggestions were made.

    Returns:
        The result of the job.
    """
    card = learn_card(run)
    card["lineage"] = version_lineage(
        run.python, [(run.choice.component, run.choice.component_variant), *run.choice.extras]
    )
    project_dir, number, guesses = run.project_dir, run.number, dict(run.guesses)
    write_card(project_dir, number, card, list(run.support), check_ids(run.entries), run.entries)
    write_answers(project_dir, number, guesses)
    write_reference_scores(project_dir, number, {i: run.scores[i] for i in run.measured_ids})
    if WRITES_ORDER:
        pair = (run.normal_ids, list(run.defects))
        ordered = order_of(
            run.to_predict, run.scores, guesses, run.levels, run.vectors, pair, run.near, number
        )
        if ordered:
            write_order(project_dir, number, ordered)
    written = 0
    if writes_suggestions(project_dir, run.annotation_type, number):
        announce(run.context, SUGGEST)
        written = run.labels.suggest_many(
            run.project_id, iter(run.guesses), annotation_type=run.annotation_type
        )
    return learn_result(run, card, written)


def learn_steps(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    choice: AnomalyChoice,
    limits: Limits | None,
    context: JobContext,
    consent: bool,
    log: RunLog,
    folder: Path,
) -> JsonObject:
    """Learn the bank, measure, write the version, its maps and its suggestions, naming each step in the log.

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type.
        choice: the learning choice.
        limits: the watchdog times.
        context: the job context.
        consent: whether the person agreed to download the weights.
        log: the run log.
        folder: the run folder.

    Returns:
        ``{cancelled, model, type, family, support, levels, suggested, measure, seconds}``; only ``cancelled``
        after a cancel.

    Raises:
        NotEnoughNormal: if no image is labelled Normal.
    """
    run = AnomalyRun(
        images, labels, python, project_id, annotation_type, choice, limits, context, consent, log, folder
    )
    read_examples(run)
    if not fetch_component(run) or not score_images(run):
        return {"cancelled": True}
    calibrate_and_measure(run)
    make_guesses(run)
    return write_version(run)


def kept_ids(
    entries: Mapping[str, LabelEntry | None], todo: Sequence[str], scores: Mapping[str, float]
) -> list[str]:
    """List the images kept to measure that the worker scored.

    Args:
        entries: the label index entry of every image.
        todo: the images nobody labelled.
        scores: the image scores of the version.

    Returns:
        Their ids, in the order of ``todo``.
    """
    return [image_id for image_id in todo if kept_to_measure(entries.get(image_id)) and image_id in scores]


def measure_kept(
    entries: Mapping[str, LabelEntry | None],
    ids: Sequence[str],
    scores: Mapping[str, float],
    normal: str,
    groups: Mapping[str, str],
    threshold: float | None,
) -> JsonObject:
    """Measure a version on the images kept to measure (``measure_anomaly``).

    Args:
        entries: the label index entry of every image.
        ids: the images kept to measure the worker scored (``kept_ids``).
        scores: the image scores of the version.
        normal: the id of the Normal class.
        groups: the physical part of each image kept to measure (``part_groups``).
        threshold: the threshold of the version.

    Returns:
        The measure, with ``without_score``: the images kept to measure the worker could not read.
    """
    abnormal = [getattr(entries.get(image_id), "reference", None) != normal for image_id in ids]
    measured = measure_anomaly(
        [scores[image_id] for image_id in ids],
        abnormal,
        [groups.get(image_id, image_id) for image_id in ids],
        threshold,
    )
    measured["without_score"] = sum(1 for entry in entries.values() if kept_to_measure(entry)) - len(ids)
    return measured


def keep_maps(out: Path, target: Path, ids: Sequence[str]) -> None:
    """Keep the score maps of the images a version suggested for, in its folder (never another image's).

    Args:
        out: the output folder of the worker.
        target: the version folder.
        ids: the images.
    """
    maps = target / MAPS_FOLDER
    maps.mkdir(exist_ok=True)
    for image_id in ids:
        source = out / "anomaly" / f"{image_id}.npy"
        if source.is_file():
            shutil.copyfile(source, maps / source.name)


def submit_learn(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    families: Families,
    devices: DeviceProbe,
    components: Components,
    project_id: str,
    annotation_type: str = ANOMALY,
    family_id: str = ANOMALY_FAMILY,
    variant_id: str | None = None,
    device: str = AUTO,
    params: dict[str, Any] | None = None,
    limits: Limits | None = None,
    consent: bool = False,
    origin: str = TRAIN_ORIGIN,
) -> Job:
    """Queue a learning of the anomaly type on the lane of its device.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        families: the family catalogue.
        devices: the device probe.
        components: the component catalogue.
        project_id: the project.
        annotation_type: the annotation type.
        family_id: the anomaly family.
        variant_id: the variant, or None for the default of the device.
        device: ``auto`` or a device id.
        params: parameter values; the defaults of the device fill the rest.
        limits: the watchdog times; None uses the defaults.
        consent: whether the person agreed to download the weights of the backbone.
        origin: ``train`` (a person asked, the default) or ``auto``.

    Returns:
        The queued ``learn_and_suggest`` job; the one already waiting or running for the same learning, if
        any.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        NotEnoughNormal: if no image is labelled Normal.
        FamilyNotTrainable: if the family is not an anomaly family run by a worker.
        WeightsConsentRequired: if the weights must be downloaded and ``consent`` is false.
    """
    needed = minimum_normal(families.get(family_id))
    state = learn_state(images, labels, project_id, annotation_type, needed)
    if not state.can_learn:
        normal = normal_class(images.projects.get(project_id), annotation_type)
        raise NotEnoughNormal(state.per_class.get(normal, 0), needed)
    choice = choose(families, devices, components, family_id, variant_id, device, params)
    require_consent_all(
        scheduler.workspace.root,
        [(choice.component, choice.component_variant), *choice.extras],
        consent,
    )
    run = partial(
        run_learn,
        images,
        labels,
        Path(devices.python),
        project_id,
        annotation_type,
        choice,
        limits,
        consent=consent,
        origin=origin,
    )
    job_params: dict[str, str] = {
        "type": annotation_type,
        "family": choice.family.id,
        "variant": str(choice.variant["id"]),
        "device": choice.device,
        "resolution": str(choice.params.get("resolution", "")),
    }
    if origin != TRAIN_ORIGIN:
        job_params["origin"] = origin
    twin = scheduler.find_active(LEARN, project_id, job_params)
    if twin is not None:
        return twin
    resume = Resume(
        RESUME_LEARN,
        {
            "project_id": project_id,
            "annotation_type": annotation_type,
            "family_id": family_id,
            "variant_id": variant_id,
            "device": choice.device,
            "params": dict(params or {}),
            "consent": consent,
            "origin": origin,
        },
    )
    return scheduler.submit(LEARN, run, project_id, job_params, lane=choice.device, resume=resume)
