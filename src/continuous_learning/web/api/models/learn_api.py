"""Routes of learning from examples: learn and suggest, model cards, the suggestions of an image, accept.

The routes are ``/api/projects/{id}/types/{annotation_type}/...``. A suggestion is a guess of a model kept in
the ``suggestions`` of the label of an image: it is never a label until a person accepts it (``confirmed``) or
corrects it (``corrected``). ``POST .../suggestions/{image_id}/review`` is the one write of a review for every
annotation type (accept, correct or reject, with the provenance copied from the stored suggestion) and
``POST .../suggestions/{image_id}/undo`` takes the last one back; ``.../accept`` is kept as an alias.
"""

from collections.abc import Mapping
from typing import Any

from fastapi import APIRouter, Request

from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import load_groups
from continuous_learning.data.media.exclusions import excluded_in
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    CLASSIFIER_TYPES,
    OBJECT_TYPES,
    SHAPE_TYPES,
)
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.anomaly import learn as anomaly_learn
from continuous_learning.ml.anomaly import learn_state as anomaly_state
from continuous_learning.ml.anomaly.choice import ANOMALY_FAMILY
from continuous_learning.ml.catalog.families import families_to_reinstall
from continuous_learning.ml.catalog.family_type import check_family_type, default_family
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.detection import derived
from continuous_learning.ml.detection.choice import is_detector
from continuous_learning.ml.detection.state import box_learn_state
from continuous_learning.ml.learning.advice import finetune_advice
from continuous_learning.ml.learning.learn import FAMILY_ID, submit_learn
from continuous_learning.ml.learning.memory_family import memory_family
from continuous_learning.ml.learning.state import LearnState, learn_state
from continuous_learning.ml.segmentation.derived import coverage, is_stale
from continuous_learning.ml.segmentation.state import is_segmenter, segment_learn_state
from continuous_learning.ml.versions.card_warnings import shown_warnings
from continuous_learning.ml.versions.data_state import data_changed, labels_fingerprint
from continuous_learning.ml.versions.model_export import is_exportable
from continuous_learning.ml.versions.models import lacks_model_files, list_cards, support_missing
from continuous_learning.ml.versions.versions import list_runs, read_current, run_of, suggesting_version
from continuous_learning.projects.project_models import ANOMALY, DETECTION
from continuous_learning.web.api.deps import (
    ACCEPTED,
    ComponentsDep,
    DevicesDep,
    FamiliesDep,
    ImagesDep,
    LabelsDep,
    SchedulerDep,
)
from continuous_learning.web.api.models.auto_learn_state import auto_out
from continuous_learning.web.api.models.learn_schemas import LearnIn, LearnStateOut, ModelsOut
from continuous_learning.web.api.projects.projects_api import TYPE_PATH
from continuous_learning.web.api.system.jobs_api import JobOut, job_out

router = APIRouter(prefix="/api")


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
        class_names=state.class_names,
        min_per_class=state.min_per_class,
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
        ``family_not_found`` or ``component_not_found``, 409 ``not_enough_examples``, ``nothing_new``,
        ``weights_consent_required``, ``component_not_installed`` or ``device_unavailable``, 422
        ``family_not_of_type``, ``family_not_memory``, ``type_not_available`` or ``invalid_request`` (a
        size the backbone does not offer, or ``params`` outside the anomaly type), 503
        ``ml_python_unavailable``.
        The anomaly type learns its bank (``ml/anomaly/learn.py``; ``family`` defaults to
        ``ano-anomalydino``, ``size`` is the ``resolution`` of the family; ``head`` and the orientation do
        not apply): 409 ``not_enough_normal`` without a Normal image, 422 ``family_not_trainable`` for a
        family that is not an anomaly family and ``family_params_invalid`` for a size it does not have.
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
    if body.params:  # only an anomaly family has parameters to change
        raise InvalidRequest("params")
    if annotation_type in CLASSIFIER_TYPES:
        check_family_type(families, body.family, annotation_type)  # a detector is a family of another type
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
        again=body.again,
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
    components: ComponentsDep,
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
        components: the component catalogue (which versions export).
        devices: the device probe (which families lack their extra).
        family: the family the person chose (anomaly only): the state asks the Normal images it needs, which
            is none for a family that works from prompts; an unknown family gives the default minimum.

    Returns:
        The cards, newest first (each with ``run``: the ``{job, seq}`` of the run that made it, and
        ``needs_reinstall``: its family lost its extra, so it cannot suggest until it is installed again;
        ``exportable``: it can be exported to ONNX (``ml/versions/model_export.py``); ``model_files_missing``:
        a file of its model is not in its folder (an archive imported without them), so it cannot suggest;
        ``data_changed``: the labels of the type changed since it learned;
        ``stale``: a version that derives boxes follows an older region version; ``warned`` and
        ``params_used``: the warnings it kept and the parameters they changed, ``card_warnings``), the
        state (examples, per class, whether it can learn now and how many came after the newest model) and
        the number of the current version, if one was chosen, and ``suggesting``, the version the
        suggestions on the images come from (None for none). For a type of boxes the examples per class are
        boxes (``unit`` ``boxes``), for polygons and masks objects (``unit`` ``objects``); for anomaly
        the state says what is missing (``reason`` ``need_normal`` or ``need_normal_for_suggestions``, with
        ``needed`` Normal images more). For a classification type the state has ``advice``: whether
        fine-tuning is recommended now (``ml/learning/advice.py``), and ``auto``: what learning again on its
        own is doing (``off``, ``counting``, ``queued``, ... see ``AutoOut``; None for boxes). For a type of
        boxes the state has ``derived``: ``{available, reason, model}`` (is ``det-derived-regions`` offered);
        for polygons and masks ``{model, reference, answered}``: how many images kept to measure the current
        detection version answered (``ml/segmentation/derived.py``, ``coverage``). For boxes and shapes it
        also has ``default_family``: the family a training uses when none is named.
    """
    if annotation_type in BOX_TYPES:
        state = box_learn_state(images, labels, project_id, annotation_type)
    elif annotation_type in SHAPE_TYPES:
        state = segment_learn_state(images, labels, project_id, annotation_type)
    elif annotation_type == ANOMALY:
        needed = (
            anomaly_state.minimum_normal(families.families[family]) if family in families.families else None
        )
        state = anomaly_state.learn_state(
            images,
            labels,
            project_id,
            annotation_type,
            anomaly_state.MIN_NORMAL_TO_LEARN if needed is None else needed,
        )
    else:
        state = learn_state(images, labels, project_id, annotation_type)
    project_dir = images.projects.path_of(project_id)
    stored = list_cards(project_dir, annotation_type)
    entries = open_entries(labels, project_id, annotation_type)
    advice = None
    if annotation_type in CLASSIFIER_TYPES:
        found = load_groups(project_dir)
        groups = {} if found is None else found.by_image
        advice = finetune_advice(project_dir, annotation_type, state.per_class, stored, entries, groups)
    source = (
        derived.availability(images.projects.get(project_id), project_dir, families, annotation_type)
        if annotation_type in BOX_TYPES
        else coverage(images, labels, project_id, annotation_type)
        if annotation_type in SHAPE_TYPES
        else None
    )
    cards = shown_cards(images, families, components, devices, project_id, annotation_type, stored, entries)
    return ModelsOut(
        models=list(reversed(cards)),
        state=state_out(state).model_copy(
            update={
                "advice": advice,
                "auto": auto_out(request, project_id, annotation_type),
                "derived": source,
                "default_family": default_family_of(images, families, devices, project_id, annotation_type)
                if annotation_type in OBJECT_TYPES
                else None,
            }
        ),
        current=read_current(project_dir, annotation_type),
        suggesting=suggesting_version(project_dir, annotation_type),
    )


def default_family_of(
    images: ImagesDep,
    families: FamiliesDep,
    devices: DevicesDep,
    project_id: str,
    annotation_type: str,
) -> str:
    """Give the family a training of boxes or shapes uses when the request names none.

    Args:
        images: the image store.
        families: the family catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type (boxes or shapes).

    Returns:
        The family id (``ml/catalog/family_type.default_family``).
    """
    source = (
        derived.availability(
            images.projects.get(project_id), images.projects.path_of(project_id), families, annotation_type
        )
        if annotation_type in BOX_TYPES
        else None
    )
    return default_family(
        families,
        devices.get(),
        annotation_type,
        bool(source and source["available"]),
        is_detector if annotation_type in BOX_TYPES else is_segmenter,
    )


def shown_cards(
    images: ImagesDep,
    families: FamiliesDep,
    components: ComponentsDep,
    devices: DevicesDep,
    project_id: str,
    annotation_type: str,
    stored: list[JsonObject],
    entries: Mapping[str, LabelEntry | None],
) -> list[dict[str, Any]]:
    """Add to each card what Models shows about it now.

    Args:
        images: the image store.
        families: the family catalogue.
        components: the component catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type.
        stored: the cards, oldest first.
        entries: image id to its label index entry now.

    Returns:
        The cards, oldest first, each with ``support_missing`` (how many of the images it learned from the
        project no longer has; None when the list was not kept), ``data_changed`` (the labels of the type
        changed since it learned; None when the card kept no fingerprint), ``run``, ``needs_reinstall``,
        ``exportable``, ``model_files_missing`` (a file of its model is not in its folder: an archive
        imported without them), ``source_stale``, ``stale`` and the warnings it kept.
    """
    project_dir = images.projects.path_of(project_id)
    project_types = images.projects.get(project_id).types
    known = images.active(project_id)
    made_by = run_of(list_runs(project_dir, annotation_type))
    reinstall = families_to_reinstall(families, devices.get())
    now = labels_fingerprint(entries, excluded_in(project_dir))
    cards = []
    for card in stored:
        cards.append(
            {
                **card,
                "support_missing": support_missing(project_dir, int(card["number"]), known),
                "data_changed": data_changed(card, now),
                "run": made_by.get(int(card["number"])),
                "needs_reinstall": card.get("family") in reinstall,
                "exportable": is_exportable(families, components, project_dir, annotation_type, card),
                "model_files_missing": lacks_model_files(project_dir, card),
                "source_stale": is_stale(project_dir, card, DETECTION in project_types),
                "stale": derived.stale(project_dir, families, card),
                **shown_warnings(card),
            }
        )
    return cards
