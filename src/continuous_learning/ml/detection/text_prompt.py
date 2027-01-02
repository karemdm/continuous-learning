"""The ``text_prompt`` job: box suggestions from a text per class with OWLv2, for the images a person chose.

No version answers: the boxes come from the pinned OWLv2 component and the texts, so each suggestion keeps
``model: null`` and names what answered in ``prompt`` (``{component, variant, text}``; ``labeling/boxes``). A
text has no labelled support to calibrate a Likely threshold on, so every box is Uncertain, with its score.

1. **Files.** The weights of the variant and the two tokenizer files are downloaded when they are not cached,
   only with consent (``text_files.py``, ``catalog/weights.py``).
2. **Worker.** ``ml/workers/owl_text.py`` scores every patch of each image against the texts.
3. **Suggestions.** The boxes from ``MIN_SCORE`` up go through NMS per class and the cap per image
   (``clean_boxes``), an Uncertain box mostly inside a better one of its class is left out
   (``drop_contained``), and they join the suggestions of the chosen images nobody labelled
   (``add_text_boxes_many``: the suggestions of a version stay, an earlier box from a text of the same class
   is replaced, rejected boxes stay rejected). An image where the text finds no box is left as it was. On the
   frames of a video the suggestions are then linked into tracks (``link_suggestion_tracks``).

A request for the same images and texts as a job of the project already waiting or running follows that job
instead of queuing it twice; any other request is queued as its own job.
"""

import hashlib
import json
import shutil
from functools import partial
from pathlib import Path

from continuous_learning.core.download import DownloadCancelled
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import SUGGEST, announce, download_progress
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.core.threads import cpu_threads
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.filters import ensure_box_type
from continuous_learning.labeling.classes.review import UNCERTAIN
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.catalog.components import Components, check_installed
from continuous_learning.ml.catalog.weights import ensure_weights, require_consent_all
from continuous_learning.ml.core.finetune_data import items_of, open_entries
from continuous_learning.ml.core.protocol import PROTOCOL_VERSION
from continuous_learning.ml.core.resume import drop_run
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.core.runner import run_worker
from continuous_learning.ml.detection.box_predictions import (
    DEFAULT_NMS_IOU,
    PredictedBox,
    clean_boxes,
    drop_contained,
)
from continuous_learning.ml.detection.state import predicted, to_suggest
from continuous_learning.ml.detection.text_files import default_owl_text, text_parts
from continuous_learning.ml.envs.devices import AUTO, CPU, DeviceProbe, resolve_device
from continuous_learning.paths import WORKERS_DIR
from continuous_learning.projects.project_models import DETECTION, require_type

TEXT_PROMPT = "text_prompt"
RESUME_TEXT_PROMPT = (
    "detection.text_prompt"  # how ``resume_text_prompt`` is named in the ``Resume`` of its job
)
WORKER = WORKERS_DIR / "owl_text.py"
OPERATION = "suggest_text"
BOXES_FILE = "boxes.jsonl"
MIN_SCORE = 0.1  # the least score kept; the review cutoff shows the boxes from a higher one
TEXT_MAX = 200
PROMPT = "prompt"


def work_key(image_ids: list[str], texts: dict[str, str]) -> str:
    """Name the work of a request, so that only a request for the same images and texts follows its job.

    Args:
        image_ids: the chosen images (their order does not matter).
        texts: class id to its text, as ``chosen_texts`` keeps them.

    Returns:
        A short hex digest of the images and the texts.
    """
    work = json.dumps({"images": sorted(set(image_ids)), "texts": texts}, sort_keys=True)
    return hashlib.sha256(work.encode("utf-8")).hexdigest()[:16]


def chosen_texts(classes: list[str], texts: dict[str, str]) -> dict[str, str]:
    """Keep the texts of the classes of the type, in the order of the classes, without the empty ones.

    Args:
        classes: the class ids of the type.
        texts: class id to its text.

    Returns:
        Class id to its text, with outer spaces removed.

    Raises:
        InvalidRequest: if a text names a class the type does not have, is longer than ``TEXT_MAX``, or no
            class has a text.
    """
    unknown = [class_id for class_id in texts if class_id not in classes]
    if unknown:
        raise InvalidRequest("texts")
    kept = {class_id: texts[class_id].strip() for class_id in classes if texts.get(class_id, "").strip()}
    if not kept or any(len(text) > TEXT_MAX for text in kept.values()):
        raise InvalidRequest("texts")
    return kept


def prompt_spec(
    job_id: str, parts: tuple[tuple[Component, Variant], ...], files: list[Path | None], device: str
) -> JsonObject:
    """Write down the network and the files the worker needs (the inputs are added by the caller).

    Args:
        job_id: the job id.
        parts: the weights of the variant, then the two tokenizer files.
        files: their cached files, in the same order.
        device: the device id.

    Returns:
        The spec without ``inputs`` and ``out_dir``.
    """
    component, variant = parts[0]
    config = component.variant_config(variant)
    detector = {
        "id": component.id,
        "variant": variant.id,
        "size": int(config.pop("resolution", component.preprocessing["size"])),
        "config": config,
        "mean": component.preprocessing["mean"],
        "std": component.preprocessing["std"],
        "interpolation": component.preprocessing["interpolation"],
        "weights": str(files[0]),
    }
    return {
        "protocol": PROTOCOL_VERSION,
        "job": job_id,
        "op": OPERATION,
        "family": f"text-{component.id}",
        "family_version": 1,
        "worker": str(WORKER),
        "device": device,
        "threads": cpu_threads() if device == CPU else 0,
        "seed": 0,
        "params": {},
        "component": {"detector": detector, "vocab": str(files[1]), "merges": str(files[2])},
    }


def prompt_answers(
    boxes: dict[str, list[PredictedBox]], texts: dict[str, str], variant: str, run: str
) -> dict[str, JsonObject]:
    """Turn the boxes of the worker into the answers of the images: Uncertain, with the text of their class.

    Args:
        boxes: image id to its boxes, before threshold and NMS.
        texts: class id to its text.
        variant: the OWLv2 variant.
        run: the job.

    Returns:
        Image id to ``{boxes: [{class, bbox, score, level, prompt}], model: None, run}``.
    """
    answers: dict[str, JsonObject] = {}
    for image_id, found in boxes.items():
        kept = drop_contained(clean_boxes(found, MIN_SCORE, DEFAULT_NMS_IOU), float("inf"))
        answers[image_id] = {
            "boxes": [
                {
                    **item.to_json(),
                    "level": UNCERTAIN,
                    PROMPT: {
                        "component": default_owl_text().component,
                        "variant": variant,
                        "text": texts[item.class_id],
                    },
                }
                for item in kept
            ],
            "model": None,
            "run": run,
        }
    return answers


def run_text_prompt(
    images: Images,
    labels: Labels,
    python: Path,
    project_id: str,
    annotation_type: str,
    parts: tuple[tuple[Component, Variant], ...],
    request: JsonObject,
    context: JobContext,
) -> JsonObject:
    """Run the job (the function the scheduler calls).

    Args:
        images: the image store.
        labels: the label store.
        python: the ML Python.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        parts: the weights of the variant, then the two tokenizer files.
        request: ``{image_ids, texts, device, consent}``.
        context: the job context.

    Returns:
        ``{status, chosen, predicted, suggested, empty, labeled}``: ``suggested`` counts the images that got
        at least one box, ``empty`` those where the text found none (left as they were) and ``labeled`` the
        chosen images left as they were because a person labelled them.
    """
    chosen = [str(image_id) for image_id in request["image_ids"]]
    open_ids = set(to_suggest(open_entries(labels, project_id, annotation_type)))
    targets = [image_id for image_id in dict.fromkeys(chosen) if image_id in open_ids]
    result: JsonObject = {"status": "done", "chosen": len(chosen), "predicted": 0, "suggested": 0, "empty": 0}
    result["labeled"] = len(set(chosen)) - len(targets)
    if not targets:
        return result
    root = images.projects.workspace.root
    progress = download_progress(context)
    try:
        files = [
            ensure_weights(root, component, variant, bool(request["consent"]), progress, context.cancelled)
            for component, variant in parts
        ]
    except DownloadCancelled:
        return {**result, "status": "cancelled"}
    texts: dict[str, str] = dict(request["texts"])
    folder = run_dir(root, context.job_id)
    spec = prompt_spec(context.job_id, parts, files, str(request["device"]))
    spec["out_dir"] = str(folder / "out")
    spec["inputs"] = {
        "classes": list(texts),
        "texts": list(texts.values()),
        "predict": items_of(images, project_id, targets),
        "min_score": MIN_SCORE,
    }
    folder.mkdir(parents=True, exist_ok=True)
    outcome = run_worker(python, spec, folder, context)
    if outcome.cancelled:
        drop_run(folder, context)  # a job that goes on keeps the images its worker finished
        return {**result, "status": "cancelled"}
    boxes = predicted(folder / "out", BOXES_FILE, list(texts), images, project_id, targets)
    shutil.rmtree(folder, ignore_errors=True)
    answers = prompt_answers(boxes, texts, parts[0][1].id, context.job_id)
    announce(context, SUGGEST)
    written = labels.add_text_boxes_many(project_id, iter(answers.items()), annotation_type=annotation_type)
    if written:
        labels.link_suggestion_tracks(project_id, annotation_type=annotation_type)  # frames of a video
    return {**result, "predicted": len(answers), "suggested": written, "empty": len(targets) - written}


def submit_text_prompt(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    components: Components,
    devices: DeviceProbe,
    project_id: str,
    annotation_type: str = DETECTION,
    *,
    image_ids: list[str],
    texts: dict[str, str],
    variant_id: str | None = None,
    device: str = AUTO,
    consent: bool = False,
) -> Job:
    """Queue the suggestions by text for the chosen images, or follow the job already waiting or running.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        components: the catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        image_ids: the chosen images (those a person labelled are left as they are).
        texts: class id to its text; a class with an empty text is not looked for.
        variant_id: the OWLv2 variant, or None for the default of the device.
        device: ``auto`` or a device id.
        consent: whether the person agreed to download the files.

    Returns:
        The ``text_prompt`` job; its ``device`` is the resolved device.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
        InvalidRequest: if no image is chosen, or the texts are not valid (``chosen_texts``).
        ComponentNotFound: if the variant does not exist.
        DeviceUnavailable: if the device was not detected.
        ComponentNotInstalled: if the ML Python lacks a module of OWLv2.
        WeightsConsentRequired: if files must be downloaded and ``consent`` is false.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    ensure_box_type(annotation_type)
    if not image_ids:
        raise InvalidRequest("image_ids")
    kept = chosen_texts([item.id for item in project.classes_of(annotation_type)], texts)
    probe = devices.get()
    resolved = resolve_device(device, probe)
    parts = text_parts(components, default_owl_text(), variant_id, resolved)
    check_installed(parts[0][0], probe)
    require_consent_all(scheduler.workspace.root, list(parts), consent)
    request = {"image_ids": list(image_ids), "texts": kept, "device": resolved, "consent": consent}
    run = partial(
        run_text_prompt, images, labels, devices.python, project_id, annotation_type, parts, request
    )
    params = {
        "type": annotation_type,
        "variant": parts[0][1].id,
        "device": resolved,
        "images": len(image_ids),
        "work": work_key(image_ids, kept),
    }
    resume = Resume(
        RESUME_TEXT_PROMPT,
        {
            "project_id": project_id,
            "annotation_type": annotation_type,
            "image_ids": list(image_ids),
            "texts": kept,
            "variant_id": parts[0][1].id,
            "device": resolved,
            "consent": consent,
        },
    )
    return scheduler.submit_once(
        TEXT_PROMPT, run, project_id, params, lane=resolved, resume=resume, same={"work": params["work"]}
    )


def resume_text_prompt(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    components: Components,
    devices: DeviceProbe,
    *,
    project_id: str,
    annotation_type: str,
    image_ids: list[str],
    texts: dict[str, str],
    variant_id: str,
    device: str,
    consent: bool,
) -> Job:
    """Make the suggestions by text again after a restart or a cancel.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        components: the catalogue.
        devices: the device probe.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        image_ids: the chosen images.
        texts: class id to its text.
        variant_id: the OWLv2 variant.
        device: the device it ran on.
        consent: whether downloading the files was allowed.

    Returns:
        The job, made again with its id (``Scheduler.remakes``).
    """
    return submit_text_prompt(
        scheduler,
        images,
        labels,
        components,
        devices,
        project_id,
        annotation_type,
        image_ids=image_ids,
        texts=texts,
        variant_id=variant_id,
        device=device,
        consent=consent,
    )
