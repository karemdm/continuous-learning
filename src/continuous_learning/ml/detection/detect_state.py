"""The boxes of a detection learning: what it can learn from, and the suggestions and checks it writes."""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from continuous_learning.core.errors_ml import (
    NotEnoughExamples,
)
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.box_review import contradicting
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.catalog.families import (
    Family,
)
from continuous_learning.ml.core.train_run import TrainRun
from continuous_learning.ml.detection.box_data import (
    BoxSupport,
    trainable_boxes,
)
from continuous_learning.ml.detection.box_levels import (
    level_of,
)
from continuous_learning.ml.detection.box_predictions import (
    PredictedBox,
    clean_boxes,
    drop_contained,
    read_boxes,
)
from continuous_learning.ml.detection.detect_choice import MIN_CLASSES, DetectChoice
from continuous_learning.ml.embeddings.heads import LIKELY, UNCERTAIN
from continuous_learning.ml.learning.learn import BOXES_UNIT, LearnState
from continuous_learning.ml.versions.models import (
    list_cards,
)


def box_support(labels: Labels, project_id: str, annotation_type: str, family: Family) -> BoxSupport:
    """Read the examples a detection family learns from, refusing too few.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        family: the family (its ``needs.min_per_class``).

    Returns:
        The examples of the classes with enough boxes.

    Raises:
        NotEnoughExamples: if no class has ``needs.min_per_class`` boxes.
    """
    minimum = int(family.needs.get("min_per_class", 1))
    support = trainable_boxes(labels.box_dataset(project_id, annotation_type=annotation_type), minimum)
    if len(support.classes) < MIN_CLASSES:
        raise NotEnoughExamples(len(support.classes), MIN_CLASSES, minimum)
    return support


def box_learn_state(images: Images, labels: Labels, project_id: str, annotation_type: str) -> LearnState:
    """Say whether a type of boxes can learn: its boxes per class and how far it is from its last version.

    A class is ready with one box (the least of any detection family: each family asks for more with
    ``needs.min_per_class``, which the picker checks); one ready class is enough to learn.

    Args:
        images: the image store (it knows the project folder).
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.

    Returns:
        The state, with ``unit`` ``boxes``: ``per_class`` counts the boxes of the support and ``support`` its
        images.

    Raises:
        ProjectNotFound: if the project does not exist.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not a set of boxes.
    """
    view = labels.box_dataset(project_id, annotation_type=annotation_type)
    project = images.projects.get(project_id)
    counts = Counter(str(item["class"]) for line in view for item in line["objects"])
    per_class = {item.id: counts.get(item.id, 0) for item in project.classes_of(annotation_type)}
    ready = sum(1 for count in per_class.values() if count > 0)
    cards = list_cards(images.projects.path_of(project_id), annotation_type)
    last = cards[-1] if cards else None
    learned = 0 if last is None else int(last["support"]["n"])
    return LearnState(
        support=len(view),
        per_class=per_class,
        classes_ready=ready,
        can_learn=ready >= MIN_CLASSES,
        latest=None if last is None else int(last["number"]),
        new_since_last=0 if last is None else max(0, len(view) - learned),
        unit=BOXES_UNIT,
        min_classes=MIN_CLASSES,
    )


def to_suggest(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images nobody labelled in the type (the reference images among them).

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids.
    """
    return [image_id for image_id, entry in entries.items() if entry is None or not entry.labeled]


def to_check(entries: Mapping[str, LabelEntry | None]) -> list[str]:
    """List the images a person marked as having no object, which a new version checks.

    Args:
        entries: image id to label index entry.

    Returns:
        The ids of the images with no box that are marked complete or have a class marked absent.
    """
    return [
        image_id
        for image_id, entry in entries.items()
        if entry is not None and not entry.boxes and (entry.complete or bool(entry.absent))
    ]


def found_checks(answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]) -> int:
    """Count the images marked as having no object where a version found a box that contradicts the mark.

    Args:
        answers: image id to the answer of the version on the images to check.
        entries: image id to label index entry.

    Returns:
        How many images have at least one such box.
    """
    found = 0
    for image_id, answer in answers.items():
        entry = entries.get(image_id)
        if entry is not None and contradicting(answer["boxes"], entry.complete, entry.absent):
            found += 1
    return found


def predicted(
    folder: Path, name: str, classes: Sequence[str], images: Images, project_id: str, ids: Sequence[str]
) -> dict[str, list[PredictedBox]]:
    """Read a prediction file of the worker, checked against the images it was asked for.

    Args:
        folder: the output folder.
        name: the file name.
        classes: the class ids of the job.
        images: the image store.
        project_id: the project.
        ids: the images the worker was asked to predict.

    Returns:
        Image id to its boxes (before threshold and NMS).
    """
    records = images.load(project_id)
    sizes = {
        image_id: (records[image_id].width, records[image_id].height)
        for image_id in ids
        if image_id in records
    }
    return read_boxes(folder / name, classes, sizes)


def clean_all(
    boxes: Mapping[str, Sequence[PredictedBox]], choice: DetectChoice
) -> dict[str, list[PredictedBox]]:
    """Apply the score threshold and NMS of a training choice to the boxes of every image.

    Args:
        boxes: image id to its boxes, before threshold and NMS.
        choice: the training choice (its tuned score threshold and NMS IoU).

    Returns:
        Image id to the boxes kept, best first.
    """
    return {
        image_id: clean_boxes(found, choice.score_threshold, choice.nms_iou)
        for image_id, found in boxes.items()
    }


def answers_from(
    boxes: Mapping[str, Sequence[PredictedBox]], choice: DetectChoice, threshold: float, number: int, run: str
) -> dict[str, JsonObject]:
    """Turn predicted boxes into the answers of a version (the shape of the suggestions of an image).

    Args:
        boxes: image id to its boxes after NMS.
        choice: the training choice (its score threshold).
        threshold: the score from which a box is Likely.
        number: the version.
        run: the job that predicted.

    Returns:
        Image id to ``{boxes: [{class, bbox, score, level}], model, run}``; an Uncertain box mostly inside a
        better box of its class is left out (``drop_contained``).
    """
    answers: dict[str, JsonObject] = {}
    for image_id, found in boxes.items():
        kept = drop_contained(clean_boxes(found, choice.score_threshold, choice.nms_iou), threshold)
        answers[image_id] = {
            "boxes": [{**item.to_json(), "level": level_of(item.score, threshold)} for item in kept],
            "model": number,
            "run": run,
        }
    return answers


def level_counts(
    answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]
) -> dict[str, int]:
    """Count the suggested boxes per level, the ones a person can review.

    The one rule of the numbers of a version (its card, Runs and a job result): the boxes of the images kept
    to measure are left out, because Label hides them until the person has labelled the image.

    Args:
        answers: image id to answer.
        entries: image id to label index entry.

    Returns:
        ``{likely, uncertain}``.
    """
    levels = Counter(
        str(item["level"])
        for image_id, answer in answers.items()
        if not held_back(entries.get(image_id))
        for item in answer["boxes"]
    )
    return {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)}


def held_back(entry: LabelEntry | None) -> bool:
    """Tell whether an image is kept to measure, so its suggested boxes are not shown.

    Args:
        entry: the label index entry of the image, or None.

    Returns:
        True when the image is part of the reference evaluation.
    """
    return entry is not None and entry.in_evaluation


def reviewable_images(answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None]) -> int:
    """Count the images with at least one suggested box that a person can review.

    Args:
        answers: image id to answer.
        entries: image id to label index entry.

    Returns:
        How many images are not kept to measure and have a box.
    """
    return sum(
        1 for image_id, answer in answers.items() if answer["boxes"] and not held_back(entries.get(image_id))
    )


@dataclass
class DetectRun(TrainRun):
    """The state of a detection training: what the shared run keeps, and what only boxes need.

    Attributes:
        checks: the images marked as having no object, to check.
        started_from: the version a family that trains starts from, or None.
        boxes: the boxes of the images to suggest and to check, as the worker found them.
        checked: the boxes of the validation images.
        held_out: the boxes of the support images scored without themselves.
        nms: the boxes to suggest, after NMS.
        to_recheck: the boxes of the images to check, after NMS.
        rechecked: the answers for the images to check.
        levels: how many boxes are in each level.
        target: the weights folder of the version.
    """

    checks: list[str] = field(init=False)
    started_from: int | None = field(init=False, default=None)
    boxes: dict[str, list[PredictedBox]] = field(init=False)
    checked: dict[str, list[PredictedBox]] = field(init=False)
    held_out: dict[str, list[PredictedBox]] = field(init=False)
    nms: dict[str, list[PredictedBox]] = field(init=False)
    to_recheck: dict[str, list[PredictedBox]] = field(init=False)
    rechecked: dict[str, JsonObject] = field(init=False)
    levels: dict[str, int] = field(init=False)
    target: Path = field(init=False)
