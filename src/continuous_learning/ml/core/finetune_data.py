"""The examples and answers of a fine-tuning: the entries it learns from and the guesses it writes."""

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path

import numpy as np

from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import TOP_KEPT
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.split import Split
from continuous_learning.ml.embeddings.heads import (
    LIKELY,
    UNCERTAIN,
    margin_calibration,
)
from continuous_learning.ml.measure.measure import measure

EVERYTHING = 10**9


LEVEL_RULE = "likely: softmax margin, threshold calibrated on the validation (heads.margin_calibration)"


def open_entries(labels: Labels, project_id: str, annotation_type: str) -> dict[str, LabelEntry | None]:
    """Read the label index entry of every image of a type.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.

    Returns:
        Image id to its entry (None for an image without a label file).
    """
    _, page = labels.list_images(project_id, "all", 0, EVERYTHING, annotation_type=annotation_type)
    return {record.id: entry for record, entry in page}


def unlabelled(entries: dict[str, LabelEntry | None]) -> list[str]:
    """List the images nobody labelled (the ones a model suggests for, the reference images among them).

    Args:
        entries: image id to label index entry.

    Returns:
        Their ids.
    """
    return [image_id for image_id, entry in entries.items() if entry is None or entry.class_id is None]


def items_of(
    images: Images, project_id: str, ids: list[str], support: dict[str, str] | None = None
) -> list[JsonObject]:
    """Describe images for a worker: id, path of the original and, for examples, the class.

    Args:
        images: the image store.
        project_id: the project.
        ids: the images.
        support: image id to class id, to add ``label``; None for images to predict.

    Returns:
        ``[{id, path}]`` or ``[{id, path, label}]``.
    """
    records = images.active(project_id)
    items: list[JsonObject] = []
    for image_id in ids:
        record = records.get(image_id)
        if record is None:
            continue
        item: JsonObject = {"id": image_id, "path": str(images.original_path(image_id, record.extension))}
        if support is not None:
            item["label"] = support[image_id]
        items.append(item)
    return items


def read_scores(folder: Path, name: str, classes: int) -> tuple[list[str], np.ndarray]:
    """Read the scores a worker wrote.

    Args:
        folder: the output folder.
        name: the file stem (``scores`` or ``validation``).
        classes: the number of classes.

    Returns:
        The image ids and float64 scores ``(n, classes)``; empty when the files are missing.

    Raises:
        DamagedFile: if the two files disagree.
    """
    ids_path, scores_path = folder / f"{name}.ids.json", folder / f"{name}.npy"
    if not ids_path.is_file() or not scores_path.is_file():
        return [], np.zeros((0, classes))
    ids = [str(item) for item in json.loads(ids_path.read_text(encoding="utf-8"))]
    scores = np.load(scores_path).astype(np.float64)
    if scores.shape != (len(ids), classes):
        raise DamagedFile(scores_path)
    return ids, scores


def guesses_from(
    ids: list[str], scores: np.ndarray, classes: list[str], threshold: float, number: int, run: str
) -> dict[str, JsonObject]:
    """Turn softmax scores into answers in the shape of a suggestion.

    Args:
        ids: the image of each row.
        scores: ``(n, classes)``.
        classes: the class ids of the columns.
        threshold: the margin from which an answer is Likely.
        number: the model number.
        run: the job that computed the scores.

    Returns:
        Image id to ``{class, score, level, margin, top, near, model, run}`` (``near`` is empty: a
        fine-tuned network has no examples to show).
    """
    answers: dict[str, JsonObject] = {}
    for row, image_id in enumerate(ids):
        order = np.argsort(-scores[row], kind="stable")
        best = float(scores[row, order[0]])
        margin = best - float(scores[row, order[1]]) if len(order) > 1 else best
        answers[image_id] = {
            "class": classes[int(order[0])],
            "score": round(best, 4),
            "level": LIKELY if margin >= threshold else UNCERTAIN,
            "margin": round(margin, 4),
            "top": [
                {"class": classes[int(i)], "score": round(float(scores[row, i]), 4)} for i in order[:TOP_KEPT]
            ],
            "near": [],
            "model": number,
            "run": run,
        }
    return answers


def rejected_by_image(entries: dict[str, LabelEntry | None]) -> dict[str, tuple[str, ...]]:
    """Give the classes a person rejected on each image, to count the levels as Label shows them.

    Args:
        entries: image id to label index entry.

    Returns:
        Image id to its rejected classes (images without any are left out).
    """
    return {
        image_id: entry.rejected
        for image_id, entry in entries.items()
        if entry is not None and entry.rejected
    }


def measure_answers(
    answers: dict[str, JsonObject],
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
    examples: Collection[str],
    classes: Sequence[str] = (),
) -> JsonObject:
    """Measure answers on the reference images (the ones that are in the evaluation).

    Args:
        answers: image id to answer.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.
        examples: the images the version learned from.
        classes: the classes of the version (each one is listed in the measure, see ``measure``).

    Returns:
        The measure of ``ml/measure/measure.py`` with ``without_answer``: reference images that got no answer,
        and ``similar_to_example``: reference images left out because their near-duplicate group holds an
        example (``ml/core/groups.kept_apart``).
    """
    truth, answered, levels, group_ids = [], [], [], []
    kept, left_out = kept_apart(entries, examples, groups)
    reference_total = 0
    for image_id, entry in kept.items():
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        reference_total += 1
        answer = answers.get(image_id)
        if answer is None:
            continue
        truth.append(entry.reference)
        answered.append(str(answer["class"]))
        levels.append(str(answer["level"]))
        group_ids.append(groups.get(image_id, image_id))
    result = measure(truth, answered, levels, group_ids, classes=classes)
    result["without_answer"] = reference_total - len(truth)
    result["similar_to_example"] = left_out
    return result


def calibrate_margin(
    out: Path, classes: Sequence[str], support: Mapping[str, str]
) -> tuple[float, dict[str, object]]:
    """Calibrate the margin from which an answer is Likely on the validation images.

    Args:
        out: the ``out`` folder of the worker.
        classes: the classes the worker learned, in the order of its scores.
        support: the class of each image it learned from (the validation ones give the truth).

    Returns:
        The margin threshold and how it was calibrated.
    """
    valid_ids, valid_scores = read_scores(out, "validation", len(classes))
    position = {name: index for index, name in enumerate(classes)}
    valid_y = np.array([position[support[image_id]] for image_id in valid_ids], dtype=np.int64)
    return margin_calibration(valid_scores, valid_y)


def train_inputs(
    images: Images,
    project_id: str,
    classes: Sequence[str],
    split: Split,
    support: dict[str, str],
    entries: dict[str, LabelEntry | None],
) -> JsonObject:
    """Give the worker the images to train on, to validate on and to predict for.

    Args:
        images: the image store.
        project_id: the project.
        classes: the classes it learns.
        split: the train and validation images.
        support: the class of each image it learns from.
        entries: the label entries of the type, to find the unlabelled images.

    Returns:
        ``{classes, train, validation, predict}``.
    """
    return {
        "classes": classes,
        "train": items_of(images, project_id, split.train, support),
        "validation": items_of(images, project_id, split.validation, support),
        "predict": items_of(images, project_id, unlabelled(entries)),
    }
