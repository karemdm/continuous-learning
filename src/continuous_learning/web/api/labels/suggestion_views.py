"""What a screen shows of a suggestion: the live one, the likely boxes of a version, the images in scope."""

from pathlib import Path
from typing import Any

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import DamagedFile, TypeNotAvailable
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.accept import pending_pool
from continuous_learning.labeling.boxes.boxes import track_of
from continuous_learning.labeling.boxes.review import PROMPT, standing_rejections
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    IMAGE_CLASS_TYPES,
    SHAPE_TYPES,
)
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.classes.review import rejected_classes, rejected_none
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.learning.likely import likely_calibration
from continuous_learning.ml.versions.models import read_card
from continuous_learning.projects.project_models import ANOMALY
from continuous_learning.web.api.deps import LabelsDep, TasksDep
from continuous_learning.web.api.labels.mask_suggestions import (
    live_masks,
    rejected_count,
    version_gives_scores,
)
from continuous_learning.web.api.labels.suggestion_schemas import (
    BoxLikelyOut,
    BoxSuggestionOut,
    ReviewSet,
    SuggestionOut,
)
from continuous_learning.web.api.models.learn_schemas import NearOut, TopOut

# the types whose suggestions a scope can count, sample and accept
SCOPE_TYPES = BOX_TYPES | SHAPE_TYPES | IMAGE_CLASS_TYPES
SCOPE_NAMES = ", ".join(sorted(SCOPE_TYPES))  # what ``type_not_available`` names for another type
ANOMALY_THRESHOLD = 0.5  # the threshold of a version on the scale of its anomaly score (``map_values``)


def require_scope_type(annotation_type: str) -> None:
    """Refuse a type whose suggestions a scope cannot count, sample and accept.

    Args:
        annotation_type: the annotation type.

    Raises:
        TypeNotAvailable: if the type is not of boxes, of polygons and masks, or of a class of the image.
    """
    if annotation_type not in SCOPE_TYPES:
        raise TypeNotAvailable(annotation_type, SCOPE_NAMES)


def likely_of(project_dir: Path, number: int | None) -> BoxLikelyOut | None:
    """Give the calibration of Likely of a version of boxes, as the screen shows it.

    Args:
        project_dir: the project folder.
        number: the version, or None.

    Returns:
        Its status and what is missing; None without a version or a calibration on its card.
    """
    found = likely_calibration(project_dir, number)
    return None if found is None else BoxLikelyOut(**found)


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
    if record.reference_hidden(include_reference):
        return None
    return dict(record.suggestions[0])


def shown_score(guess: dict[str, Any], normal: str | None) -> float | None:
    """Give the model score a screen shows beside the level of a suggestion (never a probability).

    Args:
        guess: the live suggestion of the image.
        normal: the id of the Normal class in the anomaly type, None in another type.

    Returns:
        The score of the first class (of the suggested set with several classes per image); in the anomaly
        type how different from Normal the image is, 0 to 1; None when the suggestion has no score.
    """
    ranked = guess["classes"] if "classes" in guess else guess.get("top", [])
    if normal is None:
        return float(ranked[0]["score"]) if ranked else None
    side = next((item for item in ranked if item["class"] != normal), None)
    if side is not None:
        return round(float(side["score"]), 4)
    return next((round(1.0 - float(item["score"]), 4) for item in ranked), None)


def anomaly_threshold(project_dir: Path, number: int | None) -> float | None:
    """Give the threshold of an anomaly version on the scale of the score a screen shows.

    Args:
        project_dir: the project folder.
        number: the version, or None.

    Returns:
        ``ANOMALY_THRESHOLD`` when the version has a threshold, None without one or when its card cannot be
        read.
    """
    if number is None:
        return None
    try:
        levels = read_card(project_dir, number).get("levels")
    except (DamagedFile, OSError):
        return None
    return ANOMALY_THRESHOLD if isinstance(levels, dict) and levels.get("threshold") is not None else None


def likely_from_of(project_dir: Path, number: int | None) -> float | None:
    """Give the score from which a version of boxes, masks or regions calls a suggestion Likely.

    Args:
        project_dir: the project folder.
        number: the version, or None.

    Returns:
        The score, or None without a version, without a calibration that reaches Likely or when its card
        cannot be read.
    """
    if number is None:
        return None
    try:
        levels = read_card(project_dir, number).get("levels")
    except (DamagedFile, OSError):
        return None
    found = levels.get("likely_from") if isinstance(levels, dict) else None
    if not isinstance(found, int | float) or isinstance(found, bool):
        return None
    return float(found) if 0.0 <= found <= 1.0 else None


def anomaly_of(
    labels: Labels, project_id: str, annotation_type: str, record: LabelRecord
) -> tuple[str | None, float | None] | None:
    """Give what the score of an anomaly suggestion is read with: the Normal class and the threshold.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        record: the label of the image.

    Returns:
        The id of the Normal class and the threshold of the version that suggested (``anomaly_threshold``);
        None in another type.
    """
    if annotation_type != ANOMALY:
        return None
    classes = labels.projects.get(project_id).classes_of(annotation_type)
    normal = next((item.id for item in classes if item.reserved), None)
    model = record.suggestions[0].get("model") if record.suggestions else None
    number = model if isinstance(model, int) else None
    return normal, anomaly_threshold(labels.projects.path_of(project_id), number)


def top_out(items: list[dict[str, Any]], blind: bool) -> list[TopOut]:
    """Turn ranked classes into their JSON shape.

    Args:
        items: the classes with their scores, best first.
        blind: True on an image kept to measure: the scores are left out.

    Returns:
        The classes, each with its score or null.
    """
    return [TopOut(class_id=item["class"], score=None if blind else item["score"]) for item in items]


def suggestion_out(
    record: LabelRecord,
    images: Images,
    project_id: str,
    include_reference: bool = False,
    anomaly: tuple[str | None, float | None] | None = None,
) -> SuggestionOut:
    """Turn the suggestion of an image into its JSON shape (examples that left the project are dropped).

    Args:
        record: the label of the image.
        images: the image store.
        project_id: the project.
        include_reference: True to give the guess of an image whose reference no person has seen.
        anomaly: in the anomaly type, the id of the Normal class and the threshold of the version
            (``anomaly_threshold``); None in another type.

    Returns:
        The response model; ``rejected`` lists only the rejections that still stand (not the forgotten ones),
        as the image list does. On an image kept to measure every score is null.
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
    blind = record.reference_hidden()
    normal, threshold = anomaly if anomaly is not None else (None, None)
    return SuggestionOut(
        image_id=record.image_id,
        has_suggestion=True,
        model=guess.get("model"),
        class_id=guess.get("class"),
        level=guess.get("level"),
        top=top_out(guess.get("top", []), blind),
        near=[
            NearOut(image_id=item["image"], class_id=item["class"], similarity=item["similarity"])
            for item in guess.get("near", [])
            if item["image"] in known
        ],
        rev=record.rev,
        run=guess.get("run"),
        rejected=[str(name) for name in guess.get("rejected", []) if name in standing],
        classes=None if "classes" not in guess else top_out(guess["classes"], blind),
        rejected_none=bool(guess.get("rejected_none")) and rejected_none(record.rejected_suggestions),
        score=None if blind else shown_score(guess, normal),
        threshold=None if blind else threshold,
    )


def text_of(item: dict[str, Any]) -> str | None:
    """Give the text a suggested box was found from.

    Args:
        item: the stored suggestion.

    Returns:
        The text, or None for a box of a version.
    """
    prompt = item.get(PROMPT)
    return str(prompt["text"]) if isinstance(prompt, dict) and prompt.get("text") is not None else None


def box_suggestion_out(record: LabelRecord, include_reference: bool = False) -> SuggestionOut:
    """Turn the suggested boxes of an image into their JSON shape (``boxes``, in review order).

    Args:
        record: the label of the image in an annotation type of boxes.
        include_reference: True to give the boxes of an image whose reference no person has seen.

    Returns:
        The response model: ``has_suggestion`` is true when at least one box waits for an answer, ``model``
        and ``run`` are those of the first one (each box gives its own ``run``); ``rejected_boxes`` counts the
        ones a person refused before and did not forget.
        An image kept to measure that nobody has seen gives none unless ``include_reference``, and then
        without their scores.
    """
    held = record.reference_hidden(include_reference)
    blind = record.reference_hidden()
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
                score=None if blind else float(item["score"]),
                level=str(item["level"]),
                check=bool(item.get("check")),
                track=track_of(item),
                run=None if item.get("run") is None else str(item["run"]),
                text=text_of(item),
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
    model = first.get("model") if isinstance(first.get("model"), int) else None
    return SuggestionOut(
        image_id=record.image_id,
        has_suggestion=bool(shown),
        model=model,
        class_id=None,
        level=first.get("level"),
        top=[],
        near=[],
        rev=record.rev,
        run=first.get("run"),
        masks=shown,
        rejected_masks=rejected_count(record),
        provides_scores=version_gives_scores(project_dir, model) if shown else None,
    )


def scope_pool(
    labels: LabelsDep,
    tasks: TasksDep,
    project_id: str,
    annotation_type: str,
    task: int | None,
    job: int | None,
) -> list[tuple[str, tuple[dict[str, Any], ...]]]:
    """Read the suggestions of the images pending review in a project, task or job (see ``pending_pool``).

    Args:
        labels: the label store.
        tasks: the task store.
        project_id: the project.
        annotation_type: the annotation type (of boxes, of polygons and masks, or of a class of the image).
        task: the task, or None for the whole project.
        job: the job of the task, or None.

    Returns:
        ``[(image_id, suggestions)]``.

    Raises:
        TypeNotAvailable: if the type is not of boxes, of polygons and masks, or of a class of the image.
        InvalidRequest: if ``job`` comes without ``task``.
    """
    require_scope_type(annotation_type)
    if job is not None and task is None:
        raise InvalidRequest("job")
    only = None if task is None else tasks.image_ids(project_id, task, job)
    return pending_pool(labels, project_id, annotation_type, only)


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
