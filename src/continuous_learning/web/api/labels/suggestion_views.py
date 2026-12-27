"""What a screen shows of a suggestion: the live one, the likely boxes of a version, the images in scope."""

from pathlib import Path
from typing import Any

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_labels import InvalidRequest
from continuous_learning.core.errors_projects import TypeNotAvailable
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.boxes.accept import pending_pool
from continuous_learning.labeling.boxes.review import standing_rejections
from continuous_learning.labeling.classes.constants import (
    BOX_TYPES,
    IMAGE_CLASS_TYPES,
    SHAPE_TYPES,
)
from continuous_learning.labeling.classes.records import LabelRecord
from continuous_learning.labeling.classes.review import rejected_classes, rejected_none
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.learning.likely import likely_calibration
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
        classes=None
        if "classes" not in guess
        else [TopOut(class_id=item["class"], score=item["score"]) for item in guess["classes"]],
        rejected_none=bool(guess.get("rejected_none")) and rejected_none(record.rejected_suggestions),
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
    held = record.reference_hidden(include_reference)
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
