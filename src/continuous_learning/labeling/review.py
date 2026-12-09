"""What the answers to suggested boxes and masks share: the block they edit and how an answer is taken back.

``boxes/box_review.py`` and ``shapes/mask_answer.py`` read and write the same block of a label
(``AnswerBlock``), order its suggestions the same way (``suggestion_rank``), start the ``from`` of an accepted
object with the same fields (``seen_origin``) and take back a rejection the same way
(``withdraw_rejection``).
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace

from continuous_learning.core.errors_ml import NothingToUndo
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN

LEVEL_ORDER: dict[str, int] = {UNCERTAIN: 0, LIKELY: 1}


@dataclass(frozen=True)
class AnswerBlock:
    """What a review of suggestions reads and writes in the detection or segmentation block of a label.

    Attributes:
        objects: the objects of the label (boxes and other kinds).
        suggestions: the live suggestions.
        rejected_suggestions: the suggestions a person refused.
        absent: the classes marked "not here".
        complete: the ``complete`` mark of the image.
    """

    objects: tuple[JsonObject, ...]
    suggestions: tuple[JsonObject, ...]
    rejected_suggestions: tuple[JsonObject, ...]
    absent: tuple[str, ...] = ()
    complete: bool = False


def suggestion_rank(item: JsonObject) -> tuple[int, float]:
    """Give the place of a suggestion among those of its image (lower first).

    Args:
        item: the suggestion.

    Returns:
        Uncertain before Likely (any other level last), then the higher score first.
    """
    return LEVEL_ORDER.get(str(item.get("level")), len(LEVEL_ORDER)), -float(item.get("score") or 0.0)


def seen_origin(guess: JsonObject) -> JsonObject:
    """Give the first fields of the ``from`` of an object made from a suggestion: what the person saw.

    Args:
        guess: the suggestion.

    Returns:
        ``{model, run, level, class, score}``.
    """
    return {
        "model": guess.get("model"),
        "run": guess.get("run"),
        "level": guess.get("level"),
        "class": guess.get("class"),
        "score": guess.get("score"),
    }


def restore_suggestion(
    block: AnswerBlock, restored: JsonObject, objects: Sequence[JsonObject] | None = None
) -> AnswerBlock:
    """Put a suggestion back among the live ones, in its place, and optionally replace the objects.

    Args:
        block: the block now.
        restored: the suggestion to put back.
        objects: the objects after the answer is taken back; ``None`` keeps them as they are.

    Returns:
        The block with the suggestion back.
    """
    suggestions = tuple(sorted((*block.suggestions, restored), key=suggestion_rank))
    if objects is None:
        return replace(block, suggestions=suggestions)
    return replace(block, objects=tuple(objects), suggestions=suggestions)


def withdraw_rejection(block: AnswerBlock, unit: str) -> AnswerBlock:
    """Take back the rejection of a suggestion: it returns to the live ones without ``rejected_at``.

    Args:
        block: the block now.
        unit: the id of the suggestion that was rejected.

    Returns:
        The block with the suggestion back.

    Raises:
        NothingToUndo: if the rejection is gone.
    """
    back = next((item for item in reversed(block.rejected_suggestions) if item.get("id") == unit), None)
    if back is None:
        raise NothingToUndo(unit)
    restored = {key: value for key, value in back.items() if key != "rejected_at"}
    rejected = tuple(item for item in block.rejected_suggestions if item is not back)
    return replace(restore_suggestion(block, restored), rejected_suggestions=rejected)
