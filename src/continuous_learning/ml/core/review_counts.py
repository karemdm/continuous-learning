"""The numbers of a version that finds objects: how many suggestions a person can review.

Boxes and regions count the same way; only the key of the answer that holds the suggestions differs
(``boxes`` or ``masks``). The images kept to measure are left out, because Label hides their suggestions
until a person has labelled the image.
"""

from collections import Counter
from collections.abc import Mapping

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN


def held_back(entry: LabelEntry | None) -> bool:
    """Tell whether an image is kept to measure, so its suggestions are not shown.

    Args:
        entry: the label index entry of the image, or None.

    Returns:
        True when the image is part of the reference evaluation.
    """
    return entry is not None and entry.in_evaluation


def level_counts(
    answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None], key: str
) -> dict[str, int]:
    """Count the suggestions per level that a person can review.

    The one rule of the numbers of a version (its card, Runs and a job result).

    Args:
        answers: image id to answer.
        entries: image id to label index entry.
        key: the key of the answer that lists the suggestions (``boxes`` or ``masks``).

    Returns:
        ``{likely, uncertain}``.
    """
    levels = Counter(
        str(item["level"])
        for image_id, answer in answers.items()
        if not held_back(entries.get(image_id))
        for item in answer[key]
    )
    return {level: levels.get(level, 0) for level in (LIKELY, UNCERTAIN)}


def reviewable_images(
    answers: Mapping[str, JsonObject], entries: Mapping[str, LabelEntry | None], key: str
) -> int:
    """Count the images with at least one suggestion that a person can review.

    Args:
        answers: image id to answer.
        entries: image id to label index entry.
        key: the key of the answer that lists the suggestions (``boxes`` or ``masks``).

    Returns:
        How many images are not kept to measure and have a suggestion.
    """
    return sum(
        1 for image_id, answer in answers.items() if answer[key] and not held_back(entries.get(image_id))
    )
