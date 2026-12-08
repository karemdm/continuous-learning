"""When to move from learning by examples to fine-tuning: the recommendation rule of classification.

The rule of [docs/models/classification.md](../../../docs/models/classification.md#recommended-family):
recommend ``cls-finetune-dinov2`` once **every class has about 50 examples** and **the last two memory
versions showed "No clear difference"** on the same reference images (the memory stopped improving with more
examples). The advice is computed from the examples per class and the comparison of the two newest memory
versions (``ml/measure/compare.py``); it never queues anything and never chooses for the person: the Models
screen shows it next to the family.
"""

from pathlib import Path

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure.compare import NO_CLEAR_DIFFERENCE, compare_versions

FINETUNE_FAMILY = "cls-finetune-dinov2"
EXAMPLES_PER_CLASS = 50  # "about 50 support images per class"
MEMORY = "memory"
PAIR = 2  # a comparison needs two versions
NOT_COMPARED = "not_compared"  # fewer than two memory versions, or they share no reference image


def memory_versions(cards: list[JsonObject]) -> list[int]:
    """List the memory versions of a type, oldest first.

    Args:
        cards: the cards of the type, oldest first.

    Returns:
        Their numbers (a card without ``approach`` is a memory one: it was learned before cards said it).
    """
    return [int(card["number"]) for card in cards if str(card.get("approach", MEMORY)) == MEMORY]


def finetune_advice(
    project_dir: Path,
    annotation_type: str,
    per_class: dict[str, int],
    cards: list[JsonObject],
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
) -> JsonObject:
    """Say whether fine-tuning is recommended now, and how far the type is from it.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type (its label is the class of the whole image).
        per_class: examples per class (every class of the type).
        cards: the cards of the type, oldest first.
        entries: image id to label index entry (the reference labels).
        groups: image id to near-duplicate group.

    Returns:
        ``{family, examples_per_class, smallest_class, examples_ready, versions, verdict, recommended}``:
        ``smallest_class`` is the fewest examples of a class, ``versions`` the two newest memory versions
        compared (older first) or ``[]``, ``verdict`` the verdict of that comparison (``not_compared``
        without one) and ``recommended`` true when both parts of the rule hold.
    """
    smallest = min(per_class.values()) if per_class else 0
    ready = bool(per_class) and smallest >= EXAMPLES_PER_CLASS
    numbers = memory_versions(cards)[-2:]
    verdict = NOT_COMPARED
    if len(numbers) == PAIR:
        try:
            older, newer = numbers
            verdict = str(
                compare_versions(project_dir, annotation_type, older, newer, entries, groups)["verdict"]
            )
        except ModelsNotComparable:
            verdict = NOT_COMPARED
    return {
        "family": FINETUNE_FAMILY,
        "examples_per_class": EXAMPLES_PER_CLASS,
        "smallest_class": smallest,
        "examples_ready": ready,
        "versions": numbers if len(numbers) == PAIR else [],
        "verdict": verdict,
        "recommended": ready and verdict == NO_CLEAR_DIFFERENCE,
    }
