"""When to move from learning by examples to fine-tuning: the recommendation rule of classification.

The rule of [docs/models/classification.md](../../../docs/models/classification.md#recommended-family):
recommend ``cls-finetune-dinov2`` once **every class has about 50 examples** and **the last two memory
versions showed "No clear difference"** on the same reference images (the memory stopped improving with more
examples). The advice is computed from the examples per class and the comparison of the two newest memory
versions (``ml/measure/compare.py``); it never queues anything and never chooses for the person: the Models
screen shows it next to the family.

The comparison resamples every reference image, and the Models screen asks for the advice each time it opens.
Its verdict is kept in memory, a few pairs at a time, under a key that changes when the answers of a version,
or the reference or the near-duplicate group of an image of the evaluation, change: a stale verdict is never
given.
"""

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Callable
from pathlib import Path

from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.ml.measure.compare import NO_CLEAR_DIFFERENCE, compare_versions
from continuous_learning.ml.versions.models import version_dir
from continuous_learning.ml.versions.versions import ANSWERS_FILE

FINETUNE_FAMILY = "cls-finetune-dinov2"
EXAMPLES_PER_CLASS = 50  # "about 50 support images per class"
MEMORY = "memory"
PAIR = 2  # a comparison needs two versions
NOT_COMPARED = "not_compared"  # fewer than two memory versions, or they share no reference image
KEPT = 16  # the verdicts kept in memory


def fingerprint(
    project_dir: Path, numbers: list[int], entries: dict[str, LabelEntry | None], groups: dict[str, str]
) -> str:
    """Summarise what the verdict of a comparison depends on.

    Args:
        project_dir: the project folder.
        numbers: the two versions compared.
        entries: image id to label index entry (the reference labels).
        groups: image id to near-duplicate group.

    Returns:
        A hex digest that changes when the answers of a version, or the reference or the group of an image of
        the evaluation, change.
    """
    rows = [
        [image_id, entry.reference, groups.get(image_id, image_id)]
        for image_id, entry in sorted(entries.items())
        if entry is not None and entry.in_evaluation
    ]
    stamps: list[object] = []
    for number in numbers:
        path = version_dir(project_dir, number) / ANSWERS_FILE
        info = path.stat() if path.is_file() else None
        stamps.append(None if info is None else [info.st_mtime_ns, info.st_size])
    return hashlib.sha256(json.dumps([rows, stamps], separators=(",", ":")).encode("utf-8")).hexdigest()


class Verdicts:
    """A small in-memory cache of verdicts by (project, type, versions, fingerprint), oldest dropped first.

    Args:
        kept: the most verdicts kept.
    """

    def __init__(self, kept: int = KEPT) -> None:
        self.kept = kept
        self.found: OrderedDict[tuple[str, str, int, int, str], str] = OrderedDict()
        self.guard = threading.Lock()

    def get(self, key: tuple[str, str, int, int, str], compare: Callable[[], str]) -> str:
        """Give the verdict of a key, comparing (once) when it is not kept.

        Args:
            key: project folder, annotation type, the two versions and the fingerprint.
            compare: gives the verdict; called only on a miss.

        Returns:
            The verdict.
        """
        with self.guard:
            if key in self.found:
                self.found.move_to_end(key)
                return self.found[key]
        verdict = compare()
        with self.guard:
            self.found[key] = verdict
            while len(self.found) > self.kept:
                self.found.popitem(last=False)
        return verdict


VERDICTS = Verdicts()


def verdict_of(
    project_dir: Path,
    annotation_type: str,
    numbers: list[int],
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
) -> str:
    """Compare two memory versions and give the verdict.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        numbers: the older and the newer version.
        entries: image id to label index entry (the reference labels).
        groups: image id to near-duplicate group.

    Returns:
        The verdict of ``compare_versions``, or ``not_compared`` when the two cannot be compared.
    """
    older, newer = numbers
    try:
        return str(compare_versions(project_dir, annotation_type, older, newer, entries, groups)["verdict"])
    except ModelsNotComparable:
        return NOT_COMPARED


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
        older, newer = numbers
        key = (
            str(project_dir),
            annotation_type,
            older,
            newer,
            fingerprint(project_dir, numbers, entries, groups),
        )
        verdict = VERDICTS.get(
            key, lambda: verdict_of(project_dir, annotation_type, numbers, entries, groups)
        )
    return {
        "family": FINETUNE_FAMILY,
        "examples_per_class": EXAMPLES_PER_CLASS,
        "smallest_class": smallest,
        "examples_ready": ready,
        "versions": numbers if len(numbers) == PAIR else [],
        "verdict": verdict,
        "recommended": ready and verdict == NO_CLEAR_DIFFERENCE,
    }
