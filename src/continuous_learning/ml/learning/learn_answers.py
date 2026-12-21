"""What a learning from examples gives besides its head: the guesses, the measure, the order and the support.

``learn.py`` runs the steps of the ``learn_and_suggest`` job; these functions turn the answers of the head
into what a version keeps: a suggestion per image (``guess_of``), the measure on the images kept to measure
(``measure_model``), the order of the images, most useful first (``useful_order``), and the fingerprint of
the support that makes a learning with nothing new add no copy (``support_fingerprint``).
"""

import hashlib
import json
from collections.abc import Collection, Iterable, Iterator

import numpy as np

from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.phases import SUGGEST
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.classes.review import TOP_KEPT
from continuous_learning.ml.embeddings.heads import (
    Model,
    Predictions,
)
from continuous_learning.ml.embeddings.ranking import draws_of, most_useful_order, pool_of
from continuous_learning.ml.measure.measure import measure


def support_fingerprint(extractor_fp: str, support: dict[str, str], excluded: Iterable[str] = ()) -> str:
    """Fingerprint a support: the same examples, classes, extractor and excluded images give the same text.

    The excluded images are part of it, so a version records what it learned from: excluding or restoring an
    image makes the next learning another support. With no excluded image the text is the one it always was.

    Args:
        extractor_fp: the extractor fingerprint.
        support: image id to class id.
        excluded: the ids of the excluded images when it learned.

    Returns:
        The first 16 hex digits of a SHA-256.
    """
    parts: list[object] = [extractor_fp, sorted(support.items())]
    if excluded:
        parts.append(sorted(set(excluded)))
    text = json.dumps(parts, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def guess_of(
    row: int,
    predictions: Predictions,
    support_ids: list[str],
    support_classes: list[str],
    number: int,
    run: str,
) -> JsonObject:
    """Write the suggestion of one image.

    Args:
        row: the row of the image in the predictions.
        predictions: the answers.
        support_ids: the image id of each support row.
        support_classes: the class id of each support row.
        number: the model number.
        run: the id of the job.

    Returns:
        ``class``, ``score`` (0 to 1, never shown as a percentage), ``level``, ``margin``, ``top`` (the best
        classes with their scores), ``near`` (the nearest examples: ``image``, ``class``, ``similarity``),
        ``model`` and ``run``.
    """
    ranked = predictions.ranked(row, TOP_KEPT)
    return {
        "class": predictions.classes[int(predictions.top[row])],
        "score": round(min(max(ranked[0][1], 0.0), 1.0), 4),
        "level": predictions.level[row],
        "margin": round(float(predictions.margin[row]), 4),
        "top": [{"class": name, "score": round(score, 4)} for name, score in ranked],
        "near": [
            {
                "image": support_ids[int(index)],
                "class": support_classes[int(index)],
                "similarity": round(float(similarity), 4),
            }
            for index, similarity in zip(predictions.near[row], predictions.near_sim[row], strict=True)
        ],
        "model": number,
        "run": run,
    }


def reference_rows(ids: list[str], entries: dict[str, LabelEntry | None]) -> tuple[list[int], list[str]]:
    """Find the images that measure: they have a reference nobody has seen.

    Args:
        ids: the images with an embedding, in the order of the predictions.
        entries: the label index entry of every image.

    Returns:
        Their rows in ``ids`` and their reference classes.
    """
    rows: list[int] = []
    truth: list[str] = []
    for row, image_id in enumerate(ids):
        entry = entries.get(image_id)
        if entry is not None and entry.in_evaluation and entry.reference is not None:
            rows.append(row)
            truth.append(entry.reference)
    return rows, truth


def measure_model(
    model: Model,
    predictions: Predictions,
    ids: list[str],
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
    reference_total: int,
    examples: Collection[str],
) -> JsonObject:
    """Measure a model on the reference images, leaving out the ones nearly the same as one of its examples.

    Args:
        model: the model.
        predictions: its answers for ``ids``.
        ids: the images with an embedding that nobody labelled.
        entries: the label index entry of every image.
        groups: the near-duplicate group of each image (an image without one is its own group).
        reference_total: how many images are in the reference (some may have no embedding).
        examples: the images the model learned from.

    Returns:
        The measure (see ``ml/measure/measure.py``, every class of the model listed) with
        ``without_embedding``, the reference images that could not be measured for lack of an embedding, and
        ``similar_to_example``, the reference images left out because their near-duplicate group holds an
        example (``ml/core/groups.kept_apart``).
    """
    kept, left_out = kept_apart(entries, examples, groups)
    rows, truth = reference_rows(ids, kept)
    answered = [model.classes[int(predictions.top[row])] for row in rows]
    levels = [predictions.level[row] for row in rows]
    group_ids = [groups.get(ids[row], ids[row]) for row in rows]
    result = measure(truth, answered, levels, group_ids, classes=model.classes)
    result["without_embedding"] = reference_total - left_out - len(rows)
    result["similar_to_example"] = left_out
    return result


def useful_order(
    ids: list[str],
    targets: np.ndarray,
    support: np.ndarray,
    predictions: Predictions,
    entries: dict[str, LabelEntry | None],
    groups: dict[str, str],
    round_number: int = 1,
) -> list[tuple[str, str | None]]:
    """Order the images a version answered for, most useful first (``ml/embeddings/ranking.py``).

    The images kept to measure are left out before ranking, not after: they are neither candidates nor
    examples, so the order of every other image does not depend on them (the blind rule). Two images of each
    block are drawn at random (``ranking.draws_of`` of their ids), so the labels of a person who follows the
    order keep a sample of every kind of image and Likely stays reachable.

    Args:
        ids: the images with an embedding that nobody labelled, in the order of the predictions.
        targets: their embeddings.
        support: the embeddings of the examples.
        predictions: the answers of the version for ``ids``.
        entries: the label index entry of every image.
        groups: the near-duplicate group of each image (an image without one is its own group).
        round_number: the round of the learning (its version number): the order explores in the first rounds
            and refines from the third (``ml/embeddings/ranking.py``).

    Returns:
        ``(image id, reason)``, most useful first.
    """
    rows = [
        row
        for row, image_id in enumerate(ids)
        if not ((entry := entries.get(image_id)) and entry.in_evaluation)
    ]
    order = most_useful_order(
        targets[rows],
        support,
        predictions.margin[rows],
        [predictions.level[row] for row in rows],
        [groups.get(ids[row], ids[row]) for row in rows],
        pool=pool_of(round_number),
        draws=draws_of([ids[row] for row in rows]),
    )
    return [(ids[rows[int(index)]], reason) for index, reason in zip(order.rows, order.reasons, strict=True)]


def suggestions_of(
    guesses: list[tuple[str, JsonObject]], context: JobContext
) -> Iterator[tuple[str, JsonObject]]:
    """Hand the guesses to the label store one by one, reporting the progress.

    Args:
        guesses: ``(image id, guess)``.
        context: the job context.

    Yields:
        The same pairs.
    """
    for done, pair in enumerate(guesses):
        context.progress(done, len(guesses), "items", SUGGEST)
        yield pair
    context.progress(len(guesses), len(guesses), "items", SUGGEST)
