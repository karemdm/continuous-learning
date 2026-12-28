"""The ``learn_and_suggest`` job of a classification project with several classes per image.

The memory families take this path when the project has several classes per image (``Project.multi_label``).
It follows the same steps as one class per image (``learn.py``), with a head of one sigmoid per class
(``ml/embeddings/multi_head.py``):

1. **Support.** The classes of each image a person labelled (``Labels.support_sets``); an image marked
   "none of these" teaches "no" for every class.
2. **Head.** One logistic regression per class on the embeddings, and a threshold per class chosen on the
   images kept to measure (on the support, left out by near-duplicate group, when a class shows on too few of
   them).
3. **Measure.** The images kept to measure are answered with thresholds chosen on the other folds only, then
   compared with their reference classes: precision, recall, F1 and average precision per class, and the
   micro and macro averages (``ml/measure/multi_measure.py``). An image kept to measure in the near-duplicate
   group of an example is left out and counted in ``similar_to_example``, as for one class per image.
4. **Suggestions.** Every image nobody labelled gets the classes whose probability reaches their threshold
   (``classes``, empty for "none of these"), with ``class`` the most probable one so that the lists and
   filters of one class per image keep working. Its level is Likely when every class is far enough from its
   threshold, else Uncertain; how far is chosen for each version on answers its thresholds did not see, the
   images kept to measure first, so that the Likely sets are right as often as Likely answers of one class
   per image (``ml/embeddings/multi_levels.py``). The card counts the levels as Label shows them: after
   the classes a person rejected on an image and a rejected "none of these" (``review.shown_level_counts``).
"""

from collections import Counter
from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from continuous_learning.core.errors_ml import NotEnoughExamples
from continuous_learning.core.phases import MEASURE, WRITE, announce
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.groups import kept_apart, load_groups
from continuous_learning.data.media.exclusions import excluded_in
from continuous_learning.labeling.classes.label_index import BOX_REFERENCE, LIST_SEPARATOR, LabelEntry
from continuous_learning.labeling.classes.review import LIKELY, UNCERTAIN, rejected_none, shown_level_counts
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.finetune_data import rejected_by_image
from continuous_learning.ml.core.review_counts import held_back
from continuous_learning.ml.embeddings.heads import MIN_CLASSES, MIN_PER_CLASS, unit_rows
from continuous_learning.ml.embeddings.multi_head import (
    DEFAULT,
    MultiModel,
    choose_thresholds,
    crossfit_answers,
    fit_logistic,
    out_of_fold,
    targets_of,
)
from continuous_learning.ml.embeddings.multi_levels import Answered, choose_likely, sureness
from continuous_learning.ml.learning.learn_answers import suggestions_of, support_fingerprint
from continuous_learning.ml.learning.run import (
    EVERYTHING,
    LearnRun,
    learn_card,
    learn_result,
)
from continuous_learning.ml.measure.multi_measure import multi_measure
from continuous_learning.ml.versions.lineage import version_lineage
from continuous_learning.ml.versions.models import check_ids, reserve_number, write_card, write_head
from continuous_learning.ml.versions.versions import (
    LEARNING,
    MEASURING,
    WRITING,
    write_answers,
    writes_suggestions,
)


def class_order(support: dict[str, tuple[str, ...]], known: list[str]) -> tuple[str, ...]:
    """Give the classes the head answers for: the classes of the type that some example shows.

    Args:
        support: the classes of each example.
        known: the class ids of the annotation type, in their order.

    Returns:
        The class ids, in the order of the type.

    Raises:
        NotEnoughExamples: if fewer than two classes show on two examples (or no example lacks a class).
    """
    counts = Counter(class_id for classes in support.values() for class_id in classes)
    ready = sum(1 for class_id in known if MIN_PER_CLASS <= counts[class_id] <= len(support) - MIN_PER_CLASS)
    if ready < MIN_CLASSES:
        raise NotEnoughExamples(ready, MIN_CLASSES, MIN_PER_CLASS)
    return tuple(class_id for class_id in known if counts[class_id])


def reference_of(entry: LabelEntry | None) -> tuple[str, ...] | None:
    """Give the reference classes of an image kept to measure.

    Args:
        entry: the label index entry of the image, or None.

    Returns:
        Its reference classes (empty for "none of these"), or None when it is not kept to measure.
    """
    if entry is None or not entry.in_evaluation or entry.reference != BOX_REFERENCE:
        return None
    return entry.reference_classes


def level_of(probability: np.ndarray, thresholds: np.ndarray, likely_from: float | None) -> str:
    """Give the level of the suggestion of one image.

    Args:
        probability: the probability of each class.
        thresholds: the threshold of each class.
        likely_from: the sureness from which a suggestion is Likely (None: nothing is).

    Returns:
        ``likely`` when the sureness of the image (``multi_levels.sureness``) reaches ``likely_from``, else
        ``uncertain``.
    """
    if likely_from is None:
        return UNCERTAIN
    sure = float(sureness(probability[np.newaxis, :], thresholds)[0])
    return LIKELY if sure >= likely_from else UNCERTAIN


def guess_of(model: MultiModel, probability: np.ndarray, number: int, run: str) -> JsonObject:
    """Write the suggestion of one image.

    Args:
        model: the head.
        probability: the probability of each class for the image.
        number: the number of the version.
        run: the id of the job.

    Returns:
        ``class`` (the most probable class), ``score``, ``level``, ``classes`` (the classes whose probability
        reaches their threshold, each with its ``score``; empty for "none of these"), ``top``, ``model`` and
        ``run``.
    """
    ranked = np.argsort(-probability, kind="stable")
    chosen = [int(k) for k in ranked if probability[k] >= model.thresholds[k]]
    best = int(ranked[0])
    return {
        "class": model.classes[best],
        "score": round(float(probability[best]), 4),
        "level": level_of(probability, model.thresholds, model.likely_from),
        "classes": [{"class": model.classes[k], "score": round(float(probability[k]), 4)} for k in chosen],
        "top": [
            {"class": model.classes[int(k)], "score": round(float(probability[k]), 4)} for k in ranked[:3]
        ],
        "model": number,
        "run": run,
    }


def fit_multi(run: LearnRun, sets: dict[str, tuple[str, ...]]) -> tuple[MultiModel, Answered, Answered, int]:
    """Read the examples that are embedded, fit the head and answer for the images nobody labelled.

    Args:
        run: the state; it gets the support, the entries, the groups, the images answered and their
            embeddings.
        sets: the classes of each image a person labelled.

    Returns:
        The head (with the thresholds chosen on the support), the examples with their out-of-fold
        probabilities, the images kept to measure with their probabilities and reference classes, and how
        many images kept to measure were left out as nearly the same as an example
        (``data/groups.kept_apart``).

    Raises:
        NotEnoughExamples: if fewer than two classes show on two examples and miss on two others.
    """
    run.support_ids, run.vectors = run.store.load(list(sets))
    found = {image_id: sets[image_id] for image_id in run.support_ids}
    project = run.images.projects.get(run.project_id)
    classes = class_order(found, [item.id for item in project.classes_of(run.annotation_type)])
    run.support_classes = [LIST_SEPARATOR.join(found[image_id]) for image_id in run.support_ids]
    run.counts = dict(Counter(class_id for image_id in run.support_ids for class_id in found[image_id]))
    run.log.write(step=LEARNING, support={"images": len(run.support_ids)})
    stored = load_groups(run.project_dir)
    run.by_image = {} if stored is None else stored.by_image
    x = unit_rows(run.vectors.astype(np.float64))
    truth = targets_of([found[image_id] for image_id in run.support_ids], classes)
    weights, bias = fit_logistic(x, truth)
    groups = [run.by_image.get(image_id, image_id) for image_id in run.support_ids]
    support = Answered(truth, out_of_fold(x, truth, groups), groups)
    fallback, sources = choose_thresholds((truth, support.probability), (truth[:0], truth[:0]))
    model = MultiModel(classes, weights, bias, fallback, sources)
    _, page = run.labels.list_images(
        run.project_id, "all", 0, EVERYTHING, annotation_type=run.annotation_type
    )
    run.entries = {record.id: entry for record, entry in page}
    todo = [image_id for image_id, entry in run.entries.items() if entry is None or not entry.labeled]
    run.ids, run.targets = run.store.load(todo)
    measured, left_out = kept_apart(run.entries, run.support_ids, run.by_image)
    kept = [row for row, image_id in enumerate(run.ids) if reference_of(measured.get(image_id)) is not None]
    reference = targets_of([reference_of(run.entries[run.ids[row]]) or () for row in kept], classes)
    probability = model.probabilities(run.targets[kept]) if kept else np.zeros((0, len(classes)))
    groups = [run.by_image.get(run.ids[row], run.ids[row]) for row in kept]
    return model, support, Answered(reference, probability, groups), left_out


def measure_multi(
    run: LearnRun, model: MultiModel, support: Answered, measured: Answered, left_out: int = 0
) -> MultiModel:
    """Choose the thresholds and the Likely level on the images kept to measure and measure the head on them.

    Args:
        run: the state; it gets the measure.
        model: the head, with the thresholds chosen on the support.
        support: the examples, with their out-of-fold probabilities.
        measured: the images kept to measure, with their probabilities and reference classes.
        left_out: the images kept to measure left out as nearly the same as an example.

    Returns:
        The head with its thresholds (the ones chosen on the images kept to measure where they could be) and
        its Likely level (``multi_levels.choose_likely``).
    """
    probability, reference, groups = measured.probability, measured.truth, measured.groups
    run.log.write(step=MEASURING)
    announce(run.context, MEASURE)
    none = (np.zeros((0, len(model.classes)), bool), np.zeros((0, len(model.classes))))
    chosen, sources = choose_thresholds(none, (reference, probability))
    picked = [source != DEFAULT for source in sources]
    thresholds = np.where(picked, chosen, model.thresholds)
    named = tuple(
        new if keep else old for new, old, keep in zip(sources, model.threshold_source, picked, strict=True)
    )
    answers = crossfit_answers(reference, probability, groups, model.thresholds)
    likely_from, likely = choose_likely(measured, support, model.thresholds)
    run.likely_level = None
    run.measured = {
        **multi_measure(model.classes, reference, answers, probability),
        "similar_to_example": left_out,
    }
    return replace(
        model, thresholds=thresholds, threshold_source=named, likely_from=likely_from, likely=likely
    )


def multi_guesses(run: LearnRun, model: MultiModel) -> None:
    """Reserve the number of the version and suggest classes for every image nobody labelled.

    Args:
        run: the state; it gets the number, the suggestions, the levels a person will see and the rejections.
        model: the head.
    """
    run.log.write(step=WRITING)
    announce(run.context, WRITE)
    run.number = reserve_number(run.project_dir, run.context.job_id)  # a learning that resumes keeps it
    probability = model.probabilities(run.targets) if run.ids else np.zeros((0, len(model.classes)))
    run.guesses = [
        (image_id, guess_of(model, probability[row], run.number, run.context.job_id))
        for row, image_id in enumerate(run.ids)
    ]
    # the levels a person will see: after the rejections (the same count as the Label list), and without the
    # images kept to measure, whose suggestions Label hides
    shown = {image_id: guess for image_id, guess in run.guesses if not held_back(run.entries.get(image_id))}
    rejected = rejected_by_image(run.entries)
    none = none_rejected(run.labels, run.project_id, run.annotation_type, shown)
    run.shown = len(shown)
    run.rejections = len(shown.keys() & (rejected.keys() | none))
    run.levels = dict(shown_level_counts(shown, rejected, none))


def none_rejected(
    labels: Labels, project_id: str, annotation_type: str, shown: Mapping[str, JsonObject]
) -> set[str]:
    """Find the images whose suggested "none of these" a person rejected, to count them as Label shows them.

    The index does not keep such a rejection, so the label files of the images suggested "none of these" are
    read (only those: any other suggestion is never changed by it).

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type.
        shown: image id to the suggestion of each image a person will see.

    Returns:
        The ids of those images where a rejected "none of these" still stands (``review.rejected_none``).
    """
    return {
        image_id
        for image_id, guess in shown.items()
        if guess["classes"] == []
        and rejected_none(
            labels.get(project_id, image_id, annotation_type=annotation_type).rejected_suggestions
        )
    }


def write_multi(run: LearnRun, model: MultiModel) -> JsonObject:
    """Write the head, the card, the answers and the suggestions of the version.

    Args:
        run: the state, after the suggestions were made.
        model: the head; it becomes the head the card describes.

    Returns:
        What ``run_learn`` returns.
    """
    run.multi = model
    run.head_file = write_head(run.project_dir, run.number, model.arrays())
    run.support_fp = support_fingerprint(
        run.extractor.fingerprint,
        dict(zip(run.support_ids, run.support_classes, strict=True)),
        excluded_in(run.project_dir),
    )
    card = learn_card(run)
    card["multi_label"] = True
    card["lineage"] = version_lineage(None, [(run.extractor.component, run.extractor.variant)])
    write_card(run.project_dir, run.number, card, run.support_ids, check_ids(run.entries), run.entries)
    write_answers(run.project_dir, run.number, dict(run.guesses))
    written = 0
    if writes_suggestions(run.project_dir, run.annotation_type, run.number):
        pairs = suggestions_of(run.guesses, run.context)
        written = run.labels.suggest_many(run.project_id, pairs, annotation_type=run.annotation_type)
    return learn_result(run, card, written)


def multi_steps(run: LearnRun) -> JsonObject:
    """Learn the classes of a project with several classes per image, measure and suggest.

    Args:
        run: the state of the learning, as made by ``learn_steps``.

    Returns:
        What ``run_learn`` returns.

    Raises:
        NotEnoughExamples: if fewer than two classes show on two examples and miss on two others.
    """
    sets = run.labels.support_sets(run.project_id, annotation_type=run.annotation_type)
    model, support, measured, left_out = fit_multi(run, sets)
    model = measure_multi(run, model, support, measured, left_out)
    if run.context.cancelled():
        return {"cancelled": True}
    multi_guesses(run, model)
    return write_multi(run, model)
