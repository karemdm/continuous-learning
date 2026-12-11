"""What a version of boxes got wrong on the reference images: one page of errors, and the errors of one image.

The errors are worked out on demand from the answers the version kept and the reference boxes of the images
still in the evaluation (the frozen subset of the measure). Nothing is written but the first look at the
errors of a version, recorded once (``models/m<N>/looked.json``, ``ml/versions/versions.py``).
"""

from collections.abc import Collection
from functools import partial
from typing import Any

from continuous_learning.core.errors_ml import ErrorsNotAvailable
from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.groups import load_groups
from continuous_learning.ml.detection import measure as detect_measure
from continuous_learning.ml.detection.box_errors import errors_page
from continuous_learning.ml.detection.box_errors_cache import CACHE, fingerprint
from continuous_learning.ml.detection.box_matching import ImageBoxes
from continuous_learning.ml.measure.compare_boxes import saved_threshold
from continuous_learning.ml.versions.models import read_support, version_card
from continuous_learning.ml.versions.versions import read_answers, record_reference_look


def read_view(
    labels: Labels, project_id: str, annotation_type: str, number: int
) -> tuple[list[ImageBoxes], dict[str, list[str]]]:
    """Read what the errors of a version are worked out from: its answers and the reference boxes.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.

    Returns:
        The frozen subset of the evaluation and the level of each predicted box.

    Raises:
        ErrorsNotAvailable: if the version has no answers.
    """
    project_dir = labels.projects.path_of(project_id)
    answers = read_answers(project_dir, number)
    if answers is None:
        raise ErrorsNotAvailable(number)
    found = load_groups(project_dir)
    examples = read_support(project_dir, number) or []
    return detect_measure.reference_boxes(
        labels, project_id, annotation_type, answers, {} if found is None else found.by_image, examples
    )


def model_errors(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    number: int,
    threshold: float | None,
    class_ids: Collection[str],
    kinds: Collection[str],
    sort: str,
    offset: int,
    limit: int,
) -> dict[str, Any]:
    """Give one page of the errors of a version of boxes on the reference images, and record the first look.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.
        threshold: the score from which a box is shown (looking only); never under the saved threshold, the
            least score the answers keep.
        class_ids: only the errors of these classes (empty: all).
        kinds: only these kinds (empty: all).
        sort: ``worst``, ``missed`` or ``extra``.
        offset: the images skipped.
        limit: the most images given.

    Returns:
        ``{total, counts_by_kind, images, threshold, saved_threshold, looked}``
        (``ml/detection/box_errors.py``; ``looked``: when the reference of this version was first looked at).

    Raises:
        ErrorsNotAvailable: if the version has no answers.
    """
    project_dir = labels.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    saved = saved_threshold(card)
    looking = saved if threshold is None else max(saved, threshold)
    key = (
        str(project_dir),
        annotation_type,
        number,
        fingerprint(project_dir, number, labels.evaluation_stamps(project_id, annotation_type)),
    )
    view = CACHE.get(key, partial(read_view, labels, project_id, annotation_type, number))
    page = errors_page(view.images, view.levels, looking, class_ids, kinds, sort, offset, limit, view.matches)
    looked = record_reference_look(project_dir, number)
    return {**page, "threshold": looking, "saved_threshold": saved, "looked": looked}


def image_errors(
    labels: Labels, project_id: str, annotation_type: str, number: int, image_id: str
) -> dict[str, Any]:
    """Compare what a version answered with the boxes a person drew on one image.

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        number: the version.
        image_id: the image.

    Returns:
        ``{available, saved_threshold, image}``: ``image`` is None (``available`` false) when the version
        kept no answer for the image, the person drew no box on it, or it is still kept to measure.
    """
    project_dir = labels.projects.path_of(project_id)
    card = version_card(project_dir, annotation_type, number)
    saved = saved_threshold(card)
    answers: dict[str, JsonObject] = read_answers(project_dir, number) or {}
    row = detect_measure.image_errors(labels, project_id, annotation_type, image_id, answers, saved)
    return {"available": row is not None, "saved_threshold": saved, "image": row}
