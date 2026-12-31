"""The disposable cache and the light job of the comparison of two versions of boxes.

``GET .../models/compare`` answers from ``models/compare/<a>-<b>.json`` when its key still matches; otherwise
it queues the light job ``ml_compare`` and waits for it up to ``BUDGET_SECONDS``: a short comparison is
answered at once (200), a longer one answers 202 with the job, which the client follows and then asks again.

Each side reads the boxes its measure scored (``measured_boxes.py``), so its mAP50 and recall are the ones of
Measure. The key changes when the label file of an image of the evaluation, the boxes its measure scored or
the card of either version, the near-duplicate groups or the method change, so a stale result is never
given. The cache is the only thing the comparison writes: it never touches the current version, and deleting
the folder loses nothing.
"""

import hashlib
import json
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import ModelsNotComparable
from continuous_learning.core.errors_projects import DamagedFile, UnsupportedFormatVersion
from continuous_learning.core.job import DONE, FAILED, Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.scheduler import LIGHT, Scheduler
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.data.groups import GROUPS_FILE, kept_apart
from continuous_learning.labeling.classes.label_index import LabelEntry
from continuous_learning.labeling.labels import Labels
from continuous_learning.ml.core.finetune_data import open_entries
from continuous_learning.ml.detection.box_matching import ImageBoxes, reference_from
from continuous_learning.ml.detection.measured_boxes import MEASURED_FILE, read_measured_boxes
from continuous_learning.ml.measure.compare import examples_of
from continuous_learning.ml.measure.compare_boxes import METHOD, BoxSide, compare_boxes
from continuous_learning.ml.measure.measure import RESAMPLES, SEED
from continuous_learning.ml.versions.models import CARD_FILE, models_dir, version_card, version_dir
from continuous_learning.projects.evaluate_options import read_leave_out_difficult
from continuous_learning.projects.image_records import IMAGES_FILE

COMPARE_JOB = "ml_compare"
COMPARE_FOLDER = "compare"
BUDGET_SECONDS = 2.0
FORMAT_VERSION = 1

Stamp = list[int] | None


def compare_path(project_dir: Path, a: int, b: int) -> Path:
    """Give the cache file of a comparison.

    Args:
        project_dir: the project folder.
        a: the version compared against.
        b: the version judged.

    Returns:
        ``models/compare/<a>-<b>.json``.
    """
    return models_dir(project_dir) / COMPARE_FOLDER / f"{a}-{b}.json"


def stamp_of(path: Path) -> Stamp:
    """Give the stamp of a file: its modified time and size.

    Args:
        path: the file.

    Returns:
        ``[mtime_ns, size]``, or None when the file is missing.
    """
    info = path.stat() if path.is_file() else None
    return None if info is None else [info.st_mtime_ns, info.st_size]


def compare_key(
    project_dir: Path,
    annotation_type: str,
    a: int,
    b: int,
    stamps: Mapping[str, tuple[int, int]],
    resamples: int = RESAMPLES,
    seed: int = SEED,
) -> str:
    """Summarise what a comparison of boxes depends on.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        a: the version compared against.
        b: the version judged.
        stamps: image id to the stamp of the label file of each image of the evaluation.
        resamples: bootstrap resamples.
        seed: the seed.

    Returns:
        A hex digest that changes when any of them changes (the Evaluate option to leave out difficult
        objects included).
    """
    parts: list[object] = [METHOD, annotation_type, a, b, resamples, seed, sorted(stamps.items())]
    parts.extend(stamp_of(project_dir / name) for name in (GROUPS_FILE, IMAGES_FILE))  # near-copies, videos
    parts.append(read_leave_out_difficult(project_dir, annotation_type))
    for number in (a, b):
        parts.extend(stamp_of(version_dir(project_dir, number) / name) for name in (CARD_FILE, MEASURED_FILE))
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode("utf-8")).hexdigest()


def read_cached(project_dir: Path, a: int, b: int, key: str) -> JsonObject | None:
    """Read a comparison kept earlier, when it is still valid.

    Args:
        project_dir: the project folder.
        a: the version compared against.
        b: the version judged.
        key: the key of the comparison now.

    Returns:
        The result, or None when there is none, it is damaged or its key changed.
    """
    path = compare_path(project_dir, a, b)
    if not path.is_file():
        return None
    try:
        data = read_json(path, FORMAT_VERSION)
    except (DamagedFile, UnsupportedFormatVersion):
        return None
    result = data.get("result")
    return result if data.get("key") == key and isinstance(result, dict) else None


def write_cached(project_dir: Path, a: int, b: int, key: str, result: JsonObject) -> None:
    """Keep a comparison.

    Args:
        project_dir: the project folder.
        a: the version compared against.
        b: the version judged.
        key: its key.
        result: the result.
    """
    write_json(
        compare_path(project_dir, a, b), {"format_version": FORMAT_VERSION, "key": key, "result": result}
    )


def reference_images(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    entries: Mapping[str, LabelEntry | None],
    groups: Mapping[str, str],
) -> list[ImageBoxes]:
    """Read the reference boxes of the images still in the evaluation.

    The boxes flagged difficult are marked as left out when the project says so (Evaluate option).

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        entries: image id to label index entry.
        groups: image id to near-duplicate group.

    Returns:
        One image per reference (without predictions), in the order of the ids.
    """
    found: list[ImageBoxes] = []
    leave_out = read_leave_out_difficult(labels.projects.path_of(project_id), annotation_type)
    for image_id, entry in sorted(entries.items()):
        if entry is None or not entry.in_evaluation or entry.reference is None:
            continue
        reference = labels.get(project_id, image_id, annotation_type=annotation_type).reference
        if reference is None:
            continue
        truth = [reference_from(item, leave_out) for item in reference.objects]
        found.append(ImageBoxes(image_id, truth, [], groups.get(image_id), reference.complete))
    return found


def box_sides(project_dir: Path, annotation_type: str, a: int, b: int) -> tuple[BoxSide, BoxSide]:
    """Read the two versions of a comparison of boxes.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type of boxes.
        a: the version compared against.
        b: the version judged.

    Returns:
        Version A and version B.

    Raises:
        ModelNotFound: if a version does not exist.
        ModelsNotComparable: ``measure_not_kept`` if a version was measured before it kept the boxes it
            scored.
    """
    card_a = version_card(project_dir, annotation_type, a)
    card_b = version_card(project_dir, annotation_type, b)
    scored_a, scored_b = read_measured_boxes(project_dir, a), read_measured_boxes(project_dir, b)
    if scored_a is None or scored_b is None:
        raise ModelsNotComparable(a, b, "measure_not_kept")
    return BoxSide(card_a, scored_a), BoxSide(card_b, scored_b)


def run_compare(
    labels: Labels,
    project_id: str,
    annotation_type: str,
    a: int,
    b: int,
    key: str,
    groups: Mapping[str, str],
    context: JobContext,
) -> JsonObject:
    """Compare two versions of boxes and keep the result (the ``ml_compare`` job).

    Args:
        labels: the label store.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        a: the version compared against.
        b: the version judged.
        key: the key of the comparison (``compare_key``).
        groups: image id to near-duplicate group.
        context: progress (one step per class) and cancel.

    Returns:
        The comparison (``compare_boxes``) with ``similar_to_example``, the reference images left out of it
        because their near-duplicate group holds an example of either version, or ``{"cancelled": true}`` when
        it was cancelled.
    """
    project_dir = labels.projects.path_of(project_id)
    first, second = box_sides(project_dir, annotation_type, a, b)
    entries, left_out = kept_apart(
        open_entries(labels, project_id, annotation_type), examples_of(project_dir, (a, b)), groups
    )
    references = reference_images(labels, project_id, annotation_type, entries, groups)
    compared = compare_boxes(first, second, references, bool(groups), context)
    if compared is None:
        return {"cancelled": True}
    result = {**compared, "similar_to_example": left_out}
    write_cached(project_dir, a, b, key, result)
    return result


def compare_boxes_answer(
    labels: Labels,
    scheduler: Scheduler,
    project_id: str,
    annotation_type: str,
    a: int,
    b: int,
    groups: dict[str, str],
) -> JsonObject | Job:
    """Answer a comparison of boxes from the cache, from a short job, or with the job still running.

    Args:
        labels: the label store.
        scheduler: the job queue.
        project_id: the project.
        annotation_type: the annotation type of boxes.
        a: the version compared against.
        b: the version judged.
        groups: image id to near-duplicate group.

    Returns:
        The comparison, or the job while it runs (or after it was cancelled).

    Raises:
        AppError: the error the job ended with (``models_not_comparable`` and others).
    """
    project_dir = labels.projects.path_of(project_id)
    box_sides(project_dir, annotation_type, a, b)
    key = compare_key(
        project_dir, annotation_type, a, b, labels.evaluation_stamps(project_id, annotation_type)
    )
    cached = read_cached(project_dir, a, b, key)
    if cached is not None:
        return cached
    params: dict[str, Any] = {"type": annotation_type, "a": a, "b": b, "key": key, "by_app": 1}  # a page read
    run = partial(run_compare, labels, project_id, annotation_type, a, b, key, groups)
    job = scheduler.submit_once(COMPARE_JOB, run, project_id, params, lane=LIGHT)
    job = scheduler.wait(job.id, BUDGET_SECONDS)
    if job.state == FAILED:
        raise AppError(job.error_code or "unknown", job.error_params)
    if job.state == DONE and job.result is not None and "cancelled" not in job.result:
        return job.result
    return job
