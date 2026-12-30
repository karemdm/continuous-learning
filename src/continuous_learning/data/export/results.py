"""Export the answers of the model: one row per image with its answer, its level and its score.

The answers are the suggestions a version wrote for the images nobody labelled (what Label and Review show).
The export reads them and writes nothing back; it copies no image. The folder must be new or empty, and a
cancel or a failure removes everything the job created::

    <out>/results.csv     image_id,file,answer,level,score,version (UTF-8 with a BOM, which Excel needs for
                          accents); anomaly adds anomaly_score after score. For boxes, polygons and masks:
                          image_id,file,objects,likely,uncertain,version (the answers per level)
    <out>/results.json    format_version, project, type, classes and, per image, the same answer with the
                          class id (for boxes, polygons and masks, each object with its class, ``bbox`` in
                          pixels, level and score)
    <out>/results_coco.json   boxes, polygons and masks only: COCO (images, categories from 1, annotations
                          with ``bbox`` in pixels, ``score`` and, for polygons and masks, ``segmentation``)

The level is written in words (Likely, Uncertain, Don't know), the score from 0 to 1. The anomaly score is how
far the image is on the side of a defect, 0 to 1 on the scale of the threshold of the version (0.5 is the
threshold). An image kept to measure never gives its answer (the measure stays blind): it is left out and
counted, as are the chosen images that have no answer.
"""

import csv
import io
import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

from continuous_learning.core.csv_cells import to_sheet
from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.errors_data import ExportFolderNotEmpty, NoResultsToExport
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject
from continuous_learning.data.export.files import Written, roll_back, write_error, write_text
from continuous_learning.data.export.plan import BUSY_REASON, EXPORT_DATASET, export_args
from continuous_learning.data.export.results_objects import coco_results, object_cells, objects_of
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.classes.constants import OBJECT_TYPES
from continuous_learning.labeling.classes.review import DONT_KNOW, LIKELY, UNCERTAIN
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import ANOMALY, Project, ProjectClass, require_type
from continuous_learning.projects.tasks import Tasks

FORMAT_VERSION = 1
RESULTS_LAYOUT = "results"
CSV_FILE = "results.csv"
JSON_FILE = "results.json"
COCO_FILE = "results_coco.json"
LEVEL_WORDS: dict[str, str] = {LIKELY: "Likely", UNCERTAIN: "Uncertain", DONT_KNOW: "Don't know"}
CLASS_COLUMNS: tuple[str, ...] = ("image_id", "file", "answer", "level", "score", "version")
ANOMALY_COLUMN = "anomaly_score"  # after ``score`` in the anomaly type
OBJECT_COLUMNS: tuple[str, ...] = ("image_id", "file", "objects", "likely", "uncertain", "version")
NO_ANSWER_KEY = "without_answer"
HELD_KEY = "kept_to_measure_left_out"
RESUME_RESULTS = "data.export_results"  # how ``remakes.resume_results`` is named in the ``Resume`` of its job
Scope = Literal["all", "selected"]


@dataclass(frozen=True)
class ResultOptions:
    """What to export the answers of.

    Attributes:
        annotation_type: the annotation type whose answers are exported.
        scope: ``all`` (every image of the project, or of the task, or with the tag) or ``selected``.
        ids: the images of ``selected``.
        task: only the images of this task, when given.
        tag: only the images with this tag, when given.
    """

    annotation_type: str
    scope: Scope = "all"
    ids: tuple[str, ...] = ()
    task: int | None = None
    tag: str | None = None


@dataclass(frozen=True)
class ResultPlan:
    """The images whose answer the job writes.

    Attributes:
        project: the project.
        options: what was asked.
        answered: the images with an answer, in import order.
        without_answer: the chosen images with no answer (labelled, or never answered), the images kept to
            measure apart.
        held: every chosen image kept to measure (with an answer or not), whose answer is never written.
    """

    project: Project
    options: ResultOptions
    answered: tuple[ImageRecord, ...]
    without_answer: int
    held: int


def plan_results(
    images: Images,
    labels: Labels,
    project_id: str,
    options: ResultOptions,
    tasks: Tasks | None = None,
    tags: Tags | None = None,
) -> ResultPlan:
    """Pick the images whose answer is exported, without reading their files.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        options: what to export.
        tasks: the task store (``options.task``).
        tags: the tag store (``options.tag``).

    Returns:
        The plan.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TaskNotFound: if ``options.task`` is not a task of the project.
        NoResultsToExport: if no chosen image has an answer.
    """
    project = images.projects.get(project_id)
    require_type(project, options.annotation_type)
    chosen = list(images.active(project_id))
    if options.task is not None and tasks is not None:
        in_task = set(tasks.image_ids(project_id, options.task))
        chosen = [image_id for image_id in chosen if image_id in in_task]
    if options.tag is not None and tags is not None:
        tagged = tags.matching(project_id, [options.tag])
        chosen = [image_id for image_id in chosen if image_id in tagged]
    if options.scope == "selected":
        wanted = set(options.ids)
        chosen = [image_id for image_id in chosen if image_id in wanted]
    total = max(1, len(chosen))
    kind = options.annotation_type
    _, answered = labels.list_images(
        project_id, "all", 0, total, annotation_type=kind, only=chosen, suggested=True
    )
    _, every = labels.list_images(project_id, "all", 0, total, annotation_type=kind, only=chosen)
    if not answered:
        raise NoResultsToExport
    held = sum(1 for _, entry in every if entry is not None and entry.in_evaluation)
    return ResultPlan(
        project, options, tuple(record for record, _ in answered), len(chosen) - len(answered) - held, held
    )


def level_word(level: object) -> str:
    """Give the level of an answer in words.

    Args:
        level: the stored level (``likely``, ``uncertain`` or ``dont_know``).

    Returns:
        ``Likely``, ``Uncertain`` or ``Don't know``; empty for anything else.
    """
    return LEVEL_WORDS.get(str(level), "")


def anomaly_score(guess: JsonObject, classes: dict[str, ProjectClass]) -> float:
    """Give how far an image is on the side of a defect.

    Args:
        guess: the answer of the anomaly type.
        classes: the classes of the type by id.

    Returns:
        The score of the defect side, 0 to 1 (0.5 is the threshold of the version).
    """
    score = float(guess.get("score") or 0.0)
    chosen = classes.get(str(guess.get("class")))
    return round(1.0 - score if chosen is not None and chosen.reserved else score, 4)


def class_answer(record: ImageRecord, guess: JsonObject, classes: dict[str, ProjectClass]) -> JsonObject:
    """Build the answer of an image of a type whose label is the class of the whole image.

    Args:
        record: the image.
        guess: its answer.
        classes: the classes of the type by id.

    Returns:
        ``image_id``, ``file``, ``answer`` (the class name), ``class_id``, ``level`` in words, ``score``,
        ``anomaly_score`` for the anomaly type, and ``version``.
    """
    class_id = str(guess.get("class") or "")
    found = classes.get(class_id)
    answer: JsonObject = {
        "image_id": record.id,
        "file": record.name,
        "answer": "" if found is None else found.name,
        "class_id": class_id,
        "level": level_word(guess.get("level")),
        "score": round(float(guess.get("score") or 0.0), 4),
    }
    if found is not None and found.annotation_type == ANOMALY:
        answer[ANOMALY_COLUMN] = anomaly_score(guess, classes)
    answer["version"] = guess.get("model")
    return answer


def answers_of(labels: Labels, plan: ResultPlan, context: JobContext) -> list[JsonObject] | None:
    """Read the answer of every image of the plan.

    Args:
        labels: the label store.
        plan: the plan.
        context: the context of the job (progress and cancel).

    Returns:
        One answer per image, in order; None when the job was cancelled.
    """
    kind = plan.options.annotation_type
    classes = {item.id: item for item in plan.project.classes_of(kind)}
    folder = labels.projects.path_of(plan.project.id)
    found: list[JsonObject] = []
    for done, record in enumerate(plan.answered):
        if context.cancelled():
            return None
        guesses = labels.get(plan.project.id, record.id, annotation_type=kind).suggestions
        if kind in OBJECT_TYPES:
            found.append(objects_of(folder, record, guesses, classes))
        elif guesses:
            found.append(class_answer(record, guesses[0], classes))
        context.progress(done + 1, len(plan.answered))
    return found


def csv_cell(value: object) -> object:
    """Give a cell of ``results.csv``.

    Args:
        value: the value of the answer.

    Returns:
        An empty text for None, a text marked as text when it starts as a formula (``to_sheet``), else the
        value.
    """
    if value is None:
        return ""
    return to_sheet(value) if isinstance(value, str) else value


def csv_text(rows: Sequence[JsonObject], objects: bool) -> str:
    """Write ``results.csv``.

    Args:
        rows: the answers.
        objects: True for an annotation type of boxes, polygons and masks.

    Returns:
        The text, with a BOM.
    """
    if objects:
        header = list(OBJECT_COLUMNS)
    else:
        anomaly = any(ANOMALY_COLUMN in row for row in rows)
        header = [*CLASS_COLUMNS[:5], *([ANOMALY_COLUMN] if anomaly else []), CLASS_COLUMNS[5]]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    for row in rows:
        cells = object_cells(row) if objects else row
        writer.writerow([csv_cell(cells.get(name)) for name in header])
    return "﻿" + buffer.getvalue()


def run_results(
    images: Images, labels: Labels, plan: ResultPlan, folder: Path, context: JobContext
) -> JsonObject:
    """Write the answers of a plan to a folder.

    Args:
        images: the image store (it marks the project busy).
        labels: the label store.
        plan: what to export.
        folder: the export folder, as returned by ``check_export_folder``.
        context: the context of the job.

    Returns:
        ``folder``, ``layout`` (``results``), ``counts`` (``images`` written, ``without_answer`` and
        ``kept_to_measure_left_out``) and ``cancelled`` (then nothing was left in the folder).

    Raises:
        ExportFolderNotEmpty: if the folder got files after it was checked.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write in the folder.
        ExportWriteFailed: if a file cannot be written.
    """
    with images.projects.busy(plan.project.id, BUSY_REASON):
        rows = answers_of(labels, plan, context)
        if rows is None:
            return _result(folder, plan, 0, True)
        _write(plan, rows, folder)
        return _result(folder, plan, len(rows), False)


def _write(plan: ResultPlan, rows: Sequence[JsonObject], folder: Path) -> None:
    """Create the folder and write the result files, removing them all on a failure.

    Args:
        plan: the plan.
        rows: the answers.
        folder: the export folder.
    """
    if folder.exists() and any(folder.iterdir()):
        raise ExportFolderNotEmpty(str(folder))
    written = Written(folder, not folder.exists())
    objects = plan.options.annotation_type in OBJECT_TYPES
    try:
        if written.root_is_new:
            try:
                folder.mkdir()
            except OSError as error:
                raise write_error(folder, error) from error
        write_text(written, folder / CSV_FILE, csv_text(rows, objects))
        document: JsonObject = {
            "format_version": FORMAT_VERSION,
            "project": plan.project.name,
            "type": plan.options.annotation_type,
            "classes": [item.name for item in plan.project.classes_of(plan.options.annotation_type)],
            "images": list(rows),
        }
        write_text(written, folder / JSON_FILE, json.dumps(document, ensure_ascii=False, indent=1))
        if objects:
            coco = coco_results(plan.project.classes_of(plan.options.annotation_type), rows)
            write_text(written, folder / COCO_FILE, json.dumps(coco, ensure_ascii=False))
    except BaseException:
        roll_back(written)
        raise


def _result(folder: Path, plan: ResultPlan, written: int, cancelled: bool) -> JsonObject:
    """Build the result of the job.

    Args:
        folder: the export folder.
        plan: the plan.
        written: the images whose answer was written.
        cancelled: True when the job was cancelled.

    Returns:
        The JSON result (see ``run_results``).
    """
    counts: JsonObject = {"images": written, NO_ANSWER_KEY: plan.without_answer}
    if plan.held:
        counts[HELD_KEY] = plan.held
    return {"folder": str(folder), "layout": RESULTS_LAYOUT, "counts": counts, "cancelled": cancelled}


def submit_results(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    folder: Path,
    options: ResultOptions,
    tasks: Tasks | None = None,
    tags: Tags | None = None,
) -> Job:
    """Plan the export of the answers and queue it.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        folder: the export folder, as returned by ``check_export_folder``.
        options: what to export.
        tasks: the task store.
        tags: the tag store.

    Returns:
        The queued ``export_dataset`` job with the layout ``results``.

    Raises:
        DiskSpaceLow: if the drive it writes to has too little free space.
        NoResultsToExport: if no chosen image has an answer (see ``plan_results`` for the others).
    """
    plan = plan_results(images, labels, project_id, options, tasks, tags)
    params: dict[str, str | int] = {
        "folder": str(folder),
        "scope": options.scope,
        "layout": RESULTS_LAYOUT,
        "type": options.annotation_type,
        "images": len(plan.answered),
    }
    if options.task is not None:
        params["task"] = options.task
    require_free_space(folder)
    run = partial(run_results, images, labels, plan, folder)
    resume = Resume(RESUME_RESULTS, export_args(project_id, folder, options))
    return scheduler.submit(EXPORT_DATASET, run, project_id, params, resume=resume)
