"""Export a project as a labelled dataset: class folders (ImageFolder) or a flat folder with a CSV.

The export is a job that copies the originals of the store to a folder the person names. The folder must be
new or empty and is never written into otherwise: nothing is overwritten, ever, and a cancel or a failure
removes everything the job created (a partial dataset would look like a complete one).

Layouts (``folders`` and ``csv``); both write ``labels.csv`` and ``manifest.json`` at the top::

    <out>/images/<class name>/<file>      folders: one folder per class, ``_unlabeled`` for images with none
    <out>/images/<file>                   csv: every image in one folder
    <out>/masks/<class name>/<file>       the masks, when asked: the same tree as the images, the name of the
                                          image with the extension of the mask (so a re-import pairs them)
    <out>/labels.csv                      image_id,file,class_id,class_name,source (UTF-8 with a BOM, which
                                          Excel needs for accents; this app reads it with or without), and
                                          reference_class_id,reference_class_name (the class kept to
                                          measure) when an image has one,
                                          and tags (the tags of the image joined by ``;``) when one has any
    <out>/manifest.json                   format_version, project, type (the annotation type), classes
                                          with colours, counts, scope, tasks (name, images per job and the
                                          number of exported images of each), app version and export time

Files keep the name they were imported with (a name that cannot be a file name on Windows is made safe, and a
name whose extension does not match the real format gets the real one); two files with the same name in a
folder get ``_2``, ``_3``... The ``file`` column is the path of the image from the folder, with ``/``. The
images exported are fixed when the export is queued (what the person saw when pressing Export). The classes
and labels are those of one annotation type of the project (``classification`` by default), which must label
the class of the whole image. An export can be limited to one task of the project (``ExportOptions.task``).

**Boxes.** An annotation type of boxes (``detection``) is exported as COCO, YOLO, CVAT XML or Pascal VOC
(``ExportOptions.format``, ``box_formats.py`` writes the files). The images go flat in ``images/`` (for YOLO
their stems are unique, because the label file is named after the stem; the same for VOC), the annotation
files replace ``labels.csv`` and ``manifest.json`` is written as always, with the format and the boxes per
class::

    <out>/images/<file>
    <out>/annotations.json                coco
    <out>/labels/<stem>.txt, classes.txt, data.yaml     yolo (an empty label file is an image marked complete)
    <out>/annotations.xml                 cvat
    <out>/annotations/<stem>.xml          voc (an empty file is an image marked complete)

An object a track filled or followed that nobody confirmed (held) is not a label yet and these formats cannot
mark it, so it stays out (``plan.confirmed``); the manifest and the result count it
(``not_confirmed_left_out``) and its frame goes as not marked complete. The same holds for polygons and masks.

**Tracks of a video.** The formats ``mot`` and ``cvat_video`` export every frame of one video
(``ExportOptions.video``) in its order, with the track of each box (``mot.py``, ``cvat_video.py``)::

    <out>/seqinfo.ini, img1/000001.jpg..., gt/gt.txt, gt/labels.txt     mot
    <out>/annotations.xml, images/frame_000000.jpg...                   cvat_video

Every box of the label goes, a held one (interpolated, not confirmed) marked as such. A frame kept to
measure goes with no box (it is counted as for the other formats), so the file has the frame count of the
video and an import finds its frames again.

**Kept to measure.** An image kept to measure has no class of its own: the scope ``labeled`` leaves it out
and the manifest and the result count it (``kept_to_measure_left_out``), unless ``include_reference`` asks
for it; it then goes to ``reference/<class name>/`` in class folders (``held_back.py``)::

    <out>/reference/<class name>/<file>   the images kept to measure, with their class, when asked

Only the boxes of the label are exported, never the reference boxes kept to measure, unless
``ExportOptions.include_reference`` asks for them: the images kept to measure then leave with the boxes the
import gave them, so a dataset can leave the app whole. The formats read back by the import give the
same boxes (tested for the four). No format tells an image with no label from one with no object, so the
manifest of an export of objects lists the images with no label and those in progress, and an import of the
export folder leaves them so (``export_marks.py``); another tool reads them as the format says.

**Polygons and masks** (``segmentation``) go the same way with the formats of ``shape_formats.py``, for the
output chosen: ``instance`` (each object) writes COCO, YOLO-seg, CVAT XML or mask PNG (``masks``:
``masks/<stem>.png`` with the id of the object of each pixel, ``classes.txt`` and ``instances.json``);
``semantic`` (the class of each pixel, the later object winning where two overlap) writes mask PNG
(``masks/<stem>.png`` with the class of each pixel and ``classes.txt``) or ``mask_classes``
(``masks/<class>/<stem>.png``, one binary PNG per class).
"""

from collections.abc import Sequence
from functools import partial
from pathlib import Path

from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.errors_data import ExportFolderNotEmpty
from continuous_learning.core.job import Job
from continuous_learning.core.job_entry import JobContext
from continuous_learning.core.restart import Resume
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.storage import JsonObject, write_json
from continuous_learning.data.export.files import (
    Written,
    copy_all,
    label_cells,
    roll_back,
    write_boxes,
    write_csv,
    write_error,
    write_shapes,
)
from continuous_learning.data.export.held_back import LEFT_OUT_KEY
from continuous_learning.data.export.manifest import build_manifest, objects_key
from continuous_learning.data.export.plan import (
    BUSY_REASON,
    CSV_FILE,
    EXPORT_DATASET,
    FAILED_KEPT,
    MANIFEST_FILE,
    UNCONFIRMED_KEY,
    ExportItem,
    ExportOptions,
    ExportPick,
    ExportPlan,
    export_args,
    pick_export,
    plan_picked,
)
from continuous_learning.data.formats.boxes import YOLO
from continuous_learning.data.formats.yolo import keeps_numbers
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.tags import Tags
from continuous_learning.labeling.classes.constants import SHAPE_TYPES
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.tasks import Tasks

RENUMBERED_KEY = "renumbered"  # in the counts of a YOLO export: the classes were numbered by position

RESUME_DATASET = "data.export"  # how ``remakes.resume_dataset`` is named in the ``Resume`` of its job


def run_export(images: Images, plan: ExportPlan, folder: Path, context: JobContext) -> JsonObject:
    """Copy the images of a plan to a folder and write ``labels.csv`` and ``manifest.json``.

    The project is marked busy meanwhile (images cannot be removed from it). A cancel, a full disk or a failed
    write removes everything the job created.

    Args:
        images: the image store (it marks the project busy).
        plan: what to export.
        folder: the export folder, as returned by ``check_export_folder``.
        context: the context of the job.

    Returns:
        The result: ``folder``, ``layout``, ``counts`` (images, labeled, unlabeled, masks, classes, failed,
            and ``kept_to_measure_left_out`` when the scope ``labeled`` left images kept to measure out,
            ``not_confirmed_left_out`` when an export of images left objects of a track nobody confirmed out),
        ``failed`` (up to 200 images that could not be copied, with the code of the reason),
        ``failed_omitted`` and ``cancelled`` (then nothing was left in the folder).

    Raises:
        ExportFolderNotEmpty: if the folder got files after it was checked.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write in the folder.
        WriteFailed: if a file cannot be written.
    """
    with images.projects.busy(plan.project.id, BUSY_REASON):
        return _export(plan, folder, context)


def run_picked(
    stores: tuple[Images, Labels, Tasks | None, Tags | None],
    picked: ExportPick,
    options: ExportOptions,
    folder: Path,
    context: JobContext,
) -> JsonObject:
    """Plan the export of the images picked when it was queued, then do it (see ``run_export``).

    The boxes and shapes of each image are read here, in the job, not in the request that queued it.

    Args:
        stores: the image, label, task and tag stores (the last two may be None).
        picked: what ``pick_export`` gave.
        options: what to export.
        folder: the export folder, as returned by ``check_export_folder``.
        context: the context of the job.

    Returns:
        The result of ``run_export``.
    """
    images, labels, tasks, tags = stores
    with images.projects.busy(picked.project.id, BUSY_REASON):
        context.progress(0, len(picked.chosen))
        plan = plan_picked(images, labels, picked, options, tasks, tags)
        return _export(plan, folder, context)


def _export(plan: ExportPlan, folder: Path, context: JobContext) -> JsonObject:
    """Do the export of ``run_export``: create the folder, copy, write the two index files.

    Args:
        plan: what to export.
        folder: the export folder.
        context: the context of the job.

    Returns:
        The result of the job.

    Raises:
        ExportFolderNotEmpty: if the folder got files after it was checked.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write in the folder.
        WriteFailed: if a file or the folder cannot be written.
    """
    if folder.exists() and any(folder.iterdir()):
        raise ExportFolderNotEmpty(str(folder))
    written = Written(folder, not folder.exists())
    try:
        if written.root_is_new:
            try:
                folder.mkdir()
            except OSError as error:
                raise write_error(folder, error) from error
        copied, masks, failed, stopped = copy_all(plan, written, context)
        if stopped:
            roll_back(written)
            return _result(plan, folder, [], 0, failed, True)
        losses: JsonObject = {}
        if plan.options.annotation_type in SHAPE_TYPES:
            losses = write_shapes(plan, copied, written)
        elif plan.options.format:
            write_boxes(plan, copied, written)
        else:
            with_reference = any(
                item.reference is not None or item.reference_classes or item.reference_none for item in copied
            )
            with_tags = any(item.tags for item in copied)
            rows = [
                [
                    item.record.id,
                    item.image.target.as_posix(),
                    *label_cells(plan, item, with_reference, with_tags),
                ]
                for item in copied
            ]
            write_csv(folder / CSV_FILE, rows, with_reference, with_tags)
            written.files.append(folder / CSV_FILE)
        write_json(folder / MANIFEST_FILE, build_manifest(plan, copied, masks, losses))
    except BaseException:
        roll_back(written)
        raise
    return _result(plan, folder, copied, masks, failed, False, losses)


def _result(
    plan: ExportPlan,
    folder: Path,
    copied: Sequence[ExportItem],
    masks: int,
    failed: Sequence[JsonObject],
    cancelled: bool,
    losses: JsonObject | None = None,
) -> JsonObject:
    """Build the result of the job.

    Args:
        plan: the plan.
        folder: the export folder.
        copied: the items copied (none after a cancel).
        masks: the masks copied.
        failed: the images that could not be copied.
        cancelled: True when the job was cancelled.
        losses: what the format of polygons and masks could not keep (see ``write_shapes``).

    Returns:
        The JSON result (see ``run_export``); the counts of a YOLO export say how many classes were numbered
        by position (``renumbered``) when they have no number of a YOLO source to keep (``keeps_numbers``).
    """
    boxes = bool(plan.options.format)
    classes = plan.project.classes_of(plan.options.annotation_type)
    labeled = [item for item in copied if (item.labeled if boxes else item.class_id is not None)]
    counts: JsonObject = {
        "images": len(copied),
        "labeled": len(labeled),
        "unlabeled": len(copied) - len(labeled),
        "masks": masks,
        "classes": len({class_number for item in copied for class_number in item.class_numbers})
        if boxes
        else len({item.class_id for item in labeled}),
        "failed": len(failed),
    }
    if boxes:
        counts[objects_key(plan.options.annotation_type)] = sum(len(item.class_numbers) for item in copied)
    if plan.held_back:
        counts[LEFT_OUT_KEY] = plan.held_back
    if plan.unconfirmed:
        counts[UNCONFIRMED_KEY] = plan.unconfirmed
    if plan.options.format == YOLO and not keeps_numbers(classes):
        counts[RENUMBERED_KEY] = len(classes)
    counts.update(losses or {})
    return {
        "folder": str(folder),
        "layout": plan.options.format or plan.options.layout,
        "counts": counts,
        "failed": list(failed[:FAILED_KEPT]),
        "failed_omitted": max(0, len(failed) - FAILED_KEPT),
        "cancelled": cancelled,
    }


def submit_export(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    folder: Path,
    options: ExportOptions,
    tasks: Tasks | None = None,
    tags: Tags | None = None,
) -> Job:
    """Check an export, fix its images and queue it (the job plans the rest).

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        folder: the export folder, as returned by ``check_export_folder``.
        options: what to export.
        tasks: the task store (see ``plan_picked``).
        tags: the tag store (see ``plan_picked``).

    Returns:
        The queued ``export_dataset`` job.

    Raises:
        DiskSpaceLow: if the drive it writes to has too little free space.
        ProjectNotFound: if there is no such project.
        TaskNotFound: if ``options.task`` is not a task of the project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the label of the annotation type is not the class of the whole image.
        NothingToExport: if no image matches.
    """
    picked = pick_export(images, labels, project_id, options, tasks)
    run = partial(run_picked, (images, labels, tasks, tags), picked, options, folder)
    params: dict[str, str | int] = {
        "folder": str(folder),
        "scope": options.scope,
        "layout": options.layout,
        "masks": int(options.include_masks),
        "type": options.annotation_type,
        "images": len(picked.chosen),
    }
    if options.format:
        params["format"] = options.format
    if options.annotation_type in SHAPE_TYPES:
        params["output"] = options.output
    if options.task is not None:
        params["task"] = options.task
    if options.video:
        params["video"] = options.video
    require_free_space(folder)
    resume = Resume(RESUME_DATASET, export_args(project_id, folder, options))
    return scheduler.submit(EXPORT_DATASET, run, project_id, params, resume=resume)
