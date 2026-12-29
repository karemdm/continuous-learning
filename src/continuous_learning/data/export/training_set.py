"""Export a frozen training set: the labelled images of a type split into ``train``, ``val`` and ``test``.

The split is ``split.split_images`` over the images ``split_preview.collect_images`` takes (the images the
preview counts: those learning learns from, ``filters.teaches``, so a label accepted in a batch stays out, and
of an image of boxes only the boxes that are examples go in, ``plan.examples``). Each part is a folder of the
export, written the way the export of class folders writes ``images/`` (the same file names, the same
rollback, nothing ever overwritten)::

    <out>/train/<class name>/<file>     the images of each part, one folder per class (``_unlabeled`` for an
    <out>/val/<class name>/<file>       image with no class); an image kept to measure is in the folder of the
    <out>/test/<class name>/<file>      class it is kept with, in ``test`` only
    <out>/manifest.json                 the seed, shares, classes, counts, app version and a sha256 of the
                                        file list of each part (``training_manifest.py``)

A type of boxes (``detection``) writes each part as COCO or YOLO instead (``training_boxes.py``), and a type
of polygons and masks (``segmentation``) as mask PNGs (``training_masks.py``): the images of a part in
``<part>/images/`` and their labels next to them. Anomaly keeps class folders the way MVTec AD lays them out:
the Normal images in ``good``, each defect class in its folder, and the masks kept with an image in
``<part>/ground_truth/<class folder>/<stem>_mask.png``. A project with several classes per image cannot sort
an image into one folder, so each part is laid out as the export with a CSV: the images in ``<part>/images/``
and ``<part>/labels.csv`` with every class of each image (``_none`` for an image labelled with none of them),
the file paths from the folder of the part, which the import of a labelled CSV reads.

The same seed and the same labels give the same files, byte for byte: the images of a part are named in the
order of their ids, the class folders in the order of the classes of the type, and the manifest has no time.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path, PurePosixPath

from continuous_learning.core.disk_space import require_free_space
from continuous_learning.core.errors_data import (
    ExportFolderNotEmpty,
    ExportOutputFormat,
    NothingToExport,
    TrainingSetFormat,
)
from continuous_learning.core.errors_projects import TypeNotAvailable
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
    write_csv,
    write_error,
)
from continuous_learning.data.export.plan import (
    BUSY_REASON,
    CSV_FILE,
    EXPORT_DATASET,
    FAILED_KEPT,
    IMAGES_FOLDER,
    MANIFEST_FILE,
    ExportFile,
    ExportItem,
    ExportOptions,
    ExportPlan,
    Namer,
    class_folder,
    export_args,
    image_file_name,
)
from continuous_learning.data.export.split import PARTS, Split, SplitImage, SplitOptions, split_images
from continuous_learning.data.export.split_preview import collect_images
from continuous_learning.data.export.training_boxes import BOX_FORMATS, object_items, write_box_parts
from continuous_learning.data.export.training_manifest import build_training_manifest, part_of
from continuous_learning.data.export.training_masks import MASK_OUTPUTS, write_mask_parts
from continuous_learning.data.formats import boxes as box_formats
from continuous_learning.data.formats import shapes as shape_formats
from continuous_learning.data.media.images import Images
from continuous_learning.data.media.masks import GROUND_TRUTH_FOLDER
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.image_records import ImageRecord
from continuous_learning.projects.project_models import (
    ANOMALY,
    CLASSIFICATION,
    DETECTION,
    SEGMENTATION,
    Project,
    require_type,
)
from continuous_learning.projects.type_specs import TYPE_SPECS

TRAINING_SET = "training_set"
RESUME_TRAINING = (
    "data.export_training"  # how ``remakes.resume_training`` is named in the ``Resume`` of its job
)
TRAINING_TYPES: tuple[str, ...] = tuple(TYPE_SPECS)
NORMAL_FOLDER = "good"  # the folder of the Normal images of anomaly, as in MVTec AD


@dataclass(frozen=True)
class TrainingPlan:
    """Everything a training set export will do, decided before anything is written.

    Attributes:
        export: the images to copy, each with its class and a target under the folder of its part.
        split: the split options (shares, seed, stratification, grouping, images kept to measure).
        parts: the image ids of each part.
        source: for the data of a version, what the manifest says instead of the split options (the version,
            and where its check images come from); None for a split.
    """

    export: ExportPlan
    split: SplitOptions
    parts: dict[str, tuple[str, ...]]
    source: JsonObject | None = None

    @property
    def project(self) -> Project:
        """Give the project exported.

        Returns:
            The project of the plan.
        """
        return self.export.project


def plan_training_set(
    images: Images,
    labels: Labels,
    project_id: str,
    annotation_type: str,
    options: SplitOptions,
    export_format: str = "",
    output: str = shape_formats.SEMANTIC,
) -> TrainingPlan:
    """Split the labelled images of a type and decide where each one goes, without writing anything.

    Args:
        images: the image store.
        labels: the label store.
        project_id: the project id.
        annotation_type: the annotation type exported (``TRAINING_TYPES``).
        options: the shares, seed, stratification, grouping and whether the images kept to measure go in.
        export_format: for a type of boxes, ``coco`` (when empty) or ``yolo``; ignored for class folders.
        output: for polygons and masks, ``semantic`` (the class of each pixel) or ``instance`` (each object).

    Returns:
        The plan.

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the type is not one a training set can be exported for yet.
        TrainingSetFormat: if a type of boxes or of masks is asked in a format it is not written in.
        ExportOutputFormat: if polygons and masks are asked with an output other than the two above.
        SplitShares: if the shares are not valid.
        NothingToExport: if the type has no labelled image.
    """
    project = images.projects.get(project_id)
    require_type(project, annotation_type)
    if annotation_type not in TRAINING_TYPES:
        raise TypeNotAvailable(annotation_type, ", ".join(TRAINING_TYPES))
    export_options = training_options(annotation_type, export_format, output, options.measure)
    found = collect_images(labels, project_id, annotation_type)
    return plan_parts(images, labels, project, export_options, found, split_images(found, options), options)


def plan_parts(
    images: Images,
    labels: Labels,
    project: Project,
    export_options: ExportOptions,
    found: list[SplitImage],
    split: Split,
    options: SplitOptions,
    source: JsonObject | None = None,
) -> TrainingPlan:
    """Decide where each image of the parts goes, once the parts are known.

    Args:
        images: the image store.
        labels: the label store.
        project: the project.
        export_options: the type and the format (``training_options``).
        found: the images that can go in, with their classes (``collect_images``).
        split: the image ids of each part (a split, or the images of a version).
        options: the split options.
        source: for the data of a version, what the manifest says instead of the split options.

    Returns:
        The plan.

    Raises:
        NothingToExport: if every part is empty.
    """
    if not any(split.parts.values()):
        raise NothingToExport
    if export_options.format:
        items = object_items(images, labels, project, export_options, split)
    else:
        items = class_items(images, project, export_options.annotation_type, found, split)
    return TrainingPlan(ExportPlan(project, export_options, items), options, split.parts, source)


def training_options(annotation_type: str, export_format: str, output: str, measure: bool) -> ExportOptions:
    """Choose the format of a training set.

    Args:
        annotation_type: the annotation type (one of ``TRAINING_TYPES``).
        export_format: the format asked (empty takes the default).
        output: for polygons and masks, ``semantic`` or ``instance``.
        measure: True when the images kept to measure go in (they leave with their reference objects).

    Returns:
        The options of the export: ``coco`` or ``yolo`` for boxes, ``masks`` for polygons and masks, no format
        for class folders (classification and anomaly).

    Raises:
        TrainingSetFormat: if a type of boxes or of masks is asked in a format it is not written in.
        ExportOutputFormat: if polygons and masks are asked with an output other than ``semantic`` or
            ``instance``.
    """
    chosen = ""
    if annotation_type == DETECTION:
        chosen = export_format or box_formats.COCO
        if chosen not in BOX_FORMATS:
            raise TrainingSetFormat(export_format, annotation_type)
    elif annotation_type == SEGMENTATION:
        chosen = export_format or shape_formats.MASKS
        if chosen != shape_formats.MASKS:
            raise TrainingSetFormat(export_format, annotation_type)
        if output not in MASK_OUTPUTS:
            raise ExportOutputFormat(chosen, output)
    return ExportOptions(
        annotation_type=annotation_type, format=chosen, output=output, include_reference=measure
    )


def class_items(
    images: Images, project: Project, annotation_type: str, found: list[SplitImage], split: Split
) -> list[ExportItem]:
    """Place the images of a split in the class folders of their parts.

    Args:
        images: the image store.
        project: the project.
        annotation_type: the annotation type.
        found: the images that were split, with their classes.
        split: the split.

    Returns:
        The items, part by part and by image id inside a part; ``class_id`` is the class of the image (the one
        it is kept with, for an image kept to measure), and the target is ``<part>/<class folder>/<file>``.
        With several classes per image the target is ``<part>/images/<file>`` and the item holds every class
        (``none_of_these`` when it has none). For anomaly the Normal class is the folder ``good`` and the
        masks kept with an image go to ``<part>/ground_truth/<class folder>/<stem>_mask.png`` (the layout of
        MVTec AD).
    """
    records = images.load(project.id)
    by_id = {item.image_id: item for item in found}
    namer = Namer()
    folders: dict[str | None, str] = {}
    anomaly = annotation_type == ANOMALY
    sets = has_class_sets(project, annotation_type)
    for entry in project.classes_of(annotation_type):  # the folder names never depend on the images
        if anomaly and entry.reserved:
            folders[entry.id] = namer.unique("", NORMAL_FOLDER)
    for entry in () if sets else project.classes_of(annotation_type):
        class_folder(entry.id, project, namer, folders)
    items: list[ExportItem] = []
    for part in PARTS:
        for image_id in split.parts[part]:
            record = records[image_id]
            classes = by_id[image_id].classes
            class_id = classes[0] if classes else None
            sub = IMAGES_FOLDER if sets else class_folder(class_id, project, namer, folders)
            name = namer.unique(f"{part}/{sub}", image_file_name(record))
            source = images.original_path(record.id, record.extension)
            image = ExportFile(source, PurePosixPath(part, sub, name))
            masks = ground_truth(images, record, image.target, namer) if anomaly else ()
            items.append(
                ExportItem(
                    record,
                    class_id,
                    None,
                    image,
                    masks,
                    classes=classes if sets else (),
                    none_of_these=sets and not classes,
                )
            )
    return items


def has_class_sets(project: Project, annotation_type: str) -> bool:
    """Tell whether a training set lists the classes of each image in a CSV instead of class folders.

    Args:
        project: the project.
        annotation_type: the annotation type exported.

    Returns:
        True for the classification of a project with several classes per image.
    """
    return project.multi_label and annotation_type == CLASSIFICATION


def write_class_sets(plan: ExportPlan, copied: Sequence[ExportItem], written: Written) -> None:
    """Write the ``labels.csv`` of each part of a training set with several classes per image.

    Args:
        plan: the plan of the export.
        copied: the items that were copied (an image that could not be copied has no row).
        written: what the export wrote so far (the files are added to it).
    """
    for part in PARTS:
        rows = [
            [item.record.id, PurePosixPath(*item.image.target.parts[1:]).as_posix(), *label_cells(plan, item)]
            for item in copied
            if part_of(item) == part
        ]
        if rows:
            target = written.root / part / CSV_FILE
            write_csv(target, rows)
            written.files.append(target)


def ground_truth(
    images: Images, record: ImageRecord, target: PurePosixPath, namer: Namer
) -> tuple[ExportFile, ...]:
    """Place the masks kept with an image of anomaly the way MVTec AD keeps them.

    Args:
        images: the image store.
        record: the image.
        target: where the image goes, ``<part>/<class folder>/<file>``.
        namer: reserves the file names.

    Returns:
        One file per mask, ``<part>/ground_truth/<class folder>/<stem>_mask<ext>`` (``_mask2``... for the next
        ones), which the import of class folders pairs with the image again.
    """
    part, sub, name = target.parts
    folder = PurePosixPath(part, GROUND_TRUTH_FOLDER, sub)
    stem = PurePosixPath(name).stem
    found: list[ExportFile] = []
    for number, mask in enumerate(record.masks, 1):
        wanted = f"{stem}_mask{'' if number == 1 else number}{mask.ext}"
        found.append(
            ExportFile(images.mask_path(mask.id, mask.ext), folder / namer.unique(str(folder), wanted))
        )
    return tuple(found)


def run_training_export(images: Images, plan: TrainingPlan, folder: Path, context: JobContext) -> JsonObject:
    """Copy the images of a training set to a folder and write ``manifest.json``.

    The project is marked busy meanwhile. A cancel, a full disk or a failed write removes everything the job
    created.

    Args:
        images: the image store (it marks the project busy).
        plan: what to export.
        folder: the export folder, as returned by ``check_export_folder``.
        context: the context of the job.

    Returns:
        The result: ``folder``, ``layout`` (``training_set``), ``counts`` (``images``, the images of each part
        and ``failed``), ``failed`` (up to 200 images that could not be copied, with the code of the reason),
        ``failed_omitted`` and ``cancelled`` (then nothing was left in the folder).

    Raises:
        ExportFolderNotEmpty: if the folder got files after it was checked.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write in the folder.
        WriteFailed: if a file cannot be written.
    """
    with images.projects.busy(plan.project.id, BUSY_REASON):
        return write_training_set(plan, folder, context)


def write_training_set(plan: TrainingPlan, folder: Path, context: JobContext) -> JsonObject:
    """Do the export of ``run_training_export``: create the folder, copy, write the manifest.

    Args:
        plan: what to export.
        folder: the export folder.
        context: the context of the job.

    Returns:
        The result of the job (see ``run_training_export``).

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
        copied, _, failed, stopped = copy_all(plan.export, written, context)
        if stopped:
            roll_back(written)
            return training_result(folder, [], failed, True)
        if plan.export.options.format == shape_formats.MASKS:
            write_mask_parts(plan.export, copied, written)
        elif plan.export.options.format:
            write_box_parts(plan.export, copied, written)
        elif has_class_sets(plan.project, plan.export.options.annotation_type):
            write_class_sets(plan.export, copied, written)
        files = [path.relative_to(folder).as_posix() for path in written.files]
        written.files.append(folder / MANIFEST_FILE)
        manifest = build_training_manifest(
            plan.project, plan.export.options, plan.split, copied, files, plan.source
        )
        write_json(folder / MANIFEST_FILE, manifest)
    except BaseException:
        roll_back(written)
        raise
    return training_result(folder, copied, failed, False)


def training_result(
    folder: Path, copied: list[ExportItem], failed: list[JsonObject], cancelled: bool
) -> JsonObject:
    """Build the result of a training set export.

    Args:
        folder: the export folder.
        copied: the items copied (none after a cancel).
        failed: the images that could not be copied.
        cancelled: True when the job was cancelled.

    Returns:
        The JSON result (see ``run_training_export``).
    """
    counts: JsonObject = {"images": len(copied), "failed": len(failed)}
    for part in PARTS:
        counts[part] = sum(1 for item in copied if part_of(item) == part)
    return {
        "folder": str(folder),
        "layout": TRAINING_SET,
        "counts": counts,
        "failed": list(failed[:FAILED_KEPT]),
        "failed_omitted": max(0, len(failed) - FAILED_KEPT),
        "cancelled": cancelled,
    }


def submit_training_export(
    scheduler: Scheduler,
    images: Images,
    labels: Labels,
    project_id: str,
    folder: Path,
    annotation_type: str,
    options: SplitOptions,
    export_format: str = "",
    output: str = shape_formats.SEMANTIC,
) -> Job:
    """Plan a training set export and queue it.

    Args:
        scheduler: the job queue.
        images: the image store.
        labels: the label store.
        project_id: the project id.
        folder: the export folder, as returned by ``check_export_folder``.
        annotation_type: the annotation type exported.
        options: the split options.
        export_format: for a type of boxes, ``coco`` (when empty) or ``yolo``.
        output: for polygons and masks, ``semantic`` or ``instance``.

    Returns:
        The queued ``export_dataset`` job (its ``layout`` parameter is ``training_set``, and ``format`` names
        the format of boxes).

    Raises:
        ProjectNotFound: if there is no such project.
        TypeNotFound: if the project does not have the annotation type.
        TypeNotAvailable: if the type is not one a training set can be exported for yet.
        TrainingSetFormat: if a type of boxes or of masks is asked in a format it is not written in.
        ExportOutputFormat: if polygons and masks are asked with another output.
        SplitShares: if the shares are not valid.
        NothingToExport: if the type has no labelled image.
    """
    plan = plan_training_set(images, labels, project_id, annotation_type, options, export_format, output)
    asked = {**export_args(project_id, folder, options), "annotation_type": annotation_type}
    resume = Resume(RESUME_TRAINING, {**asked, "export_format": export_format, "output": output})
    return queue_training_plan(scheduler, images, plan, folder, resume)


def queue_training_plan(
    scheduler: Scheduler, images: Images, plan: TrainingPlan, folder: Path, resume: Resume | None = None
) -> Job:
    """Queue the export of a training set that was planned.

    Args:
        scheduler: the job queue.
        images: the image store.
        plan: what to export.
        folder: the export folder, as returned by ``check_export_folder``.
        resume: how to queue it again when it is still waiting at a restart, or None.

    Returns:
        The queued ``export_dataset`` job: ``layout`` ``training_set``, the ``type``, and the ``seed`` and
        ``shares`` of a split or the ``version`` whose data it is; ``format`` and ``output`` when they apply.

    Raises:
        DiskSpaceLow: if the drive it writes to has too little free space.
    """
    options = plan.split
    params: dict[str, str | int] = {
        "folder": str(folder),
        "layout": TRAINING_SET,
        "type": plan.export.options.annotation_type,
        "images": len(plan.export.items),
    }
    if plan.source is None:
        params["seed"] = options.seed
        params["shares"] = "/".join(str(share) for share in options.shares)
    else:
        params["version"] = int(plan.source["version"])
    if plan.export.options.format:
        params["format"] = plan.export.options.format
    if plan.export.options.format == shape_formats.MASKS:
        params["output"] = plan.export.options.output
    run = partial(run_training_export, images, plan, folder)
    require_free_space(folder)
    return scheduler.submit(EXPORT_DATASET, run, plan.project.id, params, resume=resume)
