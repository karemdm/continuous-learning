"""The boxes of a training set: each part written as COCO or YOLO, in the layout trainers read.

Each part is laid out the way the export of boxes lays out a whole export, so a part also imports back on its
own (``importing/box_*.py``)::

    coco   <out>/<part>/images/<file>, <out>/<part>/annotations.json     (category ids from 1)
    yolo   <out>/<part>/images/<file>, <out>/<part>/labels/<stem>.txt    (``class cx cy w h``, relative)
           <out>/data.yaml, <out>/classes.txt                            (``<part>: <part>/images``, names)

The boxes are those of the label; an image kept to measure (in ``test`` only, when included) leaves with the
boxes it is kept with.
"""

from collections.abc import Sequence
from dataclasses import replace
from pathlib import PurePosixPath

from continuous_learning.data.export.files import Written, write_box_labels, write_text
from continuous_learning.data.export.plan import ExportItem, ExportOptions, ExportPlan, plan_objects
from continuous_learning.data.export.split import PARTS, Split
from continuous_learning.data.export.training_manifest import part_of
from continuous_learning.data.formats import boxes as box_formats
from continuous_learning.data.formats import yolo
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.projects.project_models import Project

BOX_FORMATS: tuple[str, ...] = (box_formats.COCO, box_formats.YOLO)


def under_part(item: ExportItem, part: str) -> ExportItem:
    """Move an item of an export into the folder of a part.

    Args:
        item: the item (its image under ``images/``).
        part: the part.

    Returns:
        The same item with its image under ``<part>/images/``.
    """
    target = PurePosixPath(part, *item.image.target.parts)
    return replace(item, image=replace(item.image, target=target))


def object_items(
    images: Images, labels: Labels, project: Project, options: ExportOptions, split: Split
) -> list[ExportItem]:
    """Place the images of a split, with their boxes, in the folders of their parts.

    Args:
        images: the image store.
        labels: the label store.
        project: the project.
        options: the type and the format (``include_reference`` takes the boxes of the images kept to
            measure).
        split: the split.

    Returns:
        The items, part by part and by image id inside a part, each with the boxes learning learns from
        (``plan.examples``) and its image under ``<part>/images/`` (file stems unique inside a part for YOLO).
    """
    records = images.load(project.id)
    items: list[ExportItem] = []
    for part in PARTS:
        chosen = [(records[image_id], None) for image_id in split.parts[part]]
        if chosen:
            planned = plan_objects(images, labels, project, options, chosen, None, examples_only=True)
            items.extend(under_part(item, part) for item in planned.items)
    return items


def write_box_parts(plan: ExportPlan, copied: Sequence[ExportItem], written: Written) -> None:
    """Write the label files of each part, and for YOLO the ``data.yaml`` and ``classes.txt`` of the set.

    Args:
        plan: the plan of the export (its options say the type and the format).
        copied: the items that were copied.
        written: what the job has created.

    Raises:
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        ExportWriteFailed: if a file cannot be written.
    """
    filled: list[str] = []
    for part in PARTS:
        inside = [item for item in copied if part_of(item) == part]
        if inside:
            filled.append(part)
            write_box_labels(plan, inside, written, written.root / part)
    if plan.options.format == box_formats.YOLO:
        classes = plan.project.classes_of(plan.options.annotation_type)
        root = written.root
        source = plan.project.source_names_of(plan.options.annotation_type)
        write_text(written, root / box_formats.YOLO_CLASSES, yolo.yolo_classes(classes, source))
        write_text(written, root / box_formats.YOLO_YAML, yolo.yolo_split_yaml(classes, filled, source))
