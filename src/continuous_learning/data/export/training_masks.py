"""The polygons and masks of a training set: each part written as mask PNGs, the files segmentation reads.

Each part is laid out the way the export of mask PNGs lays out a whole export, so a part also imports back on
its own (``importing/segmentation``)::

    <out>/<part>/images/<file>
    <out>/<part>/masks/<stem>.png      semantic: the class of each pixel (0 the background, value n is line n
                                       of classes.txt); instance: the object of each pixel (0 for none)
    <out>/<part>/classes.txt           ``background``, then the classes of the type, one per line
    <out>/<part>/instances.json        instance only: the class of each object of each mask

Polygons are drawn into the PNG. An image kept to measure (in ``test`` only, when included) leaves with the
objects it is kept with.
"""

from collections.abc import Sequence

from continuous_learning.data.export.files import Written, shape_images, write_mask_pngs
from continuous_learning.data.export.plan import ExportItem, ExportPlan
from continuous_learning.data.export.split import PARTS
from continuous_learning.data.export.training_manifest import part_of
from continuous_learning.data.formats import shapes as shape_formats

MASK_OUTPUTS: tuple[str, ...] = (shape_formats.SEMANTIC, shape_formats.INSTANCE)


def write_mask_parts(plan: ExportPlan, copied: Sequence[ExportItem], written: Written) -> None:
    """Write the mask PNGs of each part with ``classes.txt`` (and ``instances.json`` for objects).

    Args:
        plan: the plan of the export (its options say the type and the output).
        copied: the items that were copied.
        written: what the job has created.

    Raises:
        DamagedFile: if the file of a mask cannot be read.
        DiskFull: if the disk has no space left.
        ExportFolderNotWritable: if this program may not write there (permissions).
        ExportWriteFailed: if a file cannot be written.
    """
    for part in PARTS:
        inside = [item for item in copied if part_of(item) == part]
        if inside:
            write_mask_pngs(plan, shape_images(inside), written, written.root / part)
