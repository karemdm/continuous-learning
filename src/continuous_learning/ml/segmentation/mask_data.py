"""The dataset view a segmentation family learns from: the polygons and masks of the support per image.

``Labels.shape_dataset`` gives the support of the annotation type (docs/models/README.md 2.4,
``needs.data: masks``): the polygons and masks of the images a person marked complete, with ``complete`` and
``absent``; a reference is never in it. The lines are the ones of boxes (``ml/detection/box_data.py``: the
classes with too few objects left out, the path, size and group of each image, ``dataset.jsonl``), with
objects of two kinds:

- ``{"kind": "mask", "class", "png"}``: the path of a 1-bit PNG of the size of the image;
- ``{"kind": "polygon", "class", "points", "holes"}``: vertices relative to the image.

A family whose manifest says ``needs.rasterise: true`` gets no polygon: ``rasterise`` paints each one into a
PNG (pixel centres, even-odd rule, as the labeller does) in the folder of the job and the object becomes a
mask, so the worker reads one kind only. Where the objects of two classes overlap the later one wins, which
is the rule of ``labeling/shapes/shapes.class_map``; negative pixels exist only in the images marked
``complete``.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.shapes.geometry import polygon_to_mask
from continuous_learning.labeling.shapes.mask_pixels import decode_png, encode_png
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, polygon_of
from continuous_learning.ml.detection.box_data import BoxSupport, trainable_boxes
from continuous_learning.ml.segmentation.mask_matching import MaskReference

__all__ = ["RASTER_FOLDER", "rasterise", "rasterised", "reference_masks", "trainable_masks"]

RASTER_FOLDER = "masks"  # in the folder of the job: ``masks/<image id>/<n>.png``


def trainable_masks(view: Sequence[JsonObject], minimum: int) -> BoxSupport:
    """Keep the classes that have at least ``minimum`` polygons and masks in the dataset view.

    Args:
        view: the lines of ``Labels.shape_dataset``.
        minimum: the least objects a class needs (``needs.min_per_class`` of the family).

    Returns:
        The lines restricted to the kept classes (an image left with nothing is dropped, and a class left out
        removes the ``complete`` mark of its image), the kept classes and the count of each class left out.
    """
    return trainable_boxes(view, minimum)


def rasterise(lines: Sequence[JsonObject], folder: Path) -> list[JsonObject]:
    """Turn the polygons of the view lines into mask files in ``folder``.

    Args:
        lines: the lines of ``ml.box_data.view_lines`` (each has ``w`` and ``h``).
        folder: the folder of the job; the files go to ``masks/<image id>/<n>.png`` and its path is created.

    Returns:
        The same lines, every polygon replaced by a mask object with the path of its PNG (the objects keep
        their order; a line with no polygon is returned as it is).
    """
    found: list[JsonObject] = []
    for line in lines:
        if not any(item["kind"] == POLYGON for item in line["objects"]):
            found.append(line)
            continue
        target = folder / RASTER_FOLDER / str(line["image_id"])
        target.mkdir(parents=True, exist_ok=True)
        objects: list[JsonObject] = []
        for number, item in enumerate(line["objects"]):
            if item["kind"] != POLYGON:
                objects.append(item)
                continue
            pixels = polygon_to_mask(polygon_of(item), int(line["w"]), int(line["h"]))
            path = target / f"{number}.png"
            path.write_bytes(encode_png(pixels))
            objects.append({"kind": MASK, "class": item["class"], "png": str(path)})
        found.append({**line, "objects": objects})
    return found


def rasterised(family_needs: Mapping[str, object]) -> bool:
    """Tell whether a family asks for its polygons as masks.

    Args:
        family_needs: the ``needs`` block of its manifest.

    Returns:
        True when ``needs.rasterise`` is true.
    """
    return family_needs.get("rasterise") is True


def reference_masks(line: JsonObject) -> list[MaskReference]:
    """Read the pixels of the objects of a dataset view line.

    Args:
        line: a line of ``view_lines`` (``w``, ``h`` and ``objects`` of kind mask or polygon; an object with
            ``difficult`` true, which ``shape_dataset_item`` writes only when asked, is flagged difficult).

    Returns:
        One reference per object, in order.
    """
    width, height = int(line["w"]), int(line["h"])
    found: list[MaskReference] = []
    for item in line["objects"]:
        if item["kind"] == "mask":
            pixels = decode_png(Path(str(item["png"])).read_bytes(), width, height)
        else:
            pixels = polygon_to_mask(polygon_of(item), width, height)
        found.append(MaskReference(str(item["class"]), pixels, item.get("difficult") is True))
    return found
