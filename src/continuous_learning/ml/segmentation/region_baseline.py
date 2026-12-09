"""A trivial baseline for a version of regions: where each class usually is, whatever the image shows.

For context on the card of a ``region_probs`` version, the reference images are also measured on the answer
of a model that does not look at the image: the **position prior**. Each support image (the dataset view the
version learned from) is painted into its class map (the later object wins, as in ``labeling/shapes``),
pooled into a ``GRID`` x ``GRID`` grid as the share of each class in each cell and averaged over the images.
Every image gets the same probabilities, so the measure says how much of the mIoU of the version the layout of
the images alone gives. NumPy only.
"""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image

from continuous_learning.core.storage import JsonObject
from continuous_learning.labeling.shapes.geometry import polygon_to_mask
from continuous_learning.labeling.shapes.shapes import polygon_of

GRID = 32
NAME = "position_prior"
KEPT = ("status", "n", "miou", "dice")  # the numbers of the measure the card keeps for the baseline

__all__ = ["GRID", "NAME", "baseline_summary", "position_prior", "write_prior"]


def line_map(line: JsonObject, classes: Sequence[str]) -> np.ndarray | None:
    """Paint the objects of one line of the dataset view.

    Args:
        line: ``{w, h, objects}``; objects of kind ``mask`` (``png``) or ``polygon``.
        classes: the class ids, label ``i + 1`` for ``classes[i]``.

    Returns:
        uint8 ``(h, w)``, 0 the background; None when the line has no size.
    """
    width, height = int(line.get("w") or 0), int(line.get("h") or 0)
    if width <= 0 or height <= 0:
        return None
    found = np.zeros((height, width), dtype=np.uint8)
    for item in line.get("objects") or []:
        name = str(item.get("class"))
        if name not in classes:
            continue
        if item.get("kind") == "mask":
            with Image.open(str(item["png"])) as image:
                grey = image.convert("L")
                if grey.size != (width, height):
                    grey = grey.resize((width, height), Image.Resampling.NEAREST)
                pixels = np.asarray(grey) > 0
        elif item.get("kind") == "polygon":
            pixels = polygon_to_mask(polygon_of(item), width, height)
        else:
            continue
        found[pixels] = classes.index(name) + 1
    return found


def pooled(found: np.ndarray, count: int) -> np.ndarray:
    """Pool a class map into the share of each label in each cell of the grid.

    Args:
        found: uint8 ``(h, w)``.
        count: the number of labels, background included.

    Returns:
        float64 ``(count, GRID, GRID)``.
    """
    small = Image.fromarray(found).resize((GRID * 4, GRID * 4), Image.Resampling.NEAREST)
    cells = np.asarray(small).reshape(GRID, 4, GRID, 4)
    result: np.ndarray = np.stack([(cells == label).mean(axis=(1, 3)) for label in range(count)])
    return result


def position_prior(lines: Sequence[JsonObject], classes: Sequence[str]) -> np.ndarray:
    """Average the class maps of the support into one grid of probabilities per class.

    Args:
        lines: the dataset view the version learned from.
        classes: the class ids of the version.

    Returns:
        float16 ``(len(classes), GRID, GRID)`` in 0 to 1 (zeros without any line).
    """
    total = np.zeros((len(classes) + 1, GRID, GRID))
    seen = 0
    for line in lines:
        found = line_map(line, classes)
        if found is None:
            continue
        total += pooled(found, len(classes) + 1)
        seen += 1
    result: np.ndarray = (total[1:] / max(seen, 1)).clip(0.0, 1.0).astype(np.float16)
    return result


def write_prior(folder: Path, image_ids: Sequence[str], classes: Sequence[str], probs: np.ndarray) -> None:
    """Write the same ``regions/<id>.npz`` for every image.

    Args:
        folder: the folder of the files.
        image_ids: the images.
        classes: the class ids, in the order of the planes.
        probs: float16 ``(C, GRID, GRID)``.
    """
    folder.mkdir(parents=True, exist_ok=True)
    names = np.array(list(classes), dtype="U32")
    for image_id in image_ids:
        np.savez(folder / f"{image_id}.npz", classes=names, probs=probs)


def baseline_summary(summary: JsonObject) -> JsonObject:
    """Keep the numbers of the measure of the baseline that the card shows.

    Args:
        summary: the summary of ``segmentation/measure.measure_reference`` on the prior.

    Returns:
        ``{name, status, n, miou, dice}`` (the keys the summary has).
    """
    return {"name": NAME, **{key: summary[key] for key in KEPT if key in summary}}
