"""Reading polygons from a YOLO-seg folder: one ``.txt`` per image with ``class x1 y1 x2 y2 ...`` lines.

The folder, the label file of each image and the class names are found as for boxes (``box_yolo.py``). A line
is a class number and at least 3 points relative to the image (0 to 1). A line of five or six numbers is a box
(``shape_kind``); any other line is refused (``shape_invalid``). The lines keep their order, the order of
the objects of each image. An image with no label file is not imported
(``unlisted``); one whose label file is empty is imported with no shape.
"""

import os
from pathlib import Path

from continuous_learning.data.importing.detection.box_scan import YOLO, image_size
from continuous_learning.data.importing.detection.box_yolo import (
    BOX_VALUES,
    LABELS,
    WITH_CONFIDENCE,
    label_path,
    read_lines,
    read_names,
)
from continuous_learning.data.importing.segmentation.shape_scan import (
    RINGS,
    SHAPE_INVALID,
    SHAPE_KIND,
    ImageShapes,
    RawShape,
    ShapeScan,
    relative_ring,
)
from continuous_learning.data.media.image_records import EXTENSIONS, Candidate


def parse_seg_line(line: str, names: list[str], position: int) -> RawShape | str:
    """Read one line of a YOLO-seg label file.

    Args:
        line: ``class x1 y1 x2 y2 ...`` relative to the image.
        names: the class names by number.
        position: the place of the line in the file.

    Returns:
        The polygon, or the reason it was refused (``shape_kind`` for a box, ``shape_invalid`` otherwise).
    """
    tokens = line.split()
    if len(tokens) in (BOX_VALUES, WITH_CONFIDENCE) and tokens[0].isdigit():
        return SHAPE_KIND
    if not tokens or not tokens[0].isdigit():
        return SHAPE_INVALID
    try:
        numbers = [float(token) for token in tokens[1:]]
    except ValueError:
        return SHAPE_INVALID
    ring = relative_ring(numbers, (1, 1))
    if ring is None:
        return SHAPE_INVALID
    number = int(tokens[0])
    name = names[number] if number < len(names) else tokens[0]
    return RawShape(name, RINGS, (ring,), (float(position),))


def scan_yolo_shapes(root: Path) -> ShapeScan:
    """Read a YOLO-seg folder: the images that have a label file, with their polygons.

    Args:
        root: the folder (it holds the images and labels, or ``images`` and ``labels``).

    Returns:
        The scan, with the class names found and the file they came from.

    Raises:
        BoxFileNotReadable: if a label file is too large or is not text.
    """
    names, names_file = read_names([root, root / LABELS, root.parent])
    items: list[ImageShapes] = []
    unlisted = labels_seen = 0
    for folder, subfolders, files in os.walk(root):
        subfolders[:] = sorted(name for name in subfolders if not name.startswith("."))
        for file_name in sorted(files):
            image = Path(folder) / file_name
            if image.suffix.lower() == ".txt" and image.name != (names_file and Path(names_file).name):
                labels_seen += 1
            if file_name.startswith("._") or image.suffix.lower() not in EXTENSIONS:
                continue
            label = next((item for item in label_path(image, root) if item.is_file()), None)
            size = image_size(image) if label is not None else None
            if label is None or size is None:
                unlisted += 1
                continue
            entry = ImageShapes(Candidate(image, image.name, str(image.parent)), size)
            for position, line in enumerate(read_lines(label)):
                made = parse_seg_line(line, names, position)
                if isinstance(made, str):
                    entry.refused.append(made)
                else:
                    entry.shapes.append(made)
            items.append(entry)
    return ShapeScan(YOLO, items, names, [], unlisted, names_file, orphans=max(0, labels_seen - len(items)))
