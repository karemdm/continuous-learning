"""What a geometry check finds, and the limits it uses (the thresholds have named defaults).

A check reads the geometry of the objects of one label and nothing else: no model, no class names. It never
changes a label; it only says which object looks wrong and the numbers behind it, so a screen can show them
and a person can fix the object or ignore the finding (``data/media/geometry_ignores.py``).
"""

from collections.abc import Mapping
from dataclasses import dataclass, field

TINY = "tiny"  # a box, polygon or mask under the area threshold
DUPLICATE = "duplicate"  # two boxes of one class with an IoU above the threshold
INSIDE = "inside"  # a box fully inside another box of the same class
CUT = "cut"  # a box that touches the image edge
SELF_INTERSECTION = "self_intersection"  # a polygon whose outline crosses itself
ISLANDS = "islands"  # a mask with many tiny separate parts

KINDS: tuple[str, ...] = (TINY, DUPLICATE, INSIDE, CUT, SELF_INTERSECTION, ISLANDS)

MIN_AREA_SHARE = 0.0005  # 0.05% of the image
DUPLICATE_IOU = 0.9
EDGE_MARGIN_PX = 0.0  # a box within this many pixels of an edge counts as touching it
ISLAND_PIXELS = 16  # a part of a mask with fewer pixels is a tiny island
ISLAND_COUNT = 5  # a mask with this many tiny islands or more is flagged

EDGE_EPSILON = 1e-6  # coordinates are stored rounded to 1e-6, so a side on the edge may read 1e-6 off


@dataclass(frozen=True)
class Limits:
    """The thresholds of the checks.

    Attributes:
        min_area: the share of the image (0 to 1) under which a box, polygon or mask is tiny.
        duplicate_iou: the IoU above which two boxes of one class are duplicates.
        edge_margin_px: how many pixels from an edge a box still counts as touching it.
        island_pixels: a part of a mask with fewer pixels than this is a tiny island.
        island_count: how many tiny islands make a mask be flagged.
    """

    min_area: float = MIN_AREA_SHARE
    duplicate_iou: float = DUPLICATE_IOU
    edge_margin_px: float = EDGE_MARGIN_PX
    island_pixels: int = ISLAND_PIXELS
    island_count: int = ISLAND_COUNT


@dataclass(frozen=True)
class Issue:
    """One finding about one object.

    Attributes:
        object_id: the stable id of the object in the label (``o3``).
        kind: one of ``KINDS``.
        values: the numbers (and the id of the other object, ``other``) behind it.
    """

    object_id: str
    kind: str
    values: Mapping[str, float | int | str] = field(default_factory=dict)
