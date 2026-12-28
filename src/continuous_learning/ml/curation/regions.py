"""Regions of the similarity map: named, saved selections that remember where they were drawn.

A region keeps the ids it held when it was saved, its outline, a name, a colour, the tag made from it (if
any), the scope it was drawn in (all tasks, or one task) and the name of the layout it was drawn on. The ids
are the truth: a recomputed layout never changes what a region holds, and an outline is only a view of them.
Regions are saved in
``<project>/curation/regions.json``::

    {"format_version": 1, "next": 3, "regions": [{"id": "r1", "name": "...", "color": "#2f6fed",
     "scope": null, "shape": {"kind": "lasso", "points": [[x, y], ...]}, "layout": "<key>:<method>",
     "tag": null, "ids": [...], "created": "<iso>", "updated": "<iso>"}]}

``shape.kind`` is ``box`` (two opposite corners), ``lasso`` (a simplified polygon) or ``hull`` (made from
the images, for a region that came from a cluster or a selection, or that was redrawn on a new layout).
Regions may overlap and an image can be in several. Deleting a region never touches an image or a tag.

One more entry, with the id ``selection``, keeps the last selection opened in the Images tab that was too long
for the address: each one replaces it, the list of regions leaves it out, and a change or a delete of a region
does not reach it.
"""

import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from continuous_learning.core.errors import AppError
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.projects.project_models import refuse_hidden

FORMAT_VERSION = 1
REGIONS_FILE = Path("curation") / "regions.json"
SHAPE_KINDS = ("box", "lasso", "hull")
NAME_MAX = 60
POINTS_MAX = 200
COORD_MAX = 4.0  # the map is drawn in the box -1 to 1
COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")
LAYOUT = re.compile(r"^[0-9a-z]{1,40}:(umap|pca)$")  # what ``map_store.current_layout`` gives
DEFAULT_COLOR = "#2f6fed"
SELECTION_ID = "selection"  # the entry of the selection opened in Images (not a region of the list)


class RegionError(AppError):
    """A region request that cannot be kept (the field says which part)."""

    def __init__(self, field: str) -> None:
        super().__init__("invalid_request", {"field": field})


class RegionNotFound(AppError):
    """The project has no region with this id."""

    def __init__(self, region_id: str) -> None:
        super().__init__("region_not_found", {"region": region_id})


def clean_name(name: str | None, fallback: str) -> str:
    """Check a region name.

    Args:
        name: the name, or None for the fallback.
        fallback: the name to use when none is given.

    Returns:
        The name in Unicode NFC without surrounding spaces.

    Raises:
        RegionError: if the name is empty or longer than ``NAME_MAX``.
        HiddenCharacter: if it has a control, text-direction or other invisible character.
    """
    text = unicodedata.normalize("NFC", fallback if name is None else name).strip()
    if not text or len(text) > NAME_MAX:
        raise RegionError("name")
    refuse_hidden(text)
    return text


def clean_color(color: str | None) -> str:
    """Check a region colour.

    Args:
        color: ``#rrggbb``, or None for the default.

    Returns:
        The colour in lower case.

    Raises:
        RegionError: if it is not ``#rrggbb``.
    """
    if color is None:
        return DEFAULT_COLOR
    if not COLOR.match(color):
        raise RegionError("color")
    return color.lower()


def clean_shape(shape: Mapping[str, object] | None) -> JsonObject:
    """Check an outline.

    Args:
        shape: ``{"kind": "box" | "lasso" | "hull", "points": [[x, y], ...]}``, or None (a hull, later).

    Returns:
        The shape; ``{"kind": "hull", "points": []}`` for None.

    Raises:
        RegionError: if the kind is unknown, a box has not two points, there are too many points or a
            coordinate is not a number in the box of the map.
    """
    if shape is None:
        return {"kind": "hull", "points": []}
    kind = shape.get("kind")
    raw = shape.get("points")
    if kind not in SHAPE_KINDS or not isinstance(raw, list) or len(raw) > POINTS_MAX:
        raise RegionError("shape")
    points: list[list[float]] = []
    for pair in raw:
        if not isinstance(pair, list | tuple) or len(pair) != 2:
            raise RegionError("shape")
        if not all(isinstance(value, int | float) and not isinstance(value, bool) for value in pair):
            raise RegionError("shape")
        if any(abs(float(value)) > COORD_MAX for value in pair):
            raise RegionError("shape")
        points.append([round(float(pair[0]), 4), round(float(pair[1]), 4)])
    if kind == "box" and len(points) != 2:
        raise RegionError("shape")
    return {"kind": kind, "points": points}


def clean_layout(layout: object) -> str | None:
    """Check the name of the layout a region was drawn on.

    Args:
        layout: the name (``<key>:<method>``), or None.

    Returns:
        The name, or None.

    Raises:
        RegionError: if it is not None and not shaped like the name of a layout.
    """
    if layout is None:
        return None
    if not isinstance(layout, str) or not LAYOUT.match(layout):
        raise RegionError("layout")
    return layout


def read_regions(project_dir: Path) -> tuple[int, list[JsonObject]]:
    """Read the regions of a project.

    Args:
        project_dir: the project folder.

    Returns:
        The number the next region takes, and the regions in the order they were made; empty when there is no
        file or it cannot be read.
    """
    path = project_dir / REGIONS_FILE
    if not path.is_file():
        return 1, []
    try:
        data = read_json(path, FORMAT_VERSION)
        regions = [dict(item) for item in data["regions"] if isinstance(item, dict) and "id" in item]
        return int(data["next"]), regions
    except (AppError, KeyError, TypeError, ValueError):
        return 1, []


def write_regions(project_dir: Path, following: int, regions: Sequence[JsonObject]) -> None:
    """Write the regions of a project; none removes the file.

    Args:
        project_dir: the project folder.
        following: the number the next region takes.
        regions: the regions.
    """
    path = project_dir / REGIONS_FILE
    if not regions:
        path.unlink(missing_ok=True)
        return
    write_json(path, {"format_version": FORMAT_VERSION, "next": following, "regions": list(regions)})


def new_region(
    project_dir: Path,
    name: str | None,
    color: str | None,
    scope: int | None,
    shape: Mapping[str, object] | None,
    layout: str | None,
    ids: Iterable[str],
) -> JsonObject:
    """Save a region.

    Args:
        project_dir: the project folder.
        name: its name (``Region <n>`` when None).
        color: ``#rrggbb`` (the default when None).
        scope: the task it was drawn in, or None for all tasks.
        shape: its outline (a hull to make later when None).
        layout: the name of the layout it was drawn on (``map_store.current_layout``).
        ids: the images it holds.

    Returns:
        The region.

    Raises:
        RegionError: if a field is not valid.
    """
    following, regions = read_regions(project_dir)
    stamp = utc_now()
    region: JsonObject = {
        "id": f"r{following}",
        "name": clean_name(name, f"Region {following}"),
        "color": clean_color(color),
        "scope": scope,
        "shape": clean_shape(shape),
        "layout": clean_layout(layout),
        "ids": list(dict.fromkeys(ids)),
        "created": stamp,
        "updated": stamp,
    }
    write_regions(project_dir, following + 1, [*regions, region])
    return region


def keep_selection(project_dir: Path, scope: int | None, ids: Iterable[str]) -> JsonObject:
    """Keep the selection opened in the Images tab, in place of the one kept before.

    Args:
        project_dir: the project folder.
        scope: the task it was made in, or None for all tasks.
        ids: the images it holds.

    Returns:
        The entry (id ``SELECTION_ID``, the shape of a region with no name of its own).
    """
    following, regions = read_regions(project_dir)
    stamp = utc_now()
    entry: JsonObject = {
        "id": SELECTION_ID,
        "name": SELECTION_ID,
        "color": DEFAULT_COLOR,
        "scope": scope,
        "shape": clean_shape(None),
        "layout": None,
        "ids": list(dict.fromkeys(ids)),
        "created": stamp,
        "updated": stamp,
    }
    kept = [item for item in regions if item["id"] != SELECTION_ID]
    write_regions(project_dir, following, [*kept, entry])
    return entry


def find_region(regions: Sequence[JsonObject], region_id: str) -> JsonObject:
    """Find a region of the list (the kept selection is not one: it is only replaced by ``keep_selection``).

    Args:
        regions: the saved entries.
        region_id: the region.

    Returns:
        The region.

    Raises:
        RegionNotFound: if the list has no such region, or the id is the kept selection.
    """
    found = next((item for item in regions if item["id"] == region_id), None)
    if found is None or region_id == SELECTION_ID:
        raise RegionNotFound(region_id)
    return found


def change_region(project_dir: Path, region_id: str, changes: Mapping[str, object]) -> JsonObject:
    """Change a region: its name, colour, outline, (with an outline) its images and layout, and its tag.

    Args:
        project_dir: the project folder.
        region_id: the region.
        changes: any of ``name``, ``color``, ``shape``, ``ids``, ``layout`` and ``tag`` (the name of the
            tag made from it, or None when it has none).

    Returns:
        The region after the change.

    Raises:
        RegionNotFound: if the project has no such region (the kept selection is not one).
        RegionError: if a field is not valid.
    """
    following, regions = read_regions(project_dir)
    region = find_region(regions, region_id)
    if "name" in changes:
        region["name"] = clean_name(str(changes["name"]), "")
    if "color" in changes:
        region["color"] = clean_color(str(changes["color"]))
    if "shape" in changes:
        shape = changes["shape"]
        region["shape"] = clean_shape(shape if isinstance(shape, dict) else None)
    if "ids" in changes and isinstance(changes["ids"], list):
        region["ids"] = list(dict.fromkeys(str(item) for item in changes["ids"]))
    if "layout" in changes:
        region["layout"] = clean_layout(changes["layout"])
    if "tag" in changes:
        region["tag"] = None if changes["tag"] is None else clean_name(str(changes["tag"]), "")
    region["updated"] = utc_now()
    write_regions(project_dir, following, regions)
    return region


def remove_region(project_dir: Path, region_id: str) -> JsonObject:
    """Delete a region.

    Args:
        project_dir: the project folder.
        region_id: the region.

    Returns:
        The region that was deleted (so a client can offer to undo).

    Raises:
        RegionNotFound: if the project has no such region (the kept selection is not one).
    """
    following, regions = read_regions(project_dir)
    found = find_region(regions, region_id)
    write_regions(project_dir, following, [item for item in regions if item["id"] != region_id])
    return found


def put_back(project_dir: Path, region: Mapping[str, object]) -> JsonObject:
    """Put a deleted region back with the id it had (the undo of a delete).

    Args:
        project_dir: the project folder.
        region: the region as ``remove_region`` gave it.

    Returns:
        The region.

    Raises:
        RegionError: if a field is not valid or the id is taken.
    """
    following, regions = read_regions(project_dir)
    region_id = str(region.get("id", ""))
    if not re.match(r"^r[0-9]+$", region_id) or any(item["id"] == region_id for item in regions):
        raise RegionError("id")
    scope, shape, held = region.get("scope"), region.get("shape"), region.get("ids")
    restored: JsonObject = {
        "id": region_id,
        "name": clean_name(str(region.get("name", "")), ""),
        "color": clean_color(str(region.get("color", DEFAULT_COLOR))),
        "scope": scope if isinstance(scope, int) else None,
        "shape": clean_shape(shape if isinstance(shape, dict) else None),
        "layout": clean_layout(region.get("layout")),
        "tag": clean_name(str(region["tag"]), "") if region.get("tag") else None,
        "ids": [item for item in held if isinstance(item, str)] if isinstance(held, list) else [],
        "created": str(region.get("created", utc_now())),
        "updated": utc_now(),
    }
    number = int(region_id[1:])
    write_regions(project_dir, max(following, number + 1), [*regions, restored])
    return restored
