"""Finding the segmentation masks that come next to the images of an import.

Datasets of segmentation keep the mask of a photo in a file of its own, often a PNG next to the photo
(``exp1_num_5.jpg`` and ``exp1_num_5.png``). Imported as images, the masks would fill the grid, and the black
ones would be duplicates of each other. The import therefore pairs each candidate mask with an image in two
steps, and is conservative in both: when in doubt a file is imported as an image (and counted in the report).

1. **By name** (``find_pairs``): a file with the extension ``.png``, ``.tif``, ``.tiff`` or ``.bmp`` is a
   candidate mask of the image that, in this order of rules and with exactly one match, has

   - the same base name in the same folder and another extension (``a.jpg`` and ``a.png``; two files that
     both have a mask extension are not paired);
   - the base name without a ``_mask``, ``-mask``, ``_gt``, ``-gt``, ``_label``, ``-label``, ``_segmentation``
     or ``-segmentation`` ending (``a.jpg`` and ``a_mask.png``, or ``Part0.jpg`` and ``Part0_label.bmp``);
   - the same relative name in a parallel folder: the mask is inside a folder called ``masks`` (or ``mask``)
     and the image in the folder at the same place called ``images``, ``imgs``, ``image`` or ``img``
     (``set/masks/a.png`` and ``set/images/a.jpg``);
   - the same relative name in a parallel tree: the mask is inside a folder called ``ground_truth`` and the
     image is at the same place without that folder, with the mask's name as it is or without its ending
     (``cap/ground_truth/scratch/003_mask.png`` and ``cap/scratch/003.png``, the layout of MVTec AD).

   Names are compared ignoring case. A mask that matches several images is ambiguous and is not paired.
2. **By content** (``read_mask``), once the image is known: the file must be a PNG, TIFF or BMP (a BMP is kept
   as a PNG with the same pixels) of the same size as
   the image (as displayed, EXIF orientation applied) and either at most ``MAX_VALUES`` distinct pixel
   values (binary, palette, 0/255 in RGB, a few class numbers) or, for a binary mask whose edges were smoothed
   by a resize, up to ``MAX_SPREAD`` values of which the two most frequent hold at least 95% of the pixels.
   A photograph has thousands of values, so a real second image that shares a name with the first is not
   taken for a mask.
"""

import io
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePath

import numpy as np
from PIL import Image, UnidentifiedImageError

from continuous_learning.core.errors_data import ImageRefused
from continuous_learning.data.media.thumbnails import read_image

MASK_EXTENSIONS = frozenset({".png", ".tif", ".tiff", ".bmp"})
MASK_SUFFIXES = ("_mask", "-mask", "_gt", "-gt", "_label", "-label", "_segmentation", "-segmentation")
BMP_SUFFIX = ".bmp"
MASK_FOLDERS = frozenset({"masks", "mask"})
GROUND_TRUTH_FOLDER = "ground_truth"  # the root of the masks in a tree that repeats the one of the images
IMAGE_FOLDERS = ("images", "imgs", "image", "img")
MAX_VALUES = 8  # most distinct pixel values of a mask
CONFIRMED_CACHE = 20_000  # pairs whose content check is remembered (a preview is read again at every change)
MAX_SPREAD = 256  # most distinct values counted, for a mask with smoothed edges
DOMINANT = 0.95  # share of the pixels the two main values hold in such a mask
# Pillow format name -> extension kept in the store
MASK_FORMATS = {"PNG": ".png", "TIFF": ".tiff", "BMP": ".png"}  # a BMP is stored as a PNG
INDEXED_MODES = frozenset({"1", "L", "P", "LA", "PA", "RGB", "RGBA"})  # counted by Pillow's colour table
OVERLAY_ALPHA = 255  # the outline of a region is drawn in full colour
REGION_FILL_ALPHA = 56  # inside a region a light tint, so a thin defect stays visible under it
REGION_OUTLINE_SHARE = 250  # the outline is one 250th of the longer side wide
REGION_OUTLINE_MIN = 2  # and never thinner than 2 pixels
WIDE_MODES = frozenset({"I", "I;16", "I;16L", "I;16B", "I;16N", "F"})  # counted with NumPy


@dataclass(frozen=True)
class Pairs:
    """The result of ``find_pairs``; every number is the position of a file in the list that was given.

    Attributes:
        masks: for each paired mask, the image it belongs to.
        ambiguous: masks that matched more than one image (not paired).
    """

    masks: dict[int, int] = field(default_factory=dict)
    ambiguous: frozenset[int] = frozenset()

    def of_image(self) -> dict[int, list[int]]:
        """Group the masks by image.

        Returns:
            For each image that has masks, the positions of its masks in the order of the list.
        """
        grouped: dict[int, list[int]] = {}
        for mask, image in sorted(self.masks.items()):
            grouped.setdefault(image, []).append(mask)
        return grouped


def _folder_key(parts: Sequence[str]) -> str:
    """Build the key of a folder that compares equal whatever the case or the separator.

    Args:
        parts: the parts of the folder path.

    Returns:
        The path of the lower-cased parts as a string (empty for no parts).
    """
    return str(PurePath(*(part.lower() for part in parts))) if parts else ""


def _parallel_folders(group: str) -> list[str]:
    """Give the folders that hold the images of a folder of masks.

    Args:
        group: the folder of a candidate mask.

    Returns:
        One key per name in ``IMAGE_FOLDERS`` when the last ``masks`` folder of the path is replaced by it;
        empty when the path has no such folder.
    """
    parts = list(PurePath(group).parts)
    places = [place for place, part in enumerate(parts) if part.lower() in MASK_FOLDERS]
    if not places:
        return []
    place = places[-1]
    return [_folder_key([*parts[:place], name, *parts[place + 1 :]]) for name in IMAGE_FOLDERS]


def _suffix_base(stem: str) -> str | None:
    """Remove the ``_mask``-like ending of a base name.

    Args:
        stem: the lower-cased base name.

    Returns:
        The name without the ending, or None when it has none (or nothing would be left).
    """
    for ending in MASK_SUFFIXES:
        if stem.endswith(ending) and len(stem) > len(ending):
            return stem[: -len(ending)]
    return None


def find_pairs(files: Sequence[tuple[str, str]]) -> Pairs:
    """Pair candidate masks with images by name (see the module text for the rules).

    Args:
        files: ``(folder, file name)`` of every file of the import, in order. The folder is a path (or any
            text shared by files that were sent together, as for an upload).

    Returns:
        The paired masks and the ambiguous ones.
    """
    by_name: dict[tuple[str, str], list[int]] = {}
    extension: list[str] = []
    for position, (folder, name) in enumerate(files):
        path = PurePath(name)
        extension.append(path.suffix.lower())
        by_name.setdefault((_folder_key(PurePath(folder).parts), path.stem.lower()), []).append(position)
    masks: dict[int, int] = {}
    ambiguous: set[int] = set()
    candidates = [place for place, suffix in enumerate(extension) if suffix in MASK_EXTENSIONS]

    for mask in candidates:
        folder, name = files[mask]
        key = _folder_key(PurePath(folder).parts)
        same = [
            place
            for place in by_name.get((key, PurePath(name).stem.lower()), [])
            if place != mask and extension[place] not in MASK_EXTENSIONS
        ]
        if same:
            _settle(mask, same, masks, ambiguous)
    for mask in candidates:
        if mask in masks or mask in ambiguous:
            continue
        matches = (
            _by_suffix(mask, files, by_name, masks)
            or _by_folder(mask, files, by_name, masks)
            or _by_ground_truth(mask, files, by_name, masks)
        )
        if matches:
            _settle(mask, matches, masks, ambiguous)
    return Pairs(masks, frozenset(ambiguous))


def _settle(mask: int, matches: list[int], masks: dict[int, int], ambiguous: set[int]) -> None:
    """Record a mask as paired (one match) or ambiguous (several).

    Args:
        mask: position of the mask.
        matches: positions of the images it matches; not empty.
        masks: the pairs so far (changed).
        ambiguous: the ambiguous masks so far (changed).
    """
    if len(matches) == 1:
        masks[mask] = matches[0]
    else:
        ambiguous.add(mask)


def _by_suffix(
    mask: int,
    files: Sequence[tuple[str, str]],
    by_name: dict[tuple[str, str], list[int]],
    masks: dict[int, int],
) -> list[int]:
    """Find the images of a mask that is named ``<name>_mask`` (or ``-mask``, ``_gt``, ``-gt``).

    Args:
        mask: position of the candidate mask.
        files: the files of the import.
        by_name: positions of the files by (folder key, lower-cased base name).
        masks: the masks already paired (a mask is never the image of another).

    Returns:
        The positions of the matching images; empty when the name has no such ending.
    """
    folder, name = files[mask]
    base = _suffix_base(PurePath(name).stem.lower())
    if base is None:
        return []
    key = _folder_key(PurePath(folder).parts)
    return [place for place in by_name.get((key, base), []) if place != mask and place not in masks]


def _by_folder(
    mask: int,
    files: Sequence[tuple[str, str]],
    by_name: dict[tuple[str, str], list[int]],
    masks: dict[int, int],
) -> list[int]:
    """Find the images of a mask that lives in a ``masks`` folder next to an ``images`` folder.

    Args:
        mask: position of the candidate mask.
        files: the files of the import.
        by_name: positions of the files by (folder key, lower-cased base name).
        masks: the masks already paired (a mask is never the image of another).

    Returns:
        The positions of the matching images; empty when the mask is not in a ``masks`` folder.
    """
    folder, name = files[mask]
    stem = PurePath(name).stem.lower()
    found: list[int] = []
    for key in _parallel_folders(folder):
        found.extend(place for place in by_name.get((key, stem), []) if place not in masks)
    return found


def _by_ground_truth(
    mask: int,
    files: Sequence[tuple[str, str]],
    by_name: dict[tuple[str, str], list[int]],
    masks: dict[int, int],
) -> list[int]:
    """Find the images of a mask kept in a ``ground_truth`` tree that repeats the folders of the images.

    Args:
        mask: position of the candidate mask.
        files: the files of the import.
        by_name: positions of the files by (folder key, lower-cased base name).
        masks: the masks already paired (a mask is never the image of another).

    Returns:
        The positions of the images at the same place without the last ``ground_truth`` folder, whose base
        name is the mask's (with or without its ``_mask``-like ending); empty when the mask is not in one.
    """
    folder, name = files[mask]
    parts = list(PurePath(folder).parts)
    places = [place for place, part in enumerate(parts) if part.lower() == GROUND_TRUTH_FOLDER]
    if not places:
        return []
    key = _folder_key([*parts[: places[-1]], *parts[places[-1] + 1 :]])
    stem = PurePath(name).stem.lower()
    stems = [stem, base] if (base := _suffix_base(stem)) is not None else [stem]
    found: list[int] = []
    for each in stems:
        found.extend(place for place in by_name.get((key, each), []) if place != mask and place not in masks)
    return found


@lru_cache(maxsize=CONFIRMED_CACHE)
def _is_mask_of(mask: str, image: str, stamp: tuple[int, int, int, int]) -> bool:
    """Check by content that a file is the mask of an image (what the import does when it keeps a mask).

    Args:
        mask: the path of the candidate mask.
        image: the path of its image.
        stamp: modification time and size of both files, so a changed file is checked again.

    Returns:
        True when the image can be read and the mask passes ``read_mask`` for its size.
    """
    try:
        info = read_image(Path(image))
    except ImageRefused:
        return False
    return read_mask(Path(mask), info.width, info.height) is not None


def _stamp(mask: str, image: str) -> tuple[int, int, int, int] | None:
    """Read modification time and size of two files.

    Args:
        mask: the path of the mask.
        image: the path of the image.

    Returns:
        ``(mask mtime, mask size, image mtime, image size)``, or None when one of them cannot be read.
    """
    try:
        first, second = os.stat(mask), os.stat(image)
    except OSError:
        return None
    return first.st_mtime_ns, first.st_size, second.st_mtime_ns, second.st_size


def confirm_pairs(pairs: Pairs, paths: Sequence[Path]) -> tuple[Pairs, int]:
    """Keep the pairs whose mask passes the content check, as the import will.

    A preview that counted every pair found by name would promise masks that the import then imports as
    images (a photo of the dataset named like the picture next to it, for example). The check is cached.

    Args:
        pairs: the result of ``find_pairs``.
        paths: the file of every position of ``pairs``.

    Returns:
        The pairs that stand (the ambiguous masks are kept as they were) and how many pairs were dropped.
    """
    kept: dict[int, int] = {}
    for mask, image in pairs.masks.items():
        stamp = _stamp(str(paths[mask]), str(paths[image]))
        if stamp is not None and _is_mask_of(str(paths[mask]), str(paths[image]), stamp):
            kept[mask] = image
    return Pairs(kept, pairs.ambiguous), len(pairs.masks) - len(kept)


def _value_counts(image: Image.Image) -> list[int] | None:
    """Count how many pixels have each distinct value (colour for RGB), most frequent first.

    Args:
        image: the opened image.

    Returns:
        The counts in descending order; None when there are more than ``MAX_SPREAD`` distinct values or the
        mode cannot be counted.
    """
    if image.mode in INDEXED_MODES:
        colors = image.getcolors(MAX_SPREAD)
        return sorted((count for count, _ in colors), reverse=True) if colors is not None else None
    if image.mode in WIDE_MODES:
        _, counts = np.unique(np.asarray(image), return_counts=True)
        return sorted((int(count) for count in counts), reverse=True) if len(counts) <= MAX_SPREAD else None
    return None


def _looks_like_mask(counts: list[int] | None) -> bool:
    """Decide from the value counts whether the pixels are those of a mask.

    Args:
        counts: the result of ``_value_counts``.

    Returns:
        True with at most ``MAX_VALUES`` distinct values, or with up to ``MAX_SPREAD`` when the two most
        frequent values hold at least ``DOMINANT`` of the pixels (a binary mask whose edges were smoothed by
        a resize).
    """
    if not counts:
        return False
    return len(counts) <= MAX_VALUES or sum(counts[:2]) >= DOMINANT * sum(counts)


def convert_bmp(source: Path, target: Path) -> None:
    """Write a BMP mask as a PNG with the same pixels.

    Args:
        source: the BMP file.
        target: where the PNG goes.

    Raises:
        ImageRefused: ``unreadable_file`` if the BMP cannot be read or the PNG cannot be written.
    """
    try:
        with Image.open(source) as image:
            image.save(target, format="PNG")
    except (
        OSError,
        SyntaxError,
        ValueError,
        EOFError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        raise ImageRefused("unreadable_file") from error


def read_mask(path: Path, width: int, height: int) -> str | None:
    """Check by content that a file is the mask of an image of the given size.

    Args:
        path: the candidate mask.
        width: width of the image in pixels (as displayed).
        height: height of the image in pixels (as displayed).

    Returns:
        The extension to store it with (``.png`` or ``.tiff``; ``.png`` for a BMP), or None when it is not a
        mask: not a PNG, TIFF or BMP, another size, pixels that are not a mask's, or an unreadable file.
    """
    try:
        with Image.open(path) as image:
            extension = MASK_FORMATS.get(image.format or "")
            if extension is None or image.size != (width, height):
                return None
            return extension if _looks_like_mask(_value_counts(image)) else None
    except (OSError, SyntaxError, ValueError, EOFError, UnidentifiedImageError, Image.DecompressionBombError):
        return None


def grow_region(marked: np.ndarray, radius: int) -> np.ndarray:
    """Grow the marked pixels of a mask by a square of a radius (a dilation done one axis at a time).

    Args:
        marked: the marked pixels, a 2D array of booleans.
        radius: how many pixels the region grows on each side.

    Returns:
        A new array of booleans of the same shape: every pixel within `radius` of a marked one is marked.
    """
    grown = marked.copy()
    for shift in range(1, radius + 1):  # along the rows
        grown[shift:] |= marked[:-shift]
        grown[:-shift] |= marked[shift:]
    rows = grown.copy()
    for shift in range(1, radius + 1):  # then along the columns
        grown[:, shift:] |= rows[:, :-shift]
        grown[:, :-shift] |= rows[:, shift:]
    return grown


def region_overlay(path: Path, color: tuple[int, int, int]) -> bytes:
    """Draw the region of a kept mask as a PNG that can be laid over its image.

    Every pixel that is not zero (in any channel) is marked: the region of the defect in a mask of defects.
    The region gets a light tint and an outline drawn just outside it, so a thin defect stays visible.

    Args:
        path: the stored mask (PNG or TIFF).
        color: the red, green and blue of the region.

    Returns:
        A PNG of the size of the mask: a light tint of the colour where the mask is marked, the colour in full
        on a ring around it, transparent elsewhere (and transparent everywhere when nothing is marked).

    Raises:
        ImageRefused: if the file cannot be read.
    """
    try:
        with Image.open(path) as image:
            pixels = np.asarray(
                image.convert("RGB") if "A" in image.mode else image
            )  # the alpha is not a value
    except (
        OSError,
        SyntaxError,
        ValueError,
        EOFError,
        UnidentifiedImageError,
        Image.DecompressionBombError,
    ) as error:
        raise ImageRefused("unreadable_file") from error
    marked = pixels.any(axis=2) if pixels.ndim == 3 else pixels > 0
    radius = max(REGION_OUTLINE_MIN, round(max(marked.shape) / REGION_OUTLINE_SHARE))
    ring = grow_region(marked, radius) & ~marked
    overlay = np.zeros((*marked.shape, 4), dtype=np.uint8)
    overlay[marked] = (*color, REGION_FILL_ALPHA)
    overlay[ring] = (*color, OVERLAY_ALPHA)
    buffer = io.BytesIO()
    Image.fromarray(overlay, "RGBA").save(buffer, format="PNG")
    return buffer.getvalue()
