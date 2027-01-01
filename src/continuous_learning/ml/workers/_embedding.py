"""The embedding loop shared by the backbone workers: decode, preprocess, batch, write segments, cancel.

It runs in the ML Python and uses only the standard library, NumPy and Pillow, so the same loop drives the
real backbone (``backbone.py``, torch) and the fake backbone of the tests. A backbone gives one function,
``encode``, that turns a float32 batch ``(B, 3, size, size)`` into float32 L2-normalised rows ``(B, dim)``.

- **Decode** (``rgb8_exif``): Pillow, EXIF orientation applied, converted to 8-bit RGB (a grey image repeats
  its channel; 16-bit and float images are scaled to 8 bits by the range of their pixels, ``eight_bits``;
  transparent pixels show the fixed grey ``BACKGROUND`` of the screens, ``flatten``). A JPEG is decoded at a
  reduced scale (``draft``) that keeps both sides at least ``DRAFT_MARGIN`` times the input side, so a large
  photo costs far less to read and the resize still works from more pixels than it keeps.
- **Resize** (``squash``): the whole image to ``size x size`` with the chosen interpolation (Pillow filters
  the image when it shrinks it). Nothing is cropped: a defect near the border stays in the input.
- **Normalise**: ``(pixel / 255 - mean) / std`` per channel, channels first.
- **Views** (``views`` 4 or 8, for images that have no orientation): the batch is turned by 0, 90, 180 and
  270 degrees (8: also the mirror image of each) and the embeddings of the views are averaged and
  normalised again, so a picture and its rotations give the same vector. 1 means no change.
- **Batches and segments**: images go through ``encode`` ``batch_size`` at a time; every ``segment_size``
  vectors (and at the end, also after a cancel) a segment is written atomically in the output folder and
  announced with a ``segment`` line, so the server can commit it at once. The cancel file is checked before
  every batch. An unreadable image gives a ``bad_image`` warning and the job goes on.
"""

import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import _common
import numpy as np
from PIL import Image, ImageOps

PHASE = "embed"
# what decoding an image that cannot be read raises (a missing or broken file, a format or a size it refuses)
UNREADABLE: tuple[type[Exception], ...] = (OSError, ValueError, Image.DecompressionBombError)
SEGMENT_PREFIX = "seg-"
FILTERS = {"bicubic": Image.Resampling.BICUBIC, "bilinear": Image.Resampling.BILINEAR}
EIGHT_BITS = 255.0
SIXTEEN_BITS = 65535.0
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.5
SAMPLE = 1_000_000  # pixels: the percentiles of a bigger picture are taken on an even grid of about this many
ALPHA_MODES = frozenset({"RGBA", "LA", "La", "PA", "RGBa"})
BACKGROUND = (128, 128, 128)  # the grey under transparent pixels, as data/media/display.py shows them
QUARTER_TURNS = 4
DIHEDRAL = 8  # the 4 rotations and the 4 rotations of the mirror image
DRAFT_MARGIN = 2  # a JPEG is decoded with both sides at least this many times the input side

Encode = Callable[[np.ndarray], np.ndarray]
Prepare = Callable[[str], np.ndarray]


def eight_bits(values: np.ndarray, sixteen: bool) -> np.ndarray:
    """Scale the pixels of a 16-bit, 32-bit or float picture to 8 bits by the range of the pixels.

    The same rule as ``continuous_learning.data.media.display.eight_bits`` (the thumbnail and Label), kept
    here because the workers do not import the program: the 0.5 and 99.5 percentiles, the minimum and maximum
    when those are equal, the full range of the format for a flat picture; values of a 32-bit or float picture
    that already fit in 0 to 255 are kept.

    Args:
        values: the pixels, one channel.
        sixteen: True for a 16-bit picture.

    Returns:
        ``uint8`` pixels of the same shape.
    """
    data = np.nan_to_num(values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if data.size == 0:
        return data.astype(np.uint8)
    low, high = float(data.min()), float(data.max())
    if not sixteen and low >= 0 and high <= EIGHT_BITS:
        return data.astype(np.uint8)
    step = max(1, int((data.size / SAMPLE) ** 0.5))
    sample = data[::step, ::step] if data.ndim == 2 else data.reshape(-1)[:: step * step]
    window = np.percentile(sample, (LOW_PERCENTILE, HIGH_PERCENTILE))
    if window[1] > window[0]:
        low, high = float(window[0]), float(window[1])
    if high <= low:
        low, high = 0.0, SIXTEEN_BITS if sixteen or high > EIGHT_BITS else EIGHT_BITS
    scaled = (data - low) * (EIGHT_BITS / (high - low))
    result: np.ndarray = scaled.clip(0, EIGHT_BITS).astype(np.uint8)
    return result


def flatten(image: Image.Image) -> Image.Image:
    """Lay a picture with transparency on ``BACKGROUND`` (a copy of ``data/media/display.py``).

    Args:
        image: the decoded 8-bit picture.

    Returns:
        An ``RGB`` picture for one with an alpha channel or a transparent colour, else ``image``.
    """
    if image.mode not in ALPHA_MODES and "transparency" not in image.info:
        return image
    layer = image.convert("RGBA")
    return Image.alpha_composite(Image.new("RGBA", layer.size, (*BACKGROUND, 255)), layer).convert("RGB")


def decode(path: str, side: int | None = None) -> Image.Image:
    """Read an image as 8-bit RGB with its EXIF orientation applied and transparency on ``BACKGROUND``.

    Args:
        path: the file.
        side: the side of the square the image is shrunk to next, or None to read every pixel. With a side,
            a JPEG is decoded at the smallest scale that keeps both its sides at least ``DRAFT_MARGIN`` times
            that side (a smaller JPEG is read whole).

    Returns:
        The image in mode ``RGB``.

    Raises:
        OSError: if the file cannot be read or decoded (``PIL.UnidentifiedImageError`` is one).
    """
    with Image.open(path) as opened:
        if side is not None and opened.format == "JPEG":
            least = side * DRAFT_MARGIN
            opened.draft(None, (least, least))  # the decoder skips pixels the resize would drop
        image = ImageOps.exif_transpose(opened)
        image.load()
    if image.mode.startswith("I;16") or image.mode in ("I", "F"):
        image = Image.fromarray(eight_bits(np.asarray(image), image.mode.startswith("I;16")))
    return flatten(image).convert("RGB")


def shrink(image: Image.Image, side: int) -> Image.Image:
    """Shrink an image, keeping its shape, until its shorter side is ``DRAFT_MARGIN`` times ``side``.

    A training view is cropped, recoloured and only then squashed to the input: shrinking first spares that
    work on pixels the network never sees, while a crop of part of the picture still keeps more pixels than
    the input. A smaller image is kept as it is. Boxes and masks given as shares of the sides do not move.

    Args:
        image: the decoded image.
        side: the side of the square input, in pixels.

    Returns:
        The image, or a smaller copy of it.
    """
    least = side * DRAFT_MARGIN
    scale = least / min(image.size)
    if scale >= 1:
        return image
    size = (max(least, round(image.width * scale)), max(least, round(image.height * scale)))
    return image.resize(size, Image.Resampling.BILINEAR)


def preprocess(
    image: Image.Image, size: int, mean: Sequence[float], std: Sequence[float], interpolation: str
) -> np.ndarray:
    """Turn an RGB image into the input of a backbone.

    Args:
        image: the decoded image.
        size: the side of the square input, in pixels.
        mean: the mean of each channel, on a 0 to 1 scale.
        std: the standard deviation of each channel.
        interpolation: ``bicubic`` or ``bilinear``.

    Returns:
        float32 ``(3, size, size)``.
    """
    resized = image.resize((size, size), FILTERS[interpolation])
    pixels = np.asarray(resized, dtype=np.float32) / np.float32(EIGHT_BITS)
    scaled = (pixels - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    result: np.ndarray = np.ascontiguousarray(scaled.transpose(2, 0, 1), dtype=np.float32)
    return result


def prepare(
    path: str, size: int, mean: Sequence[float], std: Sequence[float], interpolation: str
) -> np.ndarray:
    """Decode and preprocess one file.

    Args:
        path: the file.
        size: the side of the input.
        mean: channel means.
        std: channel standard deviations.
        interpolation: the resize filter.

    Returns:
        float32 ``(3, size, size)``.
    """
    return preprocess(decode(path, size), size, mean, std, interpolation)


def views_of(batch: np.ndarray, views: int) -> list[np.ndarray]:
    """Turn a batch into its views: the rotations (and mirror images) of the square pictures.

    Args:
        batch: float32 ``(B, 3, size, size)``.
        views: 1 (the batch itself), 4 (rotations by 0, 90, 180 and 270 degrees) or 8 (those and the same
            four of the mirror image).

    Returns:
        ``views`` batches of the same shape.

    Raises:
        ValueError: if ``views`` is not 1, 4 or 8.
    """
    if views not in (1, QUARTER_TURNS, DIHEDRAL):
        raise ValueError(f"views must be 1, 4 or 8, not {views}")
    if views == 1:
        return [batch]
    flips = [batch, batch[:, :, :, ::-1]] if views == DIHEDRAL else [batch]
    return [
        np.ascontiguousarray(np.rot90(flipped, turn, axes=(2, 3)))
        for flipped in flips
        for turn in range(QUARTER_TURNS)
    ]


def encode_views(encode: Encode, batch: np.ndarray, views: int) -> np.ndarray:
    """Embed a batch as the normalised mean of the embeddings of its views.

    Args:
        encode: the backbone: float32 ``(B, 3, s, s)`` -> float32 L2-normalised ``(B, dim)``.
        batch: float32 ``(B, 3, size, size)``.
        views: 1, 4 or 8 (see ``views_of``).

    Returns:
        float32 ``(B, dim)``, L2-normalised.
    """
    parts = views_of(batch, views)
    if len(parts) == 1:
        return encode(parts[0])
    total = np.zeros_like(encode(parts[0]), dtype=np.float64)
    for part in parts:
        total += encode(part)
    result: np.ndarray = _common.normalise(total)
    return result


def write_atomic(path: Path, data: bytes) -> None:
    """Write a file so a reader sees all of it or nothing.

    Args:
        path: the target.
        data: the bytes.
    """
    temp = path.with_name(path.name + ".tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp, path)


class SegmentWriter:
    """Collects vectors and writes them as segments (``seg-NNNNNN.npy`` + ``seg-NNNNNN.ids.json``).

    Args:
        out_dir: the output folder (created when the first segment is written).
        session: the protocol session (``segment`` lines).
        segment_size: vectors per segment.
    """

    def __init__(self, out_dir: Path, session: Any, segment_size: int) -> None:
        self.out_dir = out_dir
        self.session = session
        self.segment_size = max(1, segment_size)
        self.written = 0
        self.segments = 0
        self._ids: list[str] = []
        self._rows: list[np.ndarray] = []

    def add(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        """Add vectors, writing a segment each time enough are waiting.

        Args:
            ids: the image ids.
            vectors: float32 ``(len(ids), dim)``.

        Raises:
            ValueError: if the number of rows differs from the number of ids.
        """
        if vectors.shape[0] != len(ids):
            raise ValueError(f"{vectors.shape[0]} vectors for {len(ids)} images")
        self._ids.extend(ids)
        self._rows.extend(np.asarray(vectors, dtype=np.float32))
        while len(self._ids) >= self.segment_size:
            self._write(self.segment_size)

    def flush(self) -> None:
        """Write what is waiting as a last segment."""
        if self._ids:
            self._write(len(self._ids))

    def _write(self, count: int) -> None:
        """Write the first ``count`` waiting vectors as one segment and announce it.

        Args:
            count: how many.
        """
        ids, self._ids = self._ids[:count], self._ids[count:]
        rows, self._rows = self._rows[:count], self._rows[count:]
        self.out_dir.mkdir(parents=True, exist_ok=True)
        name = f"{SEGMENT_PREFIX}{self.segments:06d}"
        vectors_path = self.out_dir / f"{name}.npy"
        ids_path = self.out_dir / f"{name}.ids.json"
        temp = vectors_path.with_name(vectors_path.name + ".tmp")
        with temp.open("wb") as handle:
            np.save(handle, np.stack(rows).astype(np.float32))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, vectors_path)
        write_atomic(ids_path, json.dumps(ids).encode("utf-8"))
        self.segments += 1
        self.written += len(ids)
        self.session.segment(str(vectors_path), str(ids_path), len(ids))


def embed_images(
    images: Sequence[dict[str, str]],
    encode: Encode,
    prepare_one: Prepare,
    session: Any,
    writer: SegmentWriter,
    batch_size: int,
) -> dict[str, Any]:
    """Embed images batch by batch, writing segments as they fill.

    Args:
        images: ``[{id, path}]``.
        encode: the backbone: float32 ``(B, 3, s, s)`` -> float32 L2-normalised ``(B, dim)``.
        prepare_one: decodes and preprocesses one file.
        session: the protocol session.
        writer: where the vectors go.
        batch_size: images per call of ``encode``.

    Returns:
        ``{embedded, skipped, total, seconds, images_per_second}``: ``seconds`` is the time of the loop
        (decode, preprocess and encode), without loading the model.
    """
    total = len(images)
    skipped: list[str] = []
    done = 0
    started = time.perf_counter()
    session.progress(PHASE, 0, total)
    for start in range(0, total, max(1, batch_size)):
        if session.cancelled():
            break
        arrays: list[np.ndarray] = []
        ids: list[str] = []
        for image in images[start : start + batch_size]:
            try:
                arrays.append(prepare_one(image["path"]))
                ids.append(image["id"])
            except UNREADABLE as error:
                skipped.append(image["id"])
                _common.warn_unreadable(session, image["id"], error)
        if arrays:
            writer.add(ids, encode(np.stack(arrays)))
        done = min(total, start + batch_size)
        session.progress(PHASE, done, total)
    writer.flush()
    seconds = time.perf_counter() - started
    embedded = writer.written
    return {
        "embedded": embedded,
        "skipped": skipped,
        "total": total,
        "seconds": round(seconds, 3),
        "images_per_second": round(embedded / seconds, 3) if seconds > 0 and embedded else 0.0,
    }
