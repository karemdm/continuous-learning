"""Read the masks a segmentation family predicted (instances and regions, one ``.npz`` per image).

These are the standard prediction files of ``produces: instance_masks`` and ``produces: region_probs``
(docs/models/README.md 2.3.2). A worker writes one ``.npz`` per image it predicted, with ``savez`` and no
pickled object. The core reads one image at a time, so the memory of a job does not depend on the number of
images.

**Instances** (``instances/<image_id>.npz``), ``n`` objects:

- ``size``: ``int32 (2,)``, the height and width in pixels of the image the masks are for;
- ``classes``: ``(n,)`` strings, the class id of each object;
- ``scores``: ``float32 (n,)``, the confidence of the model, 0 to 1;
- ``counts`` and ``offsets``: the COCO run-lengths of all the masks joined (``int64``), column-major, starting
  with background; ``offsets`` is ``int64 (n + 1,)`` and mask ``i`` is ``counts[offsets[i]:offsets[i + 1]]``.

**Regions** (``regions/<image_id>.npz``):

- ``classes``: ``(C,)`` strings, the class id of each plane;
- ``probs``: ``float16 (C, h, w)`` in 0 to 1, at the resolution of the model (the patch grid or the network
  output); the core stretches it to the image with bilinear interpolation.

The core trusts nothing in a file: ``read_instances`` and ``read_regions`` refuse what breaks the format with
``worker_protocol`` (a file for an image that was not asked for, a size that is not the image, a class of
another job, a score or probability out of range or not finite, runs that do not add up to the pixels), and
``check_files`` refuses a file that names an image the worker was not asked to predict.

``suppress_masks`` is the non-maximum suppression per class by mask IoU; ``region_class_map`` turns the
probabilities into the class of each pixel with one threshold per class, in bands of rows so that a large
image with many classes is never held as a whole.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from continuous_learning.core.errors_ml import WorkerProtocol
from continuous_learning.ml.detection.box_matching import MAX_DETECTIONS
from continuous_learning.ml.measure.measure_regions import BACKGROUND, ClassMap
from continuous_learning.ml.segmentation.mask_matching import Mask, mask_iou_matrix

INSTANCES_FOLDER = "instances"
REGIONS_FOLDER = "regions"
DEFAULT_SCORE_THRESHOLD = 0.3
DEFAULT_NMS_IOU = 0.5
DEFAULT_REGION_THRESHOLD = 0.5
MAX_REGION_VALUES = 1 << 26  # probabilities in one file (64 M, 128 MB as float16)
BAND_VALUES = 1 << 22  # upsampled values held at a time by ``region_class_map`` (16 MB as float32)

__all__ = [
    "BACKGROUND",
    "DEFAULT_NMS_IOU",
    "DEFAULT_REGION_THRESHOLD",
    "DEFAULT_SCORE_THRESHOLD",
    "INSTANCES_FOLDER",
    "REGIONS_FOLDER",
    "PredictedMask",
    "RegionProbs",
    "check_files",
    "read_instances",
    "read_regions",
    "region_class_map",
    "suppress_masks",
]


@dataclass(frozen=True)
class PredictedMask:
    """One object mask a model predicted on an image.

    Attributes:
        class_id: the class id.
        mask: ``(height, width)`` booleans, the size of the image.
        score: the confidence of the model, 0 to 1.
    """

    class_id: str
    mask: Mask
    score: float


@dataclass(frozen=True)
class RegionProbs:
    """The per-class probabilities a model gave on an image, at its own resolution.

    Attributes:
        classes: the class ids of the job, in the order of the planes.
        probs: ``(len(classes), h, w)`` float16 in 0 to 1; a class the file did not give is all zero.
    """

    classes: tuple[str, ...]
    probs: NDArray[np.float16]


def check_files(folder: Path, ids: Collection[str]) -> set[str]:
    """List the images a worker answered in a prediction folder and refuse the ones it was not asked for.

    Args:
        folder: ``instances`` or ``regions`` of the output folder; a missing folder reads as no prediction.
        ids: the images the worker was asked to predict.

    Returns:
        The ids that have a file.

    Raises:
        WorkerProtocol: if a file is not ``<image id>.npz`` of an image that was asked for.
    """
    if not folder.is_dir():
        return set()
    found: set[str] = set()
    for path in folder.iterdir():
        if path.suffix != ".npz" or path.stem not in ids:
            raise WorkerProtocol(f"{folder.name}/{path.name}: unexpected file")
        found.add(path.stem)
    return found


def load(path: Path, keys: Sequence[str]) -> dict[str, Any]:
    """Load the named arrays of an ``.npz`` file, without pickles.

    Args:
        path: the file.
        keys: the arrays it must have.

    Returns:
        Name to array.

    Raises:
        WorkerProtocol: if the file cannot be read or lacks an array.
    """
    where = f"{path.parent.name}/{path.name}"
    try:
        with np.load(path, allow_pickle=False) as archive:
            missing = [key for key in keys if key not in archive.files]
            if missing:
                raise WorkerProtocol(f"{where}: missing {', '.join(missing)}")
            return {key: archive[key] for key in keys}
    except WorkerProtocol:
        raise
    except (OSError, ValueError, EOFError) as error:
        raise WorkerProtocol(f"{where}: not a readable npz") from error


def class_ids(array: Any, classes: Collection[str], where: str) -> list[str]:
    """Check the class ids of a file against the classes of the job.

    Args:
        array: the ``classes`` array.
        classes: the class ids of the job.
        where: the file, for the error.

    Returns:
        The ids as strings.

    Raises:
        WorkerProtocol: if the array is not a 1-D array of strings or names a class of another job.
    """
    if array.ndim != 1 or array.dtype.kind != "U":
        raise WorkerProtocol(f"{where}: classes must be a list of strings")
    named = [str(item) for item in array.tolist()]
    unknown = sorted(set(named) - set(classes))
    if unknown:
        raise WorkerProtocol(f"{where}: unknown class {unknown[0]!r}")
    return named


def decode_runs(runs: NDArray[np.int64], height: int, width: int) -> Mask:
    """Decode the run-length of COCO (column-major, background first) into a mask.

    Args:
        runs: the runs, which must add up to the pixels of the image.
        height: the height in pixels.
        width: the width in pixels.

    Returns:
        ``(height, width)`` booleans.
    """
    values = np.zeros(len(runs), dtype=bool)
    values[1::2] = True
    decoded: Mask = np.repeat(values, runs).reshape((height, width), order="F")
    return decoded


def read_instances(
    path: Path,
    classes: Collection[str],
    size: tuple[int, int],
    score_threshold: float = 0.0,
) -> list[PredictedMask]:
    """Read and check the ``instances/<image_id>.npz`` file of an image.

    Only the masks at or above the score threshold are decoded, best first and at most ``MAX_DETECTIONS``.

    Args:
        path: the file.
        classes: the class ids of the job.
        size: the width and height in pixels of the image.
        score_threshold: the lowest score kept.

    Returns:
        The masks that are not empty, best score first.

    Raises:
        WorkerProtocol: if the file breaks the format.
    """
    where = f"{path.parent.name}/{path.name}"
    data = load(path, ("size", "classes", "scores", "counts", "offsets"))
    width, height = size
    if data["size"].shape != (2,) or [int(item) for item in data["size"]] != [height, width]:
        raise WorkerProtocol(f"{where}: size is not the size of the image")
    named = class_ids(data["classes"], classes, where)
    scores, counts, offsets = data["scores"], data["counts"], data["offsets"]
    if scores.dtype.kind != "f" or scores.shape != (len(named),):
        raise WorkerProtocol(f"{where}: scores must be one float per object")
    if scores.size and not (np.isfinite(scores).all() and scores.min() >= 0.0 and scores.max() <= 1.0):
        raise WorkerProtocol(f"{where}: a score is out of 0 to 1")
    if counts.dtype.kind not in "iu" or offsets.dtype.kind not in "iu" or counts.ndim != 1:
        raise WorkerProtocol(f"{where}: counts and offsets must be integers")
    if offsets.shape != (len(named) + 1,) or int(offsets[0]) != 0 or int(offsets[-1]) != counts.size:
        raise WorkerProtocol(f"{where}: offsets do not cover the counts")
    if (np.diff(offsets) < 0).any() or (counts < 0).any():
        raise WorkerProtocol(f"{where}: runs must be non-negative and in order")
    order = [int(index) for index in np.argsort(-scores, kind="stable") if scores[index] >= score_threshold]
    found: list[PredictedMask] = []
    for index in order[:MAX_DETECTIONS]:
        runs = counts[int(offsets[index]) : int(offsets[index + 1])].astype(np.int64)
        if int(runs.sum()) != width * height:
            raise WorkerProtocol(f"{where}: the runs of object {index} do not add up to the image")
        mask = decode_runs(runs, height, width)
        if mask.any():
            found.append(PredictedMask(named[index], mask, float(scores[index])))
    return found


def suppress_masks(masks: Sequence[PredictedMask], nms_iou: float) -> list[PredictedMask]:
    """Remove the masks that overlap a better mask of their class by ``nms_iou`` or more (mask IoU).

    Args:
        masks: the masks, in any order.
        nms_iou: the mask IoU from which the weaker mask goes.

    Returns:
        The masks kept, best score first.
    """
    kept: list[PredictedMask] = []
    for item in sorted(masks, key=lambda found: -found.score):
        same = [other.mask for other in kept if other.class_id == item.class_id]
        if same and float(mask_iou_matrix([item.mask], same).max()) >= nms_iou:
            continue
        kept.append(item)
    return kept


def read_regions(path: Path, classes: Sequence[str]) -> RegionProbs:
    """Read and check the ``regions/<image_id>.npz`` file of an image.

    Args:
        path: the file.
        classes: the class ids of the job, in the order the core uses.

    Returns:
        The probabilities with one plane per class of the job (zero for a class the file does not have).

    Raises:
        WorkerProtocol: if the file breaks the format.
    """
    where = f"{path.parent.name}/{path.name}"
    data = load(path, ("classes", "probs"))
    named = class_ids(data["classes"], classes, where)
    if len(set(named)) != len(named):
        raise WorkerProtocol(f"{where}: a class is given twice")
    probs = data["probs"]
    if probs.ndim != 3 or probs.shape[0] != len(named) or probs.dtype.kind != "f":
        raise WorkerProtocol(f"{where}: probs must be floats of shape (classes, h, w)")
    if min(probs.shape) < 1 or probs.size > MAX_REGION_VALUES:
        raise WorkerProtocol(f"{where}: probs has a size outside 1 to {MAX_REGION_VALUES} values")
    if not np.isfinite(probs).all() or float(probs.min()) < 0.0 or float(probs.max()) > 1.0:
        raise WorkerProtocol(f"{where}: a probability is out of 0 to 1")
    planes = np.zeros((len(classes), *probs.shape[1:]), dtype=np.float16)
    for plane, class_id in zip(probs, named, strict=True):
        planes[list(classes).index(class_id)] = plane
    return RegionProbs(tuple(classes), planes)


def axis_weights(source: int, target: int) -> tuple[NDArray[np.intp], NDArray[np.intp], NDArray[np.float32]]:
    """Give the bilinear interpolation of one axis (pixel centres aligned, edges clamped).

    Args:
        source: the length of the axis in the model output.
        target: the length of the axis in the image.

    Returns:
        The lower and upper index in the source of each target position and the weight of the upper one.
    """
    position = np.clip((np.arange(target) + 0.5) * source / target - 0.5, 0, source - 1)
    lower = np.floor(position).astype(np.intp)
    upper = np.minimum(lower + 1, source - 1)
    return lower, upper, (position - lower).astype(np.float32)


def region_class_map(
    region: RegionProbs,
    size: tuple[int, int],
    thresholds: Mapping[str, float] | None = None,
    default_threshold: float = DEFAULT_REGION_THRESHOLD,
) -> ClassMap:
    """Stretch the probabilities to the image and give each pixel a class.

    A pixel takes the class of the highest probability among the classes whose probability reaches the
    threshold of the class; it is ``BACKGROUND`` when none does. The upsampling is bilinear and done in
    bands of rows, so a large image is never held with all its classes as floats.

    Args:
        region: the probabilities of the image.
        size: the width and height in pixels of the image.
        thresholds: class id to its threshold; a class that is not there uses ``default_threshold``.
        default_threshold: the threshold of the classes without one.

    Returns:
        ``(height, width)`` indices into ``region.classes`` (``BACKGROUND`` where no class passes).
    """
    width, height = size
    planes, rows, columns = region.probs.shape
    limits = np.array(
        [(thresholds or {}).get(class_id, default_threshold) for class_id in region.classes], dtype=np.float32
    )[:, None, None]
    left, right, across = axis_weights(columns, width)
    top, bottom, down = axis_weights(rows, height)
    band = max(1, BAND_VALUES // max(1, planes * width))
    result = np.full((height, width), BACKGROUND, dtype=np.int64)
    for start in range(0, height, band):
        stop = min(height, start + band)
        upper = region.probs[:, top[start:stop]].astype(np.float32)
        lower = region.probs[:, bottom[start:stop]].astype(np.float32)
        vertical = upper + (lower - upper) * down[start:stop, None][None]
        values = vertical[:, :, left] + (vertical[:, :, right] - vertical[:, :, left]) * across
        passing = np.where(values >= limits, values, -1.0)
        best = passing.argmax(axis=0)
        best[passing.max(axis=0) < 0] = BACKGROUND
        result[start:stop] = best
    return result
