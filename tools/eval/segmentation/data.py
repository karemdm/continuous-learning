"""The data of the offline region evaluations: the DINOv2 patch grids of ``sem-memory-dense`` on real images.

The region harnesses (``tools/eval/segmentation/*.py``) replay what a person does with ``sem-memory-dense``
without the
server. Everything after the network is NumPy (``workers/_dense_head.py``), so the network runs once per image
here (``precompute``): the worker of the family gives the grid of patch tokens of the image (the same code,
size and half precision as the app) and the class map of its masks is pooled into the share of each class in
each patch (``_dense_head.patch_fractions``). Each image is kept as one ``<image>.npz`` in an output folder,
so a stopped run goes on where it stopped.

Two kinds of folders are read; nothing here is shipped in the package and the datasets are never copied into
the repository:

- **coco**: a COCO instances file with polygons (``--coco <file> --images <folder>``).
- **pairs**: every image under a folder with its mask next to it (``<stem>_label.bmp``, or ``<stem>.png``
  for a ``.jpg``); a pixel above 0 is the class. With ``--class-from-folder`` the class is the name of the
  folder that holds the image, otherwise every mask is the class ``region``. An image whose mask is empty is
  a complete image without regions.

The learning itself (``learn``), the answer of a head (``answer``) and the patch mIoU (``miou``) are shared by
the harnesses. The mIoU is the measure of the app (``ml/measure/measure_regions.py``: per class over all the
reference patches, a class with no patch in the reference nor in the answer left out), on the patch grid.

Usage::

    python -m tools.eval.segmentation.data --coco <file> --images <folder> --out <folder> --dino <dinov2 \
        weights>
    python -m tools.eval.segmentation.data --pairs <folder> [--class-from-folder] --out <folder> --dino \
        <weights>
"""

import argparse
import importlib
import json
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from continuous_learning.paths import WORKERS_DIR

sys.path.insert(0, str(WORKERS_DIR))
dense_head: Any = importlib.import_module("_dense_head")
embedding: Any = importlib.import_module("_embedding")

RESOLUTION = 448  # the default size of the family: a grid of 32 x 32 patches
TEST_SHARE = 0.3  # the share of the images kept as the reference of an evaluation
LABEL_SHARE = 0.5  # the default ``patch_label_threshold`` of the family
CLASSES_FILE = "classes.json"
SINGLE_CLASS = "region"
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp")


@dataclass(frozen=True)
class SegImage:
    """One image as the harnesses see it.

    Attributes:
        image_id: the image.
        tokens: its patch tokens ``(P, D)`` in half precision.
        fractions: the share of each label in each patch ``(P, C + 1)``, 0 the background.
    """

    image_id: str
    tokens: np.ndarray
    fractions: np.ndarray

    @property
    def truth(self) -> np.ndarray:
        """Give the label of each patch: the one that covers most of it.

        Returns:
            int64 ``(P,)``, 0 the background.
        """
        result: np.ndarray = self.fractions.argmax(axis=1).astype(np.int64)
        return result

    @property
    def has_regions(self) -> bool:
        """Tell whether a class covers some patch.

        Returns:
            True when some patch is mostly a class.
        """
        return bool((self.truth > 0).any())


@dataclass(frozen=True)
class SegData:
    """A dataset of the harnesses.

    Attributes:
        name: a short name (the output folder).
        classes: the class names, in the order of the labels (label ``i + 1`` is ``classes[i]``).
        images: the images.
    """

    name: str
    classes: list[str]
    images: list[SegImage]


def read_coco(path: Path, images: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read a COCO instances file with polygons.

    Args:
        path: the COCO file.
        images: the folder of the images.

    Returns:
        The class names and ``[{id, path, polygons: [(label, [x, y, ...])]}]`` in file order.
    """
    coco = json.loads(path.read_text(encoding="utf-8"))
    used = sorted({int(item["category_id"]) for item in coco["annotations"]})
    names = {int(item["id"]): str(item["name"]) for item in coco["categories"]}
    index = {category: number + 1 for number, category in enumerate(used)}
    items: dict[int, dict[str, Any]] = {
        int(image["id"]): {"id": Path(image["file_name"]).stem, "path": str(images / image["file_name"])}
        for image in coco["images"]
    }
    polygons: dict[int, list[tuple[int, list[float]]]] = {key: [] for key in items}
    for note in coco["annotations"]:
        for points in note.get("segmentation") or []:
            polygons[int(note["image_id"])].append((index[int(note["category_id"])], list(points)))
    return [names[category] for category in used], [
        {**item, "polygons": polygons[key]} for key, item in items.items()
    ]


def mask_of(image: Path) -> Path | None:
    """Find the mask file of an image.

    Args:
        image: the image file.

    Returns:
        ``<stem>_label.bmp``, or ``<stem>.png`` for a ``.jpg``, or None.
    """
    for candidate in (image.with_name(f"{image.stem}_label.bmp"), image.with_suffix(".png")):
        if candidate != image and candidate.is_file():
            return candidate
    return None


def read_pairs(folder: Path, class_from_folder: bool) -> tuple[list[str], list[dict[str, Any]]]:
    """Read the images of a folder that have a mask next to them.

    Args:
        folder: the folder (read recursively).
        class_from_folder: True to take the class from the folder that holds each image.

    Returns:
        The names of the classes some mask shows (sorted) and ``[{id, path, mask, class}]`` in path order; a
        folder whose masks are all empty (images without regions) is not a class.
    """
    found = []
    shown: set[str] = set()
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or path.stem.endswith("_label"):
            continue
        mask = mask_of(path)
        if mask is None:
            continue
        name = path.parent.name if class_from_folder else SINGLE_CLASS
        identifier = path.relative_to(folder).with_suffix("").as_posix().replace("/", "_")
        found.append({"id": identifier, "path": str(path), "mask": str(mask), "class": name})
        if name not in shown:
            with Image.open(mask) as opened:
                if int(np.asarray(opened.convert("L")).max()) > 0:
                    shown.add(name)
    return sorted(shown), found


def class_map_of(item: dict[str, Any], classes: Sequence[str], size: tuple[int, int]) -> np.ndarray:
    """Paint the regions of one image into a map of labels.

    Args:
        item: an item of ``read_coco`` (``polygons``) or ``read_pairs`` (``mask``, ``class``).
        classes: the class names.
        size: the width and height of the image.

    Returns:
        uint8 ``(height, width)``, 0 the background and ``i + 1`` the class ``classes[i]``.
    """
    if "mask" in item:
        with Image.open(str(item["mask"])) as opened:
            grey = opened.convert("L")
            if grey.size != size:
                grey = grey.resize(size, Image.Resampling.NEAREST)
        name = str(item["class"])
        label = classes.index(name) + 1 if name in classes else 0
        result: np.ndarray = np.where(np.asarray(grey) > 0, label, 0).astype(np.uint8)
        return result
    canvas = Image.new("L", size, 0)
    draw = ImageDraw.Draw(canvas)
    for label, points in item.get("polygons") or []:
        if len(points) >= 6:
            draw.polygon([(points[i], points[i + 1]) for i in range(0, len(points) - 1, 2)], fill=int(label))
    painted: np.ndarray = np.asarray(canvas, dtype=np.uint8)
    return painted


def precompute(
    items: Sequence[dict[str, Any]],
    classes: Sequence[str],
    out: Path,
    encode: Callable[[Image.Image], np.ndarray],
    decode: Callable[[str], Image.Image],
) -> int:
    """Keep the patch tokens and the patch shares of every image not done yet.

    Args:
        items: the images (``read_coco`` or ``read_pairs``).
        classes: the class names.
        out: the output folder.
        encode: gives the patch tokens ``(h, w, D)`` of an image.
        decode: reads an image file as RGB.

    Returns:
        How many images were written in this run.
    """
    out.mkdir(parents=True, exist_ok=True)
    (out / CLASSES_FILE).write_text(json.dumps(list(classes)), encoding="utf-8")
    written = 0
    for number, item in enumerate(items):
        target = out / f"{item['id']}.npz"
        if target.is_file():
            continue
        image = decode(str(item["path"]))
        tokens = encode(image)
        grid = (int(tokens.shape[0]), int(tokens.shape[1]))
        painted = class_map_of(item, classes, image.size)
        fractions = dense_head.patch_fractions(painted, grid, len(classes) + 1)
        np.savez(
            target,
            tokens=tokens.reshape(-1, tokens.shape[2]).astype(np.float16),
            fractions=fractions.reshape(-1, len(classes) + 1).astype(np.float16),
        )
        written += 1
        print(f"{number + 1}/{len(items)} {item['id']}")
    return written


def load(folder: Path) -> SegData:
    """Read a folder written by ``precompute``.

    Args:
        folder: the folder.

    Returns:
        The dataset, images in name order.
    """
    classes = [str(name) for name in json.loads((folder / CLASSES_FILE).read_text(encoding="utf-8"))]
    images = []
    for path in sorted(folder.glob("*.npz")):
        with np.load(path, allow_pickle=False) as stored:
            images.append(SegImage(path.stem, stored["tokens"], stored["fractions"].astype(np.float32)))
    return SegData(folder.name, classes, images)


def split_images(count: int, seed: int, share: float = TEST_SHARE) -> tuple[np.ndarray, np.ndarray]:
    """Split the images into the reference and the pool, at random.

    Args:
        count: how many images.
        seed: the seed.
        share: the share kept as the reference.

    Returns:
        The reference and the pool image positions, each sorted.
    """
    order = np.random.default_rng(seed).permutation(count)
    cut = max(1, int(round(share * count)))
    return np.sort(order[:cut]), np.sort(order[cut:])


def learn(
    data: SegData, positions: Sequence[int], negatives: Sequence[tuple[int, np.ndarray]] = (), seed: int = 0
) -> Any:
    """Fit the head of the family on labelled images, as its ``fit`` does (logistic head, folds by image).

    Args:
        data: the dataset.
        positions: the labelled images (complete: their background counts).
        negatives: ``(image, patch rows)`` taught as the background on top of the labels.
        seed: the seed of the head.

    Returns:
        The head, or None when no labelled patch has a class.
    """
    tokens, labels, owners = [], [], []
    for position in positions:
        image = data.images[int(position)]
        found = dense_head.patch_labels(image.fractions, LABEL_SHARE)
        keep = found >= 0
        tokens.append(image.tokens[keep].astype(np.float32))
        labels.append(found[keep])
        owners.append(np.full(int(keep.sum()), int(position), dtype=np.int64))
    for position, rows in negatives:
        tokens.append(data.images[int(position)].tokens[rows].astype(np.float32))
        labels.append(np.zeros(len(rows), dtype=np.int64))
        owners.append(np.full(len(rows), int(position), dtype=np.int64))
    if not labels or not (np.concatenate(labels) > 0).any():
        return None
    return dense_head.fit_head(
        np.concatenate(tokens),
        np.concatenate(labels),
        len(data.classes) + 1,
        dense_head.LOGISTIC,
        seed,
        np.concatenate(owners),
    )


def probabilities(head: Any, image: SegImage) -> np.ndarray:
    """Give the probability of each class of each patch, remapped so each threshold falls at 0.5.

    Args:
        head: the head.
        image: the image.

    Returns:
        float32 ``(P, C)``.
    """
    result: np.ndarray = dense_head.head_probs(head, image.tokens.astype(np.float32))
    return result


def answer(probs: np.ndarray) -> np.ndarray:
    """Give the label of each patch from its probabilities, as the core reads a region file.

    Args:
        probs: ``(P, C)``.

    Returns:
        int64 ``(P,)``: the best class (``i + 1``) when its probability is at least 0.5, else 0.
    """
    best = probs.argmax(axis=1)
    result: np.ndarray = np.where(probs.max(axis=1) >= 0.5, best + 1, 0).astype(np.int64)
    return result


def confusion(truth: np.ndarray, guess: np.ndarray, count: int) -> np.ndarray:
    """Count the patches of each pair of labels.

    Args:
        truth: int ``(P,)``.
        guess: int ``(P,)``.
        count: the number of labels, background included.

    Returns:
        int64 ``(count, count)``, rows the truth.
    """
    result: np.ndarray = np.bincount(truth * count + guess, minlength=count * count).reshape(count, count)
    return result


def miou_of(matrix: np.ndarray) -> float:
    """Give the mean IoU of the classes from a confusion matrix (0 when no class is a value).

    Args:
        matrix: ``(C + 1, C + 1)``, row and column 0 the background.

    Returns:
        The mean over the classes with a patch in the truth or the answer.
    """
    hits = np.diag(matrix)[1:].astype(np.float64)
    union = matrix.sum(axis=0)[1:] + matrix.sum(axis=1)[1:] - hits
    present = union > 0
    return float(np.mean(hits[present] / union[present])) if present.any() else 0.0


def reference_matrices(head: Any, data: SegData, reference: Sequence[int]) -> np.ndarray:
    """Give the confusion matrix of every reference image (all background without a head).

    Args:
        head: the head, or None.
        data: the dataset.
        reference: the reference image positions.

    Returns:
        ``(R, C + 1, C + 1)``.
    """
    count = len(data.classes) + 1
    matrices = []
    for position in reference:
        image = data.images[int(position)]
        guess = np.zeros(len(image.truth), np.int64) if head is None else answer(probabilities(head, image))
        matrices.append(confusion(image.truth, guess, count))
    return np.stack(matrices) if matrices else np.zeros((0, count, count), np.int64)


def dino_encoder(weights: Path, resolution: int, threads: int) -> Callable[[Image.Image], np.ndarray]:
    """Build the family's network once and give its patch encoder.

    Args:
        weights: the DINOv2 ViT-S/14 weights file (the component the app verified).
        resolution: the side of the image the network sees.
        threads: CPU threads (0 for the default).

    Returns:
        The ``encode`` of the worker of the family.
    """
    worker: Any = importlib.import_module("dense_regions")
    family = worker.Family(
        {
            "component": {"dino": {"weights": str(weights)}},
            "params": {"resolution": resolution},
            "device": "cpu",
            "threads": threads,
        }
    )
    family.load()
    encode: Callable[[Image.Image], np.ndarray] = family.encode
    return encode


def main() -> None:
    """Precompute one dataset."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", type=Path, default=None)
    parser.add_argument("--images", type=Path, default=None)
    parser.add_argument("--pairs", type=Path, default=None)
    parser.add_argument("--class-from-folder", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dino", type=Path, required=True)
    parser.add_argument("--resolution", type=int, default=RESOLUTION)
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    if args.coco is not None:
        classes, items = read_coco(args.coco, args.images or args.coco.parent)
    else:
        classes, items = read_pairs(args.pairs, args.class_from_folder)
    encode = dino_encoder(args.dino, args.resolution, args.threads)
    count = precompute(items, classes, args.out, encode, embedding.decode)
    print(f"{count} images written to {args.out}")


if __name__ == "__main__":
    main()
