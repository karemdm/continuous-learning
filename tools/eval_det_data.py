"""The data of the offline detection evaluations: the regions of the matching family on real images.

The detection harnesses (``tools/eval_det_*.py``) replay what a person does with ``det-matching-ntt`` without
the server. Everything after the two networks is NumPy (``workers/_matching.py``), so the networks run once
per image here (``precompute``): the worker of the family finds the regions of the image (SAM 2.1 automatic
masks, DINOv2 tokens pooled under each mask, the same code and cache format as the app) and embeds every box
of the dataset as an exemplar (SAM decodes the box prompt). Each image is kept as one ``<image>.npz`` in an
output folder, so a stopped run goes on where it stopped.

The datasets are COCO folders (``coco.json`` and ``images/``); nothing here is shipped in the package and the
datasets are never copied into the repository. A category with no box is left out (the RF100 super-category).

Usage::

    python tools/eval_det_data.py --coco <folder> --out <folder> --sam <sam2.1_hiera_tiny.pt> \
        --dino <dinov2 weights> [--points 16] [--limit 100]
"""

import argparse
import importlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

WORKERS = Path(__file__).resolve().parents[1] / "src" / "continuous_learning" / "ml" / "workers"
sys.path.insert(0, str(WORKERS))
det_matching: Any = importlib.import_module("det_matching")

SAM_MODEL = "configs/sam2.1/sam2.1_hiera_t.yaml"
DINO_MODEL = "vit_small_patch14_dinov2.lvd142m"
TEST_SHARE = 0.3  # the share of the images kept as the reference of an evaluation
CLASSES_FILE = "classes.json"


@dataclass(frozen=True)
class DetImage:
    """One image as the harnesses see it.

    Attributes:
        image_id: the image.
        boxes: its region boxes ``(R, 4)`` relative ``x, y, w, h``.
        vectors: their L2-normalised embeddings ``(R, D)``.
        truth: its boxes ``(T, 4)`` relative ``x, y, w, h``.
        labels: their class index ``(T,)``.
        exemplars: the exemplar embedding of each box ``(T, D)``.
    """

    image_id: str
    boxes: np.ndarray
    vectors: np.ndarray
    truth: np.ndarray
    labels: np.ndarray
    exemplars: np.ndarray


@dataclass(frozen=True)
class DetData:
    """The images of one dataset with their regions and boxes.

    Attributes:
        name: a short name (the output folder).
        classes: the class names, in the order of the labels.
        images: the images.
    """

    name: str
    classes: list[str]
    images: list[DetImage]


class Session:
    """The protocol session the worker expects, without a server: never cancelled, warnings printed."""

    def cancelled(self) -> bool:
        """Say the run goes on.

        Returns:
            False.
        """
        return False

    def progress(self, phase: str, done: int, total: int) -> None:
        """Ignore the progress of a phase.

        Args:
            phase: the phase.
            done: steps done.
            total: steps in all.
        """

    def warning(self, code: str, message: str, data: dict[str, Any]) -> None:
        """Print a warning of the worker.

        Args:
            code: the warning code.
            message: the text.
            data: its details.
        """
        print(f"warning {code}: {message}")

    def log(self, message: str) -> None:
        """Print a log line of the worker.

        Args:
            message: the text.
        """
        print(message)


def read_coco(folder: Path) -> tuple[list[str], list[dict[str, Any]]]:
    """Read a COCO folder: its classes with boxes and its images with relative boxes.

    Args:
        folder: holds ``coco.json`` and ``images/``.

    Returns:
        The class names and ``[{id, path, boxes, labels}]`` (boxes relative ``x, y, w, h``), in file order.
    """
    coco = json.loads((folder / "coco.json").read_text(encoding="utf-8"))
    used = sorted({int(item["category_id"]) for item in coco["annotations"]})
    names = {int(item["id"]): str(item["name"]) for item in coco["categories"]}
    index = {category: number for number, category in enumerate(used)}
    items: dict[int, dict[str, Any]] = {
        int(image["id"]): {
            "id": f"{int(image['id']):06d}",
            "path": str(folder / "images" / image["file_name"]),
            "size": (float(image["width"]), float(image["height"])),
            "boxes": [],
            "labels": [],
        }
        for image in coco["images"]
    }
    for note in coco["annotations"]:
        item = items[int(note["image_id"])]
        width, height = item["size"]
        x, y, w, h = (float(value) for value in note["bbox"])
        if w > 0 and h > 0:
            item["boxes"].append([x / width, y / height, w / width, h / height])
            item["labels"].append(index[int(note["category_id"])])
    return [names[category] for category in used], list(items.values())


def worker_spec(sam_weights: str, dino_weights: str, points: int, cache: Path) -> dict[str, Any]:
    """Describe the CPU pair of the family as the server does (Hiera-T and ViT-S/14).

    Args:
        sam_weights: the SAM 2.1 tiny checkpoint.
        dino_weights: the DINOv2 ViT-S/14 weights.
        points: the points per side of the grid.
        cache: the regions cache folder of the worker.

    Returns:
        The ``spec.json`` content.
    """
    return {
        "seed": 0,
        "device": "cpu",
        "params": {"points_per_side": points},
        "inputs": {"cache": str(cache)},
        "component": {
            "sam": {"model": SAM_MODEL, "size": 1024, "weights": sam_weights},
            "dino": {"model": DINO_MODEL, "size": 448, "weights": dino_weights, "interpolation": "bicubic"},
        },
    }


def precompute(folder: Path, out: Path, spec: dict[str, Any], limit: int | None = None, seed: int = 0) -> int:
    """Find the regions and the exemplars of every image of a COCO folder (resumable).

    Args:
        folder: the COCO folder.
        out: where each ``<image>.npz`` and ``classes.json`` go.
        spec: the worker spec (``worker_spec``, or a fake one in tests).
        limit: at most this many images, a seeded sample of them; all when None.
        seed: the seed of the sample.

    Returns:
        How many images were computed now (the ones already there are skipped).
    """
    classes, items = read_coco(folder)
    if limit is not None and limit < len(items):
        picked = np.sort(np.random.default_rng(seed).choice(len(items), limit, replace=False))
        items = [items[int(index)] for index in picked]
    out.mkdir(parents=True, exist_ok=True)
    (out / CLASSES_FILE).write_text(json.dumps(classes), encoding="utf-8")
    family = det_matching.Family(spec)
    session = Session()
    done = 0
    for item in items:
        target = out / f"{item['id']}.npz"
        if target.is_file():
            continue
        found = family.regions(item, session, item["boxes"])
        if found is None:
            continue
        regions, exemplars = found
        np.savez(
            target,
            boxes=regions["boxes"],
            vectors=regions["vectors"].astype(np.float16),
            truth=np.asarray(item["boxes"], dtype=np.float32).reshape(-1, 4),
            labels=np.asarray(item["labels"], dtype=np.int64),
            exemplars=exemplars.astype(np.float16),
        )
        done += 1
        print(f"{out.name}: {item['id']} ({regions['boxes'].shape[0]} regions)", flush=True)
    return done


def load(out: Path) -> DetData:
    """Read the regions of a dataset computed by ``precompute``.

    Args:
        out: the output folder.

    Returns:
        The dataset, its images in name order.
    """
    images = []
    for path in sorted(out.glob("*.npz")):
        with np.load(path, allow_pickle=False) as stored:
            images.append(
                DetImage(
                    path.stem,
                    stored["boxes"].astype(np.float32),
                    stored["vectors"].astype(np.float32),
                    stored["truth"].astype(np.float32),
                    stored["labels"].astype(np.int64),
                    stored["exemplars"].astype(np.float32),
                )
            )
    classes = [str(name) for name in json.loads((out / CLASSES_FILE).read_text(encoding="utf-8"))]
    return DetData(out.name, classes, images)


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


def pick_support(data: DetData, pool: np.ndarray, shots: int, rng: np.random.Generator) -> list[int]:
    """Pick support images at random from the pool until every class has ``shots`` boxes (or the pool ends).

    Args:
        data: the dataset.
        pool: the image positions to pick from.
        shots: the boxes wanted per class.
        rng: the random generator.

    Returns:
        The picked image positions, in pick order.
    """
    counts = np.zeros(len(data.classes), dtype=np.int64)
    picked = []
    for position in rng.permutation(pool):
        labels = data.images[int(position)].labels
        if labels.size and np.any(counts[labels] < shots):
            picked.append(int(position))
            np.add.at(counts, labels, 1)
        if np.all(counts >= shots):
            break
    return picked


def main() -> None:
    """Run ``precompute`` from the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coco", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sam", required=True)
    parser.add_argument("--dino", required=True)
    parser.add_argument("--points", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    spec = worker_spec(args.sam, args.dino, args.points, args.out / "_regions")
    print(precompute(args.coco, args.out, spec, args.limit), "images computed")


if __name__ == "__main__":
    main()
