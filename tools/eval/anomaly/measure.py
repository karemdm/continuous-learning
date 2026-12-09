"""Offline check of the anomaly family ``ano-anomalydino`` against the numbers of the AnomalyDINO paper.

The paper (Damm et al., WACV 2025) reports the image AUROC on MVTec AD with ``k`` Normal training images
(few-shot). This harness runs the app's own worker (``ml/workers/anomalydino.py``, through ``run.py``, as the
server does) on a folder laid out like MVTec AD::

    <data>/train/<category>/good/*.png
    <data>/test/<category>/<good or defect>/*.png

For every category and seed it draws ``--shots`` Normal images from ``train/<category>/good`` (seeded), builds
the bank (``fit``), scores every test image (``predict``) and measures the image AUROC of the test images
with ``ml/anomaly/anomaly.py``. The table gives the mean over the seeds per category and the mean of the
categories, the foreground mask decision of ``auto`` and the images per second.

Usage::

    python -m tools.eval.anomaly.measure --data <mvtec> --weights <dinov2 ViT-S/14 safetensors> --shots 1 \
        --seeds 3 [--category bottle ...] [--resolution 448] [--mask auto] [--out table.md]
"""

import argparse
import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from continuous_learning.ml.anomaly.anomaly import auroc
from continuous_learning.ml.core.runner import RUN_SCRIPT

GOOD = "good"
FAMILY = "ano-anomalydino"
WORKER = Path(RUN_SCRIPT).parent / "anomalydino.py"
MODEL = "vit_small_patch14_dinov2.lvd142m"
EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})


@dataclass(frozen=True)
class Category:
    """The images of one category.

    Attributes:
        name: the folder name.
        train: the Normal training images.
        test: the test images.
        abnormal: whether each test image is a defect image.
    """

    name: str
    train: list[Path]
    test: list[Path]
    abnormal: list[bool]


@dataclass(frozen=True)
class Outcome:
    """What one run of a category gave.

    Attributes:
        auroc: the image AUROC of the test images.
        masked: whether the foreground mask was used.
        images_per_second: the speed of ``predict``.
    """

    auroc: float
    masked: bool
    images_per_second: float


def images_in(folder: Path) -> list[Path]:
    """List the image files of a folder, sorted.

    Args:
        folder: the folder.

    Returns:
        The image files (none when the folder does not exist).
    """
    if not folder.is_dir():
        return []
    return sorted(item for item in folder.iterdir() if item.suffix.lower() in EXTENSIONS)


def read_category(data: Path, name: str) -> Category:
    """Read the files of one category.

    Args:
        data: the root folder (``train`` and ``test`` inside).
        name: the category.

    Returns:
        The category.
    """
    test: list[Path] = []
    abnormal: list[bool] = []
    folder = data / "test" / name
    for kind in sorted(item for item in folder.iterdir() if item.is_dir()) if folder.is_dir() else []:
        found = images_in(kind)
        test.extend(found)
        abnormal.extend([kind.name != GOOD] * len(found))
    return Category(name, images_in(data / "train" / name / GOOD), test, abnormal)


def categories_in(data: Path) -> list[str]:
    """List the categories that have Normal training images and test images.

    Args:
        data: the root folder.

    Returns:
        The category names, sorted.
    """
    train = data / "train"
    names = sorted(item.name for item in train.iterdir() if item.is_dir()) if train.is_dir() else []
    return [name for name in names if (data / "test" / name).is_dir()]


def pick_shots(train: list[Path], shots: int, seed: int) -> list[Path]:
    """Draw the Normal images of one run.

    Args:
        train: the Normal training images.
        shots: how many.
        seed: the seed of the draw.

    Returns:
        ``shots`` images (all of them when there are fewer).
    """
    order = np.random.default_rng(seed).permutation(len(train))
    return [train[index] for index in order[:shots]]


def spec_of(
    op: str, images: list[Path], out_dir: Path, options: argparse.Namespace, bank: Path | None
) -> dict:
    """Write the spec of one worker operation.

    Args:
        op: ``fit`` or ``predict``.
        images: the images.
        out_dir: where the worker writes.
        options: the command line.
        bank: the bank of a ``fit`` (``predict`` only).

    Returns:
        The spec.
    """
    return {
        "protocol": 1,
        "job": f"eval-{op}",
        "op": op,
        "family": FAMILY,
        "family_version": 1,
        "worker": str(WORKER),
        "component": {"model": MODEL, "weights": str(options.weights)},
        "params": {"resolution": options.resolution, "k": 1, "foreground_mask": options.mask},
        "inputs": {
            "images": [{"id": f"i{index:05d}", "path": str(path)} for index, path in enumerate(images)],
            "bank": str(bank) if bank else None,
        },
        "device": "cpu",
        "threads": options.threads,
        "seed": 0,
        "out_dir": str(out_dir),
    }


def run_worker(spec: dict, folder: Path, python: str) -> dict:
    """Run one worker operation through ``run.py`` and give its result.

    Args:
        spec: the spec.
        folder: where the spec is written.
        python: the ML Python.

    Returns:
        The ``result`` of the ``done`` line.

    Raises:
        RuntimeError: when the worker ends without a ``done`` line.
    """
    path = folder / f"{spec['op']}.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    finished = subprocess.run(
        [python, str(RUN_SCRIPT), str(path)], capture_output=True, text=True, check=False, encoding="utf-8"
    )
    for line in finished.stdout.splitlines():
        message = json.loads(line)
        if message.get("type") == "done":
            result: dict = message["result"]
            return result
    raise RuntimeError(f"{spec['op']} failed: {finished.stdout[-2000:]} {finished.stderr[-2000:]}")


def run_category(category: Category, seed: int, options: argparse.Namespace) -> Outcome:
    """Fit on the drawn Normal images of a category and measure the test images.

    Args:
        category: the category.
        seed: the seed of the draw.
        options: the command line.

    Returns:
        The outcome.
    """
    with tempfile.TemporaryDirectory(dir=options.work) as work:
        folder = Path(work)
        shots = pick_shots(category.train, options.shots, seed)
        fit = run_worker(spec_of("fit", shots, folder / "fit", options, None), folder, options.python)
        predicted = run_worker(
            spec_of("predict", category.test, folder / "predict", options, folder / "fit" / "bank.npz"),
            folder,
            options.python,
        )
        scores = np.load(folder / "predict" / "image_scores.npy")
        ids = json.loads((folder / "predict" / "ids.json").read_text(encoding="utf-8"))
        flags = np.asarray([category.abnormal[int(item[1:])] for item in ids], dtype=bool)
        return Outcome(
            auroc(scores[~flags], scores[flags]), bool(fit["foreground_mask"]), predicted["images_per_second"]
        )


def table(rows: dict[str, list[Outcome]], options: argparse.Namespace) -> str:
    """Write the result as a Markdown table.

    Args:
        rows: the outcomes of every category, one per seed.
        options: the command line.

    Returns:
        The table, with the mean of the categories last.
    """
    lines = [
        f"Image AUROC (%), {options.shots}-shot, {options.resolution} px, mask {options.mask}, "
        f"mean of {options.seeds} seeds",
        "",
        "| Category | I-AUROC | Mask used | Images/s |",
        "|---|---|---|---|",
    ]
    means = []
    for name, outcomes in rows.items():
        value = float(np.mean([item.auroc for item in outcomes])) * 100.0
        means.append(value)
        masked = "yes" if outcomes[0].masked else "no"
        speed = float(np.mean([item.images_per_second for item in outcomes]))
        lines.append(f"| {name} | {value:.1f} | {masked} | {speed:.2f} |")
    lines.append(f"| **mean** | **{float(np.mean(means)):.1f}** | | |")
    return "\n".join(lines) + "\n"


def parse(argv: list[str]) -> argparse.Namespace:
    """Read the command line.

    Args:
        argv: the arguments.

    Returns:
        The options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--category", action="append", default=[])
    parser.add_argument("--shots", type=int, default=1)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--resolution", type=int, default=448)
    parser.add_argument("--mask", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--work", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    """Run the check and print the table.

    Args:
        argv: the arguments after the script name.

    Returns:
        The exit code.
    """
    options = parse(argv)
    rows: dict[str, list[Outcome]] = {}
    for name in options.category or categories_in(options.data):
        category = read_category(options.data, name)
        rows[name] = [run_category(category, seed, options) for seed in range(options.seeds)]
        print(f"{name}: {np.mean([item.auroc for item in rows[name]]) * 100:.1f}", flush=True)
    text = table(rows, options)
    print(text)
    if options.out:
        options.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
