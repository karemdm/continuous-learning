"""The contract tests every segmentation family passes (docs/models/README.md 2.6), without any download.

A family's test module calls ``check_family(family_id, tmp_path, monkeypatch)`` (or the single checks). The
worker module is loaded from the file its manifest names, as ``workers/run.py`` does, and driven
in-process with a protocol session writing to memory. The outputs are read with the readers of the core
(``ml/mask_predictions``), so a family that writes a file the core refuses fails here. The family says what it
produces (``instance_masks`` or ``region_probs``) and the checks follow it.

Checks: ``self_check`` passes; ``fit`` writes its artefact, the validation folder and the prediction
folder with a valid file for every readable image, and reads a dataset view with both polygons and mask PNG
files;
``predict`` with the artefact gives the same files; two runs with the same seed give the same files; a cancel
stops between images; one unreadable image gives a ``bad_image`` warning and the rest is predicted.
"""

import importlib.util
import io
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
from PIL import Image
from tests.continuous_learning.ml.workers.conftest import cancel

from continuous_learning.ml.catalog.families import Families, resolve_params
from continuous_learning.ml.detection.box_data import VIEW_FILE, write_view
from continuous_learning.ml.segmentation.mask_predictions import (
    INSTANCES_FOLDER,
    REGIONS_FOLDER,
    check_files,
    read_instances,
    read_regions,
)
from continuous_learning.ml.workers._protocol import Session

CLASSES = ["c001", "c002"]
SIZE = (32, 24)
FOLDERS = {"instance_masks": INSTANCES_FOLDER, "region_probs": REGIONS_FOLDER}


def load_worker(family_id: str, monkeypatch) -> tuple[ModuleType, dict[str, Any], str]:
    """Load the worker module of a family from its file; give its default parameters on CPU and its output."""
    family = Families().get(family_id)
    monkeypatch.syspath_prepend(str(Path(family.worker).parent))
    spec = importlib.util.spec_from_file_location(f"contract_{family_id.replace('-', '_')}", family.worker)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, resolve_params(family, {}, "cpu"), FOLDERS[family.produces[0]]


def write_images(folder: Path, count: int, start: int = 0) -> list[dict[str, str]]:
    """Write ``count`` small distinct pictures and give them as ``[{id, path}]``."""
    folder.mkdir(parents=True, exist_ok=True)
    items = []
    for number in range(start, start + count):
        path = folder / f"{number}.png"
        pixels = np.full((SIZE[1], SIZE[0], 3), (number * 40) % 256, dtype=np.uint8)
        pixels[number % SIZE[1], number % SIZE[0]] = 255
        Image.fromarray(pixels).save(path)
        items.append({"id": f"{number:016x}", "path": str(path)})
    return items


def write_mask(path: Path, left: int, top: int, width: int, height: int) -> str:
    """Write a 1-bit mask PNG of the size of the images with one block and give its path."""
    pixels = np.zeros((SIZE[1], SIZE[0]), dtype=bool)
    pixels[top : top + height, left : left + width] = True
    Image.fromarray(pixels).save(path, format="PNG")
    return str(path)


def build_spec(
    folder: Path, params: dict[str, Any], op: str = "fit", extra: dict[str, Any] | None = None, **inputs: Any
) -> dict[str, Any]:
    """Write a dataset view of four images (a mask and a polygon each) and give the spec of an operation."""
    train = write_images(folder / "train", 4)
    lines = []
    for number, item in enumerate(train):
        mask = write_mask(folder / f"mask{number}.png", 2 + number, 3, 10, 8)
        polygon = {
            "kind": "polygon",
            "class": CLASSES[1],
            "points": [[0.1, 0.5], [0.5, 0.5], [0.3, 0.9]],
            "holes": [],
        }
        lines.append(
            {
                "image_id": item["id"],
                "path": item["path"],
                "w": SIZE[0],
                "h": SIZE[1],
                "group": item["id"],
                "objects": [{"kind": "mask", "class": CLASSES[0], "png": mask}, polygon],
                "absent": [],
                "complete": number == 0,
            }
        )
    write_view(folder / VIEW_FILE, lines)
    return {
        **(extra or {}),
        "op": op,
        "seed": 7,
        "device": "cpu",
        "params": params,
        "out_dir": str(folder / "out"),
        "inputs": {"classes": CLASSES, "dataset": str(folder / VIEW_FILE), **inputs},
    }


def session() -> tuple[Session, io.StringIO]:
    """A protocol session writing to memory."""
    out = io.StringIO()
    return Session("j1", out), out


def read_output(folder: Path, name: str, items: list[dict[str, str]]) -> dict[str, Any]:
    """Read a prediction folder with the readers of the core: image id to the objects or the probabilities."""
    target = folder / "out" / name
    ids = {item["id"] for item in items}
    found: dict[str, Any] = {}
    for image_id in sorted(check_files(target, ids)):
        if name.endswith(INSTANCES_FOLDER):
            masks = read_instances(target / f"{image_id}.npz", CLASSES, SIZE)
            found[image_id] = [(item.class_id, item.score, item.mask.tobytes()) for item in masks]
        else:
            region = read_regions(target / f"{image_id}.npz", CLASSES)
            found[image_id] = region.probs.tobytes()
    return found


def check_self_check(module: ModuleType, params: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """``self_check`` passes on tiny inputs."""
    spec = {**(extra or {}), "params": params, "seed": 0}
    assert module.Family(spec).self_check(session()[0])["ok"] is True


def check_fit_and_predict(
    module: ModuleType, params: dict[str, Any], folder: Path, name: str, extra: dict[str, Any] | None = None
) -> dict[str, Any]:
    """``fit`` writes the artefact and both prediction folders; ``predict`` with the artefact agrees."""
    validation = write_images(folder / "validation", 2, start=10)
    targets = write_images(folder / "predict", 3, start=20)
    spec = build_spec(folder, params, extra=extra, validation=validation, predict=targets)
    result = module.Family(spec).fit(session()[0])
    assert result["trained"] is True and result["objects"] == 8
    assert any((folder / "out" / "weights").iterdir())
    assert set(read_output(folder, f"validation.{name}", validation)) == {item["id"] for item in validation}
    predicted = read_output(folder, name, targets)
    assert set(predicted) == {item["id"] for item in targets}
    weights = next((folder / "out" / "weights").iterdir())
    again = folder / "again"
    spec = {**spec, "op": "predict", "out_dir": str(again / "out")}
    spec["inputs"] = {"classes": CLASSES, "weights": str(weights), "predict": targets}
    module.Family(spec).predict(session()[0])
    assert read_output(again, name, targets) == predicted
    return predicted


def check_determinism(
    module: ModuleType, params: dict[str, Any], folder: Path, name: str, extra: dict[str, Any] | None = None
) -> None:
    """Two runs with the same seed give the same files."""
    runs = []
    for run in ("one", "two"):
        targets = write_images(folder / run / "predict", 3, start=20)
        module.Family(build_spec(folder / run, params, extra=extra, predict=targets)).fit(session()[0])
        runs.append(read_output(folder / run, name, targets))
    assert runs[0] == runs[1]


def check_cancel(
    module: ModuleType, params: dict[str, Any], folder: Path, name: str, extra: dict[str, Any] | None = None
) -> None:
    """A cancel before the first image predicts nothing and reports the training as not done."""
    targets = write_images(folder / "predict", 3, start=20)
    cancelled, _ = session()
    cancel(cancelled)
    result = module.Family(build_spec(folder, params, extra=extra, predict=targets)).fit(cancelled)
    assert result["trained"] is False
    assert read_output(folder, name, targets) == {}


def check_bad_image(
    module: ModuleType, params: dict[str, Any], folder: Path, name: str, extra: dict[str, Any] | None = None
) -> None:
    """One unreadable image gives a ``bad_image`` warning and the others are predicted."""
    targets = write_images(folder / "predict", 2, start=20)
    broken = {"id": "00000000000000ff", "path": str(folder / "missing.png")}
    spec = build_spec(folder, params, extra=extra, predict=[targets[0], broken, targets[1]])
    live, out = session()
    assert module.Family(spec).fit(live)["trained"] is True
    warnings = [json.loads(line) for line in out.getvalue().splitlines() if '"warning"' in line]
    assert any(item.get("code") == "bad_image" for item in warnings)
    assert set(read_output(folder, name, [*targets, broken])) == {item["id"] for item in targets}


def check_family(
    family_id: str,
    folder: Path,
    monkeypatch,
    params: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
) -> None:
    """Run every contract check of a segmentation family.

    ``params`` overrides the default parameters (a smaller grid, for example, to keep the test fast);
    ``extra`` joins every spec (a family with a network gets ``{"test": {"random_weights": true}}``).
    """
    module, defaults, name = load_worker(family_id, monkeypatch)
    values = {**defaults, **(params or {})}
    check_self_check(module, values, extra)
    check_fit_and_predict(module, values, folder / "fit", name, extra)
    check_determinism(module, values, folder / "determinism", name, extra)
    check_cancel(module, values, folder / "cancel", name, extra)
    check_bad_image(module, values, folder / "bad", name, extra)
