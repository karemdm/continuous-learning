"""The contract tests every detection family passes (docs/models/README.md 2.6), without any download.

A family's test module calls ``check_family(family_id, tmp_path, monkeypatch)`` (or the single checks) with a
tiny variant. The worker module is loaded from the file its manifest names, as ``workers/run.py`` does, and
driven in-process with a protocol session writing to memory. The outputs are read with the core's own reader
(``ml/box_predictions.read_boxes``), so a family that writes a file the core refuses fails here.

Checks: ``self_check`` passes; ``fit`` writes its artefact, ``validation.boxes.jsonl`` and ``boxes.jsonl`` for
every readable image, in the shape of 2.3.2; ``predict`` with the artefact gives the same boxes; two runs with
the same seed give the same boxes (``allclose``); a cancel stops between images; one unreadable image gives a
``bad_image`` warning and the rest is predicted.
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
from continuous_learning.ml.detection.box_predictions import BOXES_FILE, read_boxes
from continuous_learning.ml.workers._protocol import Session

CLASSES = ["c001", "c002"]
VALIDATION_FILE = "validation.boxes.jsonl"
SIZE = (32, 24)


def load_worker(family_id: str, monkeypatch) -> tuple[ModuleType, dict[str, Any]]:
    """Load the worker module of a family from its file and give its default parameters on CPU."""
    family = Families().get(family_id)
    monkeypatch.syspath_prepend(str(Path(family.worker).parent))
    spec = importlib.util.spec_from_file_location(f"contract_{family_id.replace('-', '_')}", family.worker)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, resolve_params(family, {}, "cpu")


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


def build_spec(
    folder: Path, params: dict[str, Any], op: str = "fit", extra: dict[str, Any] | None = None, **inputs: Any
) -> dict[str, Any]:
    """Write a dataset view of four images with boxes of two classes and give the spec of an operation.

    ``extra`` is merged into the spec (a family with components gives ``test`` and ``component`` there).
    """
    train = write_images(folder / "train", 4)
    lines = [
        {
            "image_id": item["id"],
            "path": item["path"],
            "w": SIZE[0],
            "h": SIZE[1],
            "group": item["id"],
            "objects": [
                {"kind": "box", "class": CLASSES[number % 2], "bbox": [0.1 * number, 0.1, 0.3, 0.4]},
            ],
            "absent": [],
            "complete": number == 0,
        }
        for number, item in enumerate(train)
    ]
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


def read_output(folder: Path, name: str, items: list[dict[str, str]]) -> dict[str, list]:
    """Read a prediction file with the core reader."""
    return read_boxes(folder / "out" / name, CLASSES, {item["id"]: SIZE for item in items})


def check_self_check(module: ModuleType, params: dict[str, Any], extra: dict[str, Any] | None = None) -> None:
    """``self_check`` passes on tiny inputs."""
    result = module.Family({**(extra or {}), "params": params, "seed": 0}).self_check(session()[0])
    assert result["ok"] is True


def check_fit_and_predict(
    module: ModuleType, params: dict[str, Any], folder: Path, extra: dict[str, Any] | None = None
) -> dict[str, list]:
    """``fit`` writes the artefact and both prediction files; ``predict`` with the artefact agrees."""
    validation = write_images(folder / "validation", 2, start=10)
    targets = write_images(folder / "predict", 3, start=20)
    spec = build_spec(folder, params, extra=extra, validation=validation, predict=targets)
    result = module.Family(spec).fit(session()[0])
    assert result["trained"] is True
    assert any((folder / "out" / "weights").iterdir())
    assert set(read_output(folder, VALIDATION_FILE, validation)) == {item["id"] for item in validation}
    predicted = read_output(folder, BOXES_FILE, targets)
    assert set(predicted) == {item["id"] for item in targets}
    assert all(
        box.class_id in CLASSES and 0 <= box.score <= 1 for boxes in predicted.values() for box in boxes
    )
    weights = next((folder / "out" / "weights").iterdir())
    again = folder / "again"
    spec = {**spec, "op": "predict", "out_dir": str(again / "out")}
    spec["inputs"] = {"classes": CLASSES, "weights": str(weights), "predict": targets}
    module.Family(spec).predict(session()[0])
    assert read_output(again, BOXES_FILE, targets) == predicted
    return predicted


def check_determinism(
    module: ModuleType, params: dict[str, Any], folder: Path, extra: dict[str, Any] | None = None
) -> None:
    """Two runs with the same seed give the same boxes."""
    runs = []
    for name in ("one", "two"):
        targets = write_images(folder / name / "predict", 3, start=20)
        spec = build_spec(folder / name, params, extra=extra, predict=targets)
        module.Family(spec).fit(session()[0])
        found = read_output(folder / name, BOXES_FILE, targets)
        runs.append([[(*box.bbox, box.score) for box in found[item["id"]]] for item in targets])
    for first, second in zip(*runs, strict=True):
        assert np.allclose(np.array(first), np.array(second))


def check_cancel(
    module: ModuleType, params: dict[str, Any], folder: Path, extra: dict[str, Any] | None = None
) -> None:
    """A cancel before the first image predicts nothing and reports the training as not done."""
    targets = write_images(folder / "predict", 3, start=20)
    spec = build_spec(folder, params, extra=extra, predict=targets)
    cancelled, _ = session()
    cancel(cancelled)
    result = module.Family(spec).fit(cancelled)
    assert result["trained"] is False
    assert read_output(folder, BOXES_FILE, targets) == {}


def check_bad_image(
    module: ModuleType, params: dict[str, Any], folder: Path, extra: dict[str, Any] | None = None
) -> None:
    """One unreadable image gives a ``bad_image`` warning and the others are predicted."""
    targets = write_images(folder / "predict", 2, start=20)
    broken = {"id": "00000000000000ff", "path": str(folder / "missing.png")}
    spec = build_spec(folder, params, extra=extra, predict=[targets[0], broken, targets[1]])
    live, out = session()
    result = module.Family(spec).fit(live)
    assert result["trained"] is True
    warnings = [json.loads(line) for line in out.getvalue().splitlines() if '"warning"' in line]
    assert any(item.get("code") == "bad_image" for item in warnings)
    assert set(read_output(folder, BOXES_FILE, [*targets, broken])) == {item["id"] for item in targets}


def check_family(
    family_id: str,
    folder: Path,
    monkeypatch,
    extra: dict[str, Any] | None = None,
    params: dict[str, Any] | None = None,
) -> None:
    """Run every contract check of a detection family.

    ``extra`` is merged into every spec (``{"test": {"fake": True}}`` for a family with components) and
    ``params`` overrides the default parameters (fewer points, for example, to keep the test fast).
    """
    module, defaults = load_worker(family_id, monkeypatch)
    values = {**defaults, **(params or {})}
    check_self_check(module, values, extra)
    check_fit_and_predict(module, values, folder / "fit", extra)
    check_determinism(module, values, folder / "determinism", extra)
    check_cancel(module, values, folder / "cancel", extra)
    check_bad_image(module, values, folder / "bad", extra)
