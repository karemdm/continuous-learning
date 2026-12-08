"""The worker of ``det-derived-regions``: boxes from the region maps of another model (NumPy only).

Nothing is learned and no network is loaded here. The server describes a version of a region family
(``inputs.source``: the complete spec of its ``predict``, with its weights and networks) and the pairing of
the classes (``inputs.class_map``: class of the boxes to class of the regions). The worker runs that family on
the images, reads the ``regions/<image id>.npz`` files it wrote and turns the connected components of each
mapped class into boxes (``_derived.py``); the score of a box is the mean probability of its cells.

With ``inputs.anomaly`` (``{median, threshold}``) the source is a version of an anomaly family instead: its
``predict`` gets the images, writes ``anomaly/<image id>.npy`` (the patch map) and the worker puts each map on
the scale of the version (0.5 at its threshold) and treats it as the one plane of the class ``abnormal``;
a blob under ``min_relative_area`` of the largest blob of its map is left out (the fragments a defect leaves).

- ``fit``: predicts the images of the dataset view, the validation and ``inputs.predict`` at once, then writes
  ``validation.boxes.jsonl``, ``support.boxes.jsonl`` (the dataset images: nothing was learned from them, so
  they are not scored without themselves) and ``boxes.jsonl``, and ``weights/derived.json`` (the parameters
  and the class map it followed).
- ``predict``: the same for ``inputs.predict``, into ``boxes.jsonl``.
- ``self_check``: a synthetic map gives the expected boxes, twice.
"""

import importlib.util
import json
import sys
import time
from pathlib import Path
from typing import Any

import _derived
import numpy as np

REGIONS = "regions"
ANOMALY_FOLDER = "anomaly"
ABNORMAL = "abnormal"
SOURCE_FOLDER = "source"
WEIGHTS_FILE = "weights/derived.json"
BOXES_FILE = "boxes.jsonl"
VALIDATION_FILE = "validation.boxes.jsonl"
SUPPORT_FILE = "support.boxes.jsonl"
SELF_CHECK_PLANE = [[0.9, 0.9, 0.0, 0.0], [0.9, 0.9, 0.0, 0.8], [0.0, 0.0, 0.0, 0.8], [0.0, 0.0, 0.0, 0.0]]


def load_source(spec: dict[str, Any]) -> Any:
    """Build the worker of the region family from its spec.

    Args:
        spec: the spec of its ``predict`` (``worker`` is the path of its module).

    Returns:
        Its ``Family`` object.

    Raises:
        ValueError: if the module cannot be loaded.
    """
    path = Path(str(spec["worker"]))
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    module_spec = importlib.util.spec_from_file_location(f"source_{path.stem}", path)
    if module_spec is None or module_spec.loader is None:
        raise ValueError(f"cannot load the source worker {path.name}")
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.Family(spec)


class Family:
    """The worker of ``det-derived-regions``.

    Args:
        spec: the content of ``spec.json``.
    """

    def __init__(self, spec: dict[str, Any]) -> None:
        self.params: dict[str, Any] = spec.get("params") or {}
        self.inputs: dict[str, Any] = spec.get("inputs") or {}
        self.out_dir = Path(str(spec.get("out_dir") or "out"))
        self.classes = [str(name) for name in self.inputs.get("classes") or []]
        self.class_map = {str(key): str(value) for key, value in (self.inputs.get("class_map") or {}).items()}
        self.anomaly: dict[str, Any] | None = self.inputs.get("anomaly")
        self.threshold = float(self.params.get("region_threshold", 0.5))
        self.min_area = float(self.params.get("min_area", 0.001))
        self.morphology = str(self.params.get("morphology", "none"))
        self.relative = float(self.params.get("min_relative_area", 0.0))

    def fit(self, session: Any) -> dict[str, Any]:
        """Run the source on every image, then write the boxes of the three files.

        Args:
            session: the protocol session.

        Returns:
            ``{trained, boxes, predicted, skipped, train_seconds, predict_seconds}``; ``trained`` is false
            when the job was cancelled.
        """
        started = time.monotonic()
        text = Path(str(self.inputs["dataset"])).read_text(encoding="utf-8")
        lines = [json.loads(row) for row in text.splitlines() if row.strip()]
        train = [{"id": str(line["image_id"]), "path": str(line["path"])} for line in lines]
        validation = list(self.inputs.get("validation") or [])
        predict = list(self.inputs.get("predict") or [])
        every = list({str(item["id"]): item for item in [*train, *validation, *predict]}.values())
        skipped = self.run_source(every, session)
        weights = self.out_dir / WEIGHTS_FILE
        weights.parent.mkdir(parents=True, exist_ok=True)
        weights.write_text(json.dumps({"params": self.params, "class_map": self.class_map}), encoding="utf-8")
        trained = time.monotonic()
        counts = [
            self.write_boxes(items, name)
            for items, name in ((validation, VALIDATION_FILE), (train, SUPPORT_FILE), (predict, BOXES_FILE))
        ]
        return {
            "trained": not session.cancelled(),
            "boxes": sum(count["boxes"] for count in counts),
            "predicted": sum(count["images"] for count in counts),
            "skipped": skipped,
            "train_seconds": round(trained - started, 3),
            "predict_seconds": round(time.monotonic() - trained, 3),
        }

    def predict(self, session: Any) -> dict[str, Any]:
        """Run the source on ``inputs.predict`` and write its boxes.

        Args:
            session: the protocol session.

        Returns:
            ``{predicted, skipped, predict_seconds}``.
        """
        started = time.monotonic()
        items = list(self.inputs.get("predict") or [])
        skipped = self.run_source(items, session)
        counted = self.write_boxes(items, BOXES_FILE)
        return {
            "predicted": counted["images"],
            "skipped": skipped,
            "predict_seconds": round(time.monotonic() - started, 3),
        }

    def self_check(self, session: Any) -> dict[str, Any]:
        """Check the derivation on a synthetic map: the boxes, the scores and the determinism.

        Args:
            session: the protocol session.

        Returns:
            ``{ok, steps, checks}``.

        Raises:
            ValueError: if the boxes are not the expected ones or differ between two runs.
        """
        plane = np.array(SELF_CHECK_PLANE, dtype=np.float32)
        first = _derived.plane_boxes(plane, 0.5, 0.0, "none")
        second = _derived.plane_boxes(plane, 0.5, 0.0, "none")
        expected = [([0.0, 0.0, 0.5, 0.5], 0.9), ([0.75, 0.25, 0.25, 0.5], 0.8)]
        if first != second or first != expected:
            raise ValueError("derived boxes failed their check")
        session.progress("self_check", 1, 1)
        return {"ok": True, "steps": 1, "checks": ["shape", "range", "determinism"]}

    def run_source(self, items: list[dict[str, Any]], session: Any) -> list[str]:
        """Predict images with the region family into ``source/regions``.

        Args:
            items: ``[{id, path}]``.
            session: the protocol session.

        Returns:
            The ids of the images the source could not read.
        """
        spec = dict(self.inputs["source"])
        if self.anomaly is None:
            spec["inputs"] = {**spec.get("inputs", {}), "predict": items}
        else:
            images = [{"id": item["id"], "path": item["path"], "group": item["id"]} for item in items]
            spec["inputs"] = {**spec.get("inputs", {}), "images": images}
        spec["out_dir"] = str(self.out_dir / SOURCE_FOLDER)
        result = load_source(spec).predict(session)
        return [str(name) for name in result.get("skipped") or []]

    def write_boxes(self, items: list[dict[str, Any]], name: str) -> dict[str, int]:
        """Write one ``boxes.jsonl`` file from the maps of the images that have one.

        Args:
            items: ``[{id, path}]`` of the images of the file.
            name: the file name in the output folder.

        Returns:
            ``{images, boxes}``: the lines and the boxes written.
        """
        self.out_dir.mkdir(parents=True, exist_ok=True)
        images = boxes = 0
        with (self.out_dir / name).open("w", encoding="utf-8") as out:
            for item in items:
                path = self.map_path(str(item["id"]))
                if not path.is_file():
                    continue
                found = self.anomaly_boxes(path) if self.anomaly is not None else self.image_boxes(path)
                out.write(json.dumps({"image_id": item["id"], "boxes": found}) + "\n")
                images += 1
                boxes += len(found)
        return {"images": images, "boxes": boxes}

    def map_path(self, image_id: str) -> Path:
        """Give where the source wrote the map of an image.

        Args:
            image_id: the image.

        Returns:
            The ``.npz`` of a region source or the ``.npy`` of an anomaly source.
        """
        if self.anomaly is not None:
            return self.out_dir / SOURCE_FOLDER / ANOMALY_FOLDER / f"{image_id}.npy"
        return self.out_dir / SOURCE_FOLDER / REGIONS / f"{image_id}.npz"

    def anomaly_boxes(self, path: Path) -> list[dict[str, Any]]:
        """Give the boxes of one image from its anomaly map.

        Args:
            path: the ``.npy`` file of the source.

        Returns:
            ``[{class, bbox, score}]`` for every blob of the map above the region threshold, for each class of
            the boxes paired with ``abnormal``.
        """
        scale = self.anomaly or {}
        plane = _derived.anomaly_plane(
            np.load(str(path)).astype(np.float32), float(scale["median"]), float(scale["threshold"])
        )
        blobs = _derived.plane_boxes(plane, self.threshold, self.min_area, self.morphology, self.relative)
        return [
            {"class": target, "bbox": bbox, "score": score}
            for target, source in self.class_map.items()
            if target in self.classes and source == ABNORMAL
            for bbox, score in blobs
        ]

    def image_boxes(self, path: Path) -> list[dict[str, Any]]:
        """Give the boxes of one image from its region file.

        Args:
            path: the ``.npz`` file of the source.

        Returns:
            ``[{class, bbox, score}]`` for every blob of every mapped class.
        """
        with np.load(str(path), allow_pickle=False) as stored:
            names = [str(name) for name in stored["classes"]]
            probs = stored["probs"].astype(np.float32)
        found: list[dict[str, Any]] = []
        for target, source in self.class_map.items():
            if target not in self.classes or source not in names:
                continue
            for bbox, score in _derived.plane_boxes(
                probs[names.index(source)], self.threshold, self.min_area, self.morphology
            ):
                found.append({"class": target, "bbox": bbox, "score": score})
        return found
