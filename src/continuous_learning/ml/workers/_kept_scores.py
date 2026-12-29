"""The ``predict`` of the anomaly workers that score each image alone, each answer kept as soon as it is made.

Standard library and NumPy only; a worker imports it as a neighbour (``import _kept_scores``).

The images are scored batch by batch, and each one keeps its score and embedding in ``out/scored/<id>.npz``
(``_common.save_npz``) and its patch map in ``out/anomaly/<id>.npy`` as soon as it is scored. A job that
resumes after a restart or a pause does not score them again when the bank, the version and the settings are
the same (``predict_stamp``, ``_common.kept_outputs``); it counts them as done and kept. ``image_scores.npy``,
``vectors.npy`` and ``ids.json`` are written at the end from the answers kept, in the order of the spec.
"""

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import _common
import numpy as np
from _common import PREDICT_PHASE, VECTORS_FILE

MAPS_DIR = "anomaly"  # the patch score map of each image
SCORED_DIR = "scored"  # the score and embedding of each image scored, kept for a job that resumes

# One answer: the image id, its patch map (float32), its image score and its global embedding (float32).
Answer = tuple[str, np.ndarray, float, np.ndarray]


def predict_stamp(spec: dict[str, Any]) -> str:
    """Name what the scores of a ``predict`` depend on: the version, the settings and the bank file.

    The images asked for are left out (each answer is of one image); the content of the bank counts, because a
    bank learned again scores differently.

    Args:
        spec: the content of ``spec.json``.

    Returns:
        A SHA-256 in hex.
    """
    inputs: dict[str, Any] = spec.get("inputs") or {}
    stamp = _common.inputs_stamp({**spec, "inputs": {k: v for k, v in inputs.items() if k != "images"}})
    digest = hashlib.sha256(stamp.encode("utf-8"))
    bank = inputs.get("bank")
    if bank and Path(str(bank)).is_file():
        digest.update(Path(str(bank)).read_bytes())
    return digest.hexdigest()


def score_kept(
    session: Any,
    out_dir: Path,
    images: list[dict[str, Any]],
    stamp: str,
    batch_size: int,
    width: int,
    answer: Callable[[list[dict[str, Any]]], list[Answer]],
) -> dict[str, Any]:
    """Score the images batch by batch, keeping each answer as soon as it is made.

    Args:
        session: the protocol session.
        out_dir: the output folder of the job.
        images: ``[{id, path}]``, the images of the spec.
        stamp: what the scores depend on (``predict_stamp``).
        batch_size: the images answered at once.
        width: the width of the global embedding (the shape of an empty ``vectors.npy``).
        answer: scores a batch of images; an unreadable image has no answer.

    Returns:
        ``{scored, skipped, total, seconds, images_per_second}``; the speed counts this attempt.
    """
    started = time.perf_counter()
    ids = [str(image["id"]) for image in images]
    scored = out_dir / SCORED_DIR
    kept = _common.kept_outputs(scored, ids, stamp)
    maps = out_dir / MAPS_DIR
    maps.mkdir(parents=True, exist_ok=True)
    left = [image for image in images if str(image["id"]) not in kept]
    done, total, new = len(kept), len(images), 0
    session.progress(PREDICT_PHASE, done, total, kept=len(kept))
    for start in range(0, len(left), max(1, batch_size)):
        if session.cancelled():
            break
        batch = left[start : start + max(1, batch_size)]
        for image_id, heat, value, vector in answer(batch):
            np.save(maps / f"{image_id}.npy", heat.astype(np.float16))  # whole before its answer
            _common.save_npz(
                scored / f"{image_id}.npz", score=np.float32(value), vector=vector.astype(np.float16)
            )
            new += 1
        done += len(batch)
        session.progress(PREDICT_PHASE, done, total, kept=len(kept))
    answered = [image_id for image_id in ids if (scored / f"{image_id}.npz").is_file()]
    write_results(out_dir, answered, width)
    seconds = time.perf_counter() - started
    found = set(answered)
    return {
        "scored": len(answered),
        "skipped": [image_id for image_id in ids if image_id not in found],
        "total": total,
        "seconds": round(seconds, 3),
        "images_per_second": round(new / seconds, 3) if seconds > 0 and new else 0.0,
    }


def write_results(out_dir: Path, answered: list[str], width: int) -> None:
    """Write ``image_scores.npy``, ``vectors.npy`` and ``ids.json`` from the answers kept.

    Args:
        out_dir: the output folder of the job.
        answered: the ids with an answer, in the order of the spec.
        width: the width of the global embedding.
    """
    values: list[float] = []
    vectors: list[np.ndarray] = []
    for image_id in answered:
        with np.load(out_dir / SCORED_DIR / f"{image_id}.npz") as stored:
            values.append(float(stored["score"]))
            vectors.append(stored["vector"])
    stacked = np.stack(vectors) if vectors else np.zeros((0, width))
    np.save(out_dir / "image_scores.npy", np.asarray(values, dtype=np.float32))
    np.save(out_dir / VECTORS_FILE, np.asarray(stacked, dtype=np.float16))
    (out_dir / "ids.json").write_text(json.dumps(answered), encoding="utf-8")
