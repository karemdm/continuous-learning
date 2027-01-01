"""Helpers the workers share: JSON lines, unit rows, the support images the levels count, one file per image.

Standard library and NumPy only. A worker imports it as a neighbour (``import _common``), the same way it
imports ``_protocol``, because workers run as scripts in the ML Python.

**One file per image.** A worker that writes ``<image id>.npz`` per image writes it whole or not at all
(``save_npz``: a ``.part`` file renamed into place), and before a folder it calls ``kept_outputs``: a job
that resumes after a restart finds the files of the images an earlier attempt finished and does not predict
them again (it still counts them in its progress), so a file cut by a crash is never taken as done. A
worker that writes one ``boxes.jsonl`` line per image calls ``kept_lines`` the same way; the file next to it
names the examples, version and settings the lines came from (``inputs_stamp``), so lines of other ones are
never kept.

**Warm start.** A fine-tuning starts from an earlier version (``warm_start_weights``) only when its
``weights/model.json`` reads and names the classes of the job; otherwise it warns and starts from the
pretrained weights.
"""

import hashlib
import json
import os
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

PART = ".part"  # the suffix of a file being written; it gets its name when it is whole
STAMP = ".stamp"  # the suffix of the file that names what a file of lines was written for (``kept_lines``)
STAMPED = ("op", "family", "family_version", "variant", "seed", "params", "component")  # in ``inputs_stamp``
UNSTAMPED = ("predict", "validation")  # the images asked for: each line is of one image

# The files and phases of the anomaly workers (``ano-*``): the server reads the same names in
# ``ml/anomaly/scores.py`` (a worker cannot import it, so ``tests/.../test__common.py`` keeps them equal).
FIT_PHASE = "bank"
LOO_PHASE = "normal_scores"
PREDICT_PHASE = "score"
BANK_FILE = "bank.npz"
VECTORS_FILE = "vectors.npy"  # ``predict``: the global embedding of each image, in the order of ``ids.json``
NORMAL_VECTORS_FILE = (
    "normal_vectors.npy"  # ``fit``: the same for the Normal images, in the order of the bank ids
)

# The ONNX export of the workers that train or wrap a network.
ONNX_OPSET = 17
ONNX_TOLERANCE = 1e-3  # the largest difference between the network and the exported file that still passes


def read_lines(path: Path) -> list[dict[str, Any]]:
    """Read a JSON lines file.

    Args:
        path: the file.

    Returns:
        One object per non-empty line.
    """
    return [json.loads(text) for text in path.read_text(encoding="utf-8").splitlines() if text.strip()]


def counts_in_levels(line: dict[str, Any]) -> bool:
    """Tell whether the core can count the guesses on a support image when it calibrates the levels.

    A guess counts only where a wrong one would be seen: on an image marked complete, or for a class marked
    absent there. A family by example scores only these support images leaving each one out.

    Args:
        line: a line of the dataset view (``complete``, ``absent``).

    Returns:
        True when the image is marked complete or has a class marked absent.
    """
    return bool(line.get("complete")) or bool(line.get("absent"))


def normalise(vectors: np.ndarray, epsilon: float = 1e-12) -> np.ndarray:
    """Scale every row to length 1.

    Args:
        vectors: ``(n, dim)``.
        epsilon: the smallest norm a row is divided by.

    Returns:
        float32 rows of norm 1 (a zero row stays zero).
    """
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    result: np.ndarray = (vectors / np.maximum(norms, epsilon)).astype(np.float32)
    return result


def save_npz(path: Path, **arrays: Any) -> None:
    """Write an ``.npz`` file whole or not at all: into ``<name>.part``, then renamed into place.

    Args:
        path: the file.
        **arrays: the arrays, by name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + PART)
    with temp.open("wb") as handle:
        np.savez(handle, **arrays)
    os.replace(temp, path)


def readable_npz(path: Path) -> bool:
    """Tell whether an ``.npz`` file opens and names its arrays (a half written one does not).

    Args:
        path: the file.

    Returns:
        True when its list of arrays can be read and is not empty.
    """
    try:
        with np.load(path, allow_pickle=False) as stored:
            return bool(stored.files)
    except (OSError, ValueError, EOFError, zipfile.BadZipFile):
        return False


def folder_stamp(folder: Path) -> Path:
    """Give the file beside a folder of kept outputs that names the inputs they were made from.

    It sits beside the folder, not in it, so whoever reads the folder finds the outputs only.

    Args:
        folder: the folder of outputs.

    Returns:
        ``<folder>.stamp``.
    """
    return folder.with_name(folder.name + STAMP)


def kept_outputs(folder: Path, ids: Iterable[str], stamp: str) -> set[str]:
    """Prepare a folder of one ``<image id>.npz`` per image and give the images an earlier attempt finished.

    A whole file of an image asked for again is kept when the folder was written for the same inputs
    (its ``folder_stamp`` file, beside it, holds ``stamp``). A ``.part`` file, a file that cannot be
    read, a file of an image no longer asked for and every file of a folder written for other inputs are
    removed, so the folder ends with files of the images asked for only, all of the inputs of this attempt.

    Args:
        folder: the folder (created when missing).
        ids: the images the worker is asked to predict into it.
        stamp: the stamp of the inputs of this attempt (``inputs_stamp``).

    Returns:
        The ids whose file is kept: the worker counts them as done and does not predict them again.
    """
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder_stamp(folder)
    same = marker.is_file() and marker.read_text(encoding="utf-8").strip() == stamp
    wanted = set(ids) if same else set()
    kept: set[str] = set()
    for path in folder.iterdir():
        if not path.is_file():
            continue
        if path.suffix == ".npz" and path.stem in wanted and readable_npz(path):
            kept.add(path.stem)
        else:
            path.unlink(missing_ok=True)
    marker.write_text(stamp, encoding="utf-8")
    return kept


EPOCHS_EXTENDED = "epochs_extended"  # the warning of a training lengthened to its minimum of optimizer steps


def inputs_stamp(spec: dict[str, Any]) -> str:
    """Name what the outputs of an operation depend on, so a job that resumes keeps only outputs still true.

    The operation, the family, its variant, parameters and seed, the networks and the inputs count, with the
    content of the dataset views the inputs point to (the examples); the lists of images to predict do not,
    because each output is of one image and an image no longer asked for loses its output anyway.

    Args:
        spec: the content of ``spec.json``.

    Returns:
        A SHA-256 in hex; the same examples, version and settings give the same one.
    """
    inputs = {key: value for key, value in (spec.get("inputs") or {}).items() if key not in UNSTAMPED}
    named = {key: spec.get(key) for key in STAMPED} | {"inputs": inputs}
    digest = hashlib.sha256(json.dumps(named, sort_keys=True, default=str).encode("utf-8"))
    for name in ("dataset", "validation_dataset"):
        path = inputs.get(name)
        if isinstance(path, str) and os.path.isfile(path):
            digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def kept_lines(path: Path, ids: Iterable[str], stamp: str) -> set[str]:
    """Prepare a JSON lines file of one line per image and give the images an earlier attempt finished.

    The whole lines of the images asked for are kept when the file was written for the same ``stamp``
    (``inputs_stamp``); a line cut by a stop, a second line of an image, a line of an image no longer asked
    for, and every line written for other examples, another version or other settings are removed. The file
    is then opened for appending (``open(path, "a")``): its lines and the new ones make the whole answer.

    Args:
        path: the file (``boxes.jsonl``).
        ids: the images the worker is asked to predict into it.
        stamp: what the lines depend on now.

    Returns:
        The ids whose line is kept: the worker counts them as done and does not predict them again.
    """
    marker = path.with_name(path.name + STAMP)
    same = marker.is_file() and marker.read_text(encoding="utf-8") == stamp
    text = path.read_text(encoding="utf-8") if same and path.is_file() else ""
    wanted = set(ids)
    kept: dict[str, str] = {}
    for row in text.split("\n")[:-1]:  # the part after the last newline was cut
        try:
            image_id = str(json.loads(row)["image_id"])
        except (ValueError, TypeError, KeyError):
            continue
        if image_id in wanted:
            kept.setdefault(image_id, row)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + PART)
    temp.write_text("".join(row + "\n" for row in kept.values()), encoding="utf-8")
    os.replace(temp, path)
    marker.write_text(stamp, encoding="utf-8")
    return set(kept)


def tell_extended(session: Any, asked: int, epochs: int, min_steps: int) -> None:
    """Say, in the log and as a warning the run card shows, that a training runs more epochs than asked.

    A small project makes few optimiser steps per epoch, so a fine-tune runs the epochs that reach its minimum
    of steps; nothing is said when the epochs asked are enough.

    Args:
        session: the worker session (``log`` and ``warning``).
        asked: the epochs of the parameters.
        epochs: the epochs the training runs.
        min_steps: the optimiser steps it makes at least.
    """
    if epochs <= asked:
        return
    message = f"{asked} epochs asked, {epochs} run: at least {min_steps} optimiser steps"
    session.log(message)
    session.warning(EPOCHS_EXTENDED, message, {"asked": asked, "epochs": epochs, "steps": min_steps})


def improves(value: float, tie: float, best: tuple[float, float] | None) -> bool:
    """Tell whether an epoch beats the best so far: a higher measure, or the same with a higher tie-breaker.

    Args:
        value: the validation measure of the epoch (mAP50, mIoU...).
        tie: the continuous measure that decides a tie (higher is better).
        best: the measure and the tie-breaker of the best epoch so far, or None before the first.

    Returns:
        True when the epoch becomes the best one (the early stop counts from it).
    """
    if best is None:
        return True
    return value > best[0] or (value == best[0] and tie > best[1])


def best_of(
    best: tuple[float, int, Any] | None, history: list[dict[str, Any]], key: str, lower: bool = False
) -> tuple[float, float] | None:
    """Give what ``improves`` compares of the best epoch so far.

    Args:
        best: the measure, the epoch and the weights of the best epoch, or None before the first.
        history: the epochs so far, each with its tie-breaker under ``key`` (an epoch of an older run without
            one counts as the worst).
        key: the field of the history that holds the tie-breaker.
        lower: the tie-breaker is better when lower (a validation loss); it is then given negated, and the
            epoch passes its own negated to ``improves``.

    Returns:
        The measure and the tie-breaker of the best epoch, or None before the first.
    """
    if best is None:
        return None
    row = next((row for row in history if row.get("epoch") == best[1]), {})
    if key not in row:
        return best[0], float("-inf")
    value = float(row[key])
    return best[0], -value if lower else value


MODEL_JSON = "weights/model.json"  # a fine-tuned version: its classes, its input size and its weights file


def write_version(out_dir: Path, engine: Any, classes: list[str], **extra: Any) -> None:
    """Write the weights of a fine-tuned version and its ``weights/model.json`` (what a prediction reads).

    Args:
        out_dir: the output folder of the job.
        engine: the training engine; ``save(folder)`` writes the weights and returns their file name, and
            ``size`` is the input size.
        classes: the classes of the version, in order.
        **extra: more fields of the description (the tile of a semantic version).
    """
    target = out_dir / MODEL_JSON
    target.parent.mkdir(parents=True, exist_ok=True)
    file = engine.save(target.parent)
    description = {"classes": classes, "size": engine.size, **extra, "file": file}
    target.write_text(json.dumps(description, indent=2), encoding="utf-8")


def read_version(weights: Any) -> tuple[Path, dict[str, Any]]:
    """Read the ``model.json`` of a fine-tuned version.

    Args:
        weights: either file of the version (``inputs.weights`` or ``inputs.start_weights``).

    Returns:
        The folder of the version and its description.

    Raises:
        OSError: if the description cannot be read.
        ValueError: if it is not JSON.
    """
    folder = Path(str(weights)).parent
    return folder, json.loads((folder / Path(MODEL_JSON).name).read_text(encoding="utf-8"))


def load_version(weights: Any, engine: Any) -> tuple[list[str], dict[str, Any]]:
    """Load a fine-tuned version into the engine.

    Args:
        weights: either file of the version (``inputs.weights``).
        engine: the training engine; its ``size`` is set, and ``load(folder, classes, file)`` reads
            the weights.

    Returns:
        The classes of the version and its whole description.
    """
    folder, description = read_version(weights)
    classes = [str(name) for name in description["classes"]]
    engine.size = int(description["size"])
    engine.load(folder, classes, str(description["file"]))
    return classes, description


def warm_start_weights(given: Any, classes: list[str], session: Any) -> Path | None:
    """Find the weights of a warm start: the fine-tuned version named by ``inputs.start_weights``.

    Args:
        given: ``inputs.start_weights`` (either file of the version), or None when no warm start is asked.
        classes: the classes of the job; the version must have the same, in the same order.
        session: the worker session (a ``warm_start_skipped`` warning when the version does not fit).

    Returns:
        The weights file, or None to start from the pretrained weights.
    """
    if not given:
        return None
    try:
        folder, description = read_version(given)
    except (OSError, ValueError):
        message = f"cannot read the version to start from: {Path(str(given)).parent}"
        session.warning("warm_start_skipped", message, {"reason": "unreadable"})
        return None
    if [str(name) for name in description.get("classes") or []] != classes:
        message = "the version to start from has other classes; starting from the pretrained weights"
        session.warning("warm_start_skipped", message, {"reason": "classes"})
        return None
    return folder / str(description["file"])


def warn_unreadable(session: Any, image_id: Any, error: Exception | None = None) -> None:
    """Give the ``bad_image`` warning of an image that cannot be read (the job goes on without it).

    Args:
        session: the protocol session.
        image_id: the image.
        error: why it cannot be read, or None when there is nothing more to say.
    """
    message = f"cannot read {image_id}" if error is None else f"cannot read {image_id}: {error}"
    session.warning("bad_image", message, {"image": image_id})
