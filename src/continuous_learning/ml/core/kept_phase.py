"""Keep the answer of a worker operation that ended, so a job that resumes does not run it again.

A job made of several operations in one run folder (the examples are learned with ``fit``, then the images
are answered with ``predict``) that stops in a later one used to start the first one again. When an operation
of ``KEPT_OPS`` ends without a cancel, ``keep`` writes ``<out_dir>/phases/<op>.json`` in the run folder: its
result, the last progress it reported and the stamp of its spec (``answer_stamp``: the examples, the version,
the settings and every image the operation was asked about, since a ``fit`` may answer some of them too).
The next attempt of the same operation (``kept``) gives that result back without starting a worker when the
stamp is the same, and reports the phase as done with all of it kept; the files the operation wrote in
``out_dir`` are still there, since the run folder of a job that resumes is kept (``ml/core/resume.py``).
"""

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from continuous_learning.core.job import UNIT_ITEMS
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.core.protocol import PROGRESS, Message

KEPT_OPS = frozenset({"fit"})  # the operations whose answer stands for the work done
PHASES = "phases"  # the folder of the kept answers, in the output folder of the operation
PART = ".part"  # the suffix of a file being written, as in the workers
# What the answer depends on besides the inputs: the same keys as ``_common.STAMPED`` of the workers, which
# the app does not import (it needs NumPy); ``tests/.../test_kept_phase.py`` keeps them equal.
STAMPED = ("op", "family", "family_version", "variant", "seed", "params", "component")
DATASETS = ("dataset", "validation_dataset")  # inputs that point to a dataset view: its content counts too


@dataclass
class LastProgress:
    """Pass every line of a worker on and remember the last progress it reported.

    Attributes:
        forward: the listener the lines go to as well, or None.
        last: the ``phase``, ``total`` and ``unit`` of the last ``progress`` line (empty before one).
    """

    forward: Any = None
    last: dict[str, Any] = field(default_factory=dict)

    def __call__(self, message: Message) -> None:
        """Remember a progress line and pass the line on.

        Args:
            message: a valid line of the worker.
        """
        if message.type == PROGRESS:
            fields = message.fields
            self.last = {"phase": fields["phase"], "total": fields["total"], "unit": fields.get("unit")}
        if self.forward is not None:
            self.forward(message)


def answer_stamp(spec: JsonObject) -> str:
    """Name what the answer of an operation depends on.

    Its family, version and settings, all of its inputs and the content of the dataset views they point to
    (the examples).

    Args:
        spec: the spec of the operation.

    Returns:
        A SHA-256 in hex.
    """
    inputs = spec.get("inputs") or {}
    named = {key: spec.get(key) for key in STAMPED} | {"inputs": inputs}
    digest = hashlib.sha256(json.dumps(named, sort_keys=True, default=str).encode("utf-8"))
    for name in DATASETS:
        path = inputs.get(name)
        if isinstance(path, str) and os.path.isfile(path):
            digest.update(Path(path).read_bytes())
    return digest.hexdigest()


def kept_path(run_dir: Path, spec: JsonObject) -> Path | None:
    """Name the file that keeps the answer of the operation of a spec.

    Args:
        run_dir: the run folder.
        spec: the spec of the operation.

    Returns:
        The file, or None when the operation is not kept.
    """
    op = str(spec.get("op", ""))
    if op not in KEPT_OPS:
        return None
    return run_dir / str(spec.get("out_dir") or "out") / PHASES / f"{op}.json"


def kept(path: Path, spec: JsonObject) -> JsonObject | None:
    """Read the answer an earlier attempt kept for the same examples, version and settings.

    Args:
        path: the file (``kept_path``).
        spec: the spec of the operation now.

    Returns:
        ``result`` and ``progress`` (the last progress of that attempt, maybe empty), or None when there is
        no answer, it cannot be read or it was written for other inputs.
    """
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or saved.get("stamp") != answer_stamp(spec):
        return None
    if not isinstance(saved.get("result"), dict):
        return None
    progress = saved.get("progress")
    return {"result": saved["result"], "progress": progress if isinstance(progress, dict) else {}}


def keep(path: Path, spec: JsonObject, result: JsonObject, progress: dict[str, Any]) -> None:
    """Write the answer of an operation that ended without a cancel, whole or not at all.

    Args:
        path: the file (``kept_path``).
        spec: the spec of the operation.
        result: its result.
        progress: its last progress (``LastProgress.last``).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + PART)
    saved = {"stamp": answer_stamp(spec), "result": result, "progress": progress}
    temp.write_text(json.dumps(saved, sort_keys=True, default=str), encoding="utf-8")
    os.replace(temp, path)


def report_kept(context: Any, progress: dict[str, Any]) -> None:
    """Report the phase of a kept answer as done, all of it kept, so Activity says it was not run again.

    Args:
        context: the job context (``progress``).
        progress: the last progress of the attempt that wrote the answer (maybe empty: nothing is reported).
    """
    total = progress.get("total")
    if isinstance(total, int) and total > 0 and isinstance(progress.get("phase"), str):
        unit = progress.get("unit") or UNIT_ITEMS
        context.progress(total, total, unit, progress["phase"], kept=total)
