"""The ``fit`` of the anomaly workers that score each Normal image leaving out its group, kept as it goes.

Standard library and NumPy only; a worker imports it as a neighbour (``import _kept_fit``).

A ``fit`` writes its bank to ``out/bank.npz`` and then scores each Normal image against the bank of the other
near-duplicate groups (``LOO_PHASE``). Both are kept for a job that resumes after a restart or a pause:

- ``save_bank`` writes the bank whole (``_common.save_npz``) with ``bank.npz.stamp`` beside it, which names
  the inputs of the ``fit`` (``_common.inputs_stamp``: the version, the settings and the Normal images with
  their groups); ``kept_bank`` gives it back when the stamp and the images read are the same, so it is not
  built again;
- ``leave_one_group_out`` keeps the score of each Normal image in ``out/normal_scored/<id>.npz`` as soon as
  its group is scored (``_common.kept_outputs``) and skips the groups whose images all have one.

The features of the Normal images are read again: the groups left are scored from them.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import _common
import numpy as np
from _common import BANK_FILE, LOO_PHASE

SCORED_DIR = "normal_scored"  # the leave-one-out score of each Normal image, kept for a job that resumes


def kept_bank(out_dir: Path, stamp: str, ids: list[str]) -> dict[str, np.ndarray] | None:
    """Give the bank an earlier attempt of the same ``fit`` wrote, when there is one.

    Args:
        out_dir: the output folder of the job.
        stamp: the stamp of the inputs of this attempt (``_common.inputs_stamp``).
        ids: the Normal images read by this attempt, in order.

    Returns:
        The arrays of ``bank.npz`` by name, or None when it is missing, cut, or of other inputs or images.
    """
    path = out_dir / BANK_FILE
    marker = _common.folder_stamp(path)
    if not marker.is_file() or marker.read_text(encoding="utf-8").strip() != stamp:
        return None
    if not _common.readable_npz(path):
        return None
    with np.load(path, allow_pickle=False) as stored:
        arrays = {name: stored[name] for name in stored.files}
    return arrays if "ids" in arrays and arrays["ids"].tolist() == ids else None


def save_bank(out_dir: Path, stamp: str, **arrays: Any) -> None:
    """Write the bank whole, then the stamp of the inputs it was made from beside it.

    Args:
        out_dir: the output folder of the job.
        stamp: the stamp of the inputs of this attempt.
        **arrays: the arrays of ``bank.npz``, by name.
    """
    path = out_dir / BANK_FILE
    marker = _common.folder_stamp(path)
    marker.unlink(missing_ok=True)
    _common.save_npz(path, **arrays)
    marker.write_text(stamp, encoding="utf-8")


def leave_one_group_out(
    session: Any,
    out_dir: Path,
    stamp: str,
    ids: list[str],
    groups: list[str],
    score_group: Callable[[list[int]], list[float]],
) -> np.ndarray:
    """Score every Normal image leaving out its group, group by group, keeping each score as it is made.

    Args:
        session: the protocol session.
        out_dir: the output folder of the job.
        stamp: the stamp of the inputs of this attempt.
        ids: the Normal images read, in order.
        groups: the near-duplicate group of each.
        score_group: gives the scores of the images at some indices, all of one group, in the same order.

    Returns:
        float32 ``(n,)``, empty when every Normal image is in one group (nothing to compare with).
    """
    if len(set(groups)) < 2:
        return np.zeros(0, dtype=np.float32)
    folder = out_dir / SCORED_DIR
    kept_ids = _common.kept_outputs(folder, ids, stamp)
    members_of: dict[str, list[int]] = {}
    for index, group in enumerate(groups):
        members_of.setdefault(group, []).append(index)
    scores = np.zeros(len(ids), dtype=np.float32)
    left: list[list[int]] = []
    for members in members_of.values():
        if all(ids[index] in kept_ids for index in members):
            for index in members:
                with np.load(folder / f"{ids[index]}.npz") as stored:
                    scores[index] = float(stored["score"])
        else:
            left.append(members)
    kept = done = len(ids) - sum(len(members) for members in left)
    session.progress(LOO_PHASE, done, len(ids), kept=kept)
    for members in left:
        if session.cancelled():
            break
        for index, value in zip(members, score_group(members), strict=True):
            scores[index] = value
            _common.save_npz(folder / f"{ids[index]}.npz", score=np.float32(value))
        done += len(members)
        session.progress(LOO_PHASE, done, len(ids), kept=kept)
    return scores
