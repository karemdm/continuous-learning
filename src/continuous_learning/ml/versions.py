"""Model versions of a project: which one is current, what each one answered, and the log of the trainings.

Files, inside the project folder::

    models/current.json           {"format_version": 1, "types": {"classification": 3}}
    models/m<N>/answers.json      {"format_version": 1, "answers": {"<image id>": {class, score, level, ...}}}
    models/m<N>/looked.json       {"format_version": 1, "errors": "<when the reference was first looked at>"}
    models/runs/<job id>.json     one training: family, variant, params, state and the history per epoch

**Current version.** One per annotation type, chosen by a person (``set_current``), never automatically: only
the current version writes suggestions. While no version was ever made current, the memory family keeps its
live loop (every learning writes its suggestions), as before versions could be chosen.

**Answers.** Every version keeps what it answered for every image it saw when it was made (the images nobody
labelled, the reference images among them): making a version current writes its answers as suggestions at
once, and two versions are compared on the reference images they both answered (``ml/compare.py``).

**Runs.** Every learning of a type writes its log from the start (``RunLog``): a learning from examples
(``kind`` ``memory``) and a training (``finetune``, one line of metrics per epoch, so a screen can follow
the curve). The log stays after the job (``done``, ``cancelled`` or ``failed`` with the code of the error)
with the number of the version it made. ``seq`` numbers the runs of a type from 1 in the order they started
and is never reused, so "Run 14" keeps its name; ``origin`` says where it came from (``train``) and ``step``
the step running.
"""

import re
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import DamagedFile
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.core.workspace import now_iso
from continuous_learning.ml.models import card_path, models_dir, numbers, read_card, version_dir

FORMAT_VERSION = 1
CURRENT_FILE = "current.json"
ANSWERS_FILE = "answers.json"
LOOKED_FILE = "looked.json"
RUNS_FOLDER = "runs"
JOB_PATTERN = re.compile(r"^j\d+$")
MEMORY_RUN = "memory"  # the kinds of a run
FINETUNE_RUN = "finetune"
TRAIN_ORIGIN = "train"  # a run started by a learning of this app
RUNNING = "running"  # the states of a run
DONE = "done"
CANCELLED = "cancelled"
FAILED = "failed"


def current_path(project_dir: Path) -> Path:
    """Give the file of the current versions.

    Args:
        project_dir: the project folder.

    Returns:
        ``<project>/models/current.json``.
    """
    return models_dir(project_dir) / CURRENT_FILE


def read_current(project_dir: Path, annotation_type: str) -> int | None:
    """Give the current version of an annotation type.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        Its number, or None when no version was made current.

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = current_path(project_dir)
    if not path.is_file():
        return None
    value = read_json(path, FORMAT_VERSION).get("types", {}).get(annotation_type)
    if value is not None and (not isinstance(value, int) or isinstance(value, bool)):
        raise DamagedFile(path)
    return value


def write_current(project_dir: Path, annotation_type: str, number: int) -> None:
    """Make a version the current one of its annotation type (call it under the lock of the project).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        number: the version.
    """
    path = current_path(project_dir)
    types = dict(read_json(path, FORMAT_VERSION).get("types", {})) if path.is_file() else {}
    types[annotation_type] = number
    write_json(path, {"format_version": FORMAT_VERSION, "types": types})


def writes_suggestions(project_dir: Path, annotation_type: str, number: int) -> bool:
    """Tell whether a version may write suggestions now.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        number: the version.

    Returns:
        True when it is the current version, or when no version was ever made current (the live loop).
    """
    current = read_current(project_dir, annotation_type)
    return current is None or current == number


def suggesting_version(project_dir: Path, annotation_type: str) -> int | None:
    """Give the version the suggestions of a type come from: the current one, else the newest (the live loop).

    A version made after a pinned current one changes nothing here: its suggestions are not written.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The number, or None while the type has no version.

    Raises:
        DamagedFile: if the file of the current versions cannot be read.
    """
    current = read_current(project_dir, annotation_type)
    if current is not None:
        return current
    for number in sorted(numbers(project_dir), reverse=True):
        if not card_path(project_dir, number).is_file():
            continue
        try:
            card = read_card(project_dir, number)
        except DamagedFile:
            continue
        if card.get("type") == annotation_type:
            return number
    return None


def write_answers(project_dir: Path, number: int, answers: dict[str, JsonObject]) -> None:
    """Keep what a version answered for each image.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        answers: image id to the answer (the shape of a suggestion: ``class``, ``score``, ``level``...).
    """
    write_json(
        version_dir(project_dir, number) / ANSWERS_FILE,
        {"format_version": FORMAT_VERSION, "answers": answers},
    )


def read_answers(project_dir: Path, number: int) -> dict[str, JsonObject] | None:
    """Read what a version answered.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        Image id to answer, or None for a version made before the answers were kept.

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = version_dir(project_dir, number) / ANSWERS_FILE
    if not path.is_file():
        return None
    answers = read_json(path, FORMAT_VERSION).get("answers")
    if not isinstance(answers, dict):
        raise DamagedFile(path)
    return answers


def record_reference_look(project_dir: Path, number: int) -> str:
    """Record, once per version, that a person looked at its errors on the reference boxes.

    Looking does not change a label nor the ``seen_at`` of a reference (the image stays in the evaluation);
    the record is the trace the leakage rules ask for (docs/models/evaluation.md section 4).

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).

    Returns:
        When the reference was first looked at for this version (ISO 8601 UTC).
    """
    path = version_dir(project_dir, number) / LOOKED_FILE
    if path.is_file():
        return str(read_json(path, FORMAT_VERSION).get("errors", ""))
    when = now_iso()
    write_json(path, {"format_version": FORMAT_VERSION, "errors": when})
    return when


def run_path(project_dir: Path, job_id: str) -> Path:
    """Give the log file of a training.

    Args:
        project_dir: the project folder.
        job_id: the job.

    Returns:
        ``<project>/models/runs/<job id>.json``.
    """
    return models_dir(project_dir) / RUNS_FOLDER / f"{job_id}.json"


def write_run(project_dir: Path, job_id: str, run: JsonObject) -> None:
    """Write (or rewrite) the log of a training.

    Args:
        project_dir: the project folder.
        job_id: the job.
        run: the log (``format_version`` is filled in).
    """
    write_json(run_path(project_dir, job_id), {**run, "format_version": FORMAT_VERSION, "job": job_id})


def next_seq(project_dir: Path, annotation_type: str) -> int:
    """Give the number the next run of a type takes: one more than the highest so far (never reused).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The number, 1 for the first run.
    """
    seqs = [
        int(run["seq"]) for run in list_runs(project_dir, annotation_type) if isinstance(run.get("seq"), int)
    ]
    return max(seqs, default=0) + 1


class RunLog:
    """The log of one learning, written from its start and rewritten at every change.

    Args:
        project_dir: the project folder.
        job_id: the job.
        run: the log so far (``seq`` is filled in when it is missing).
    """

    def __init__(self, project_dir: Path, job_id: str, run: JsonObject) -> None:
        self.project_dir = project_dir
        self.job_id = job_id
        self.run = run
        self.history: list[JsonObject] = []
        if "seq" not in self.run and isinstance(run.get("type"), str):
            self.run["seq"] = next_seq(project_dir, str(run["type"]))
        self.run.setdefault("origin", TRAIN_ORIGIN)

    def write(self, **changes: Any) -> None:
        """Rewrite the run log with the history and some changes.

        Args:
            **changes: fields to set (``state``, ``step``, ``model``, ``finished``, ``error``...).
        """
        self.run.update(changes)
        write_run(self.project_dir, self.job_id, {**self.run, "history": list(self.history)})


def list_runs(project_dir: Path, annotation_type: str | None = None) -> list[JsonObject]:
    """Read the logs of the trainings of a project, newest first; a damaged log is left out.

    Args:
        project_dir: the project folder.
        annotation_type: only the trainings of this annotation type, when given.

    Returns:
        The logs.
    """
    folder = models_dir(project_dir) / RUNS_FOLDER
    if not folder.is_dir():
        return []
    found: list[tuple[int, JsonObject]] = []
    for path in folder.glob("*.json"):
        if not JOB_PATTERN.match(path.stem):
            continue
        try:
            run = read_json(path, FORMAT_VERSION)
        except DamagedFile:
            continue
        if annotation_type is None or run.get("type") == annotation_type:
            found.append((int(path.stem[1:]), run))
    return [run for _, run in sorted(found, key=lambda item: -item[0])]
