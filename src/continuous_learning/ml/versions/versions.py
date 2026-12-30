"""Model versions of a project: which one is current, what each one answered, and the log of the trainings.

Files, inside the project folder::

    models/current.json           {"format_version": 1, "types": {"classification": 3}}
    models/m<N>/answers.json      {"format_version": 1, "answers": {"<image id>": {class, score, level, ...}}}
    models/m<N>/looked.json       {"format_version": 1, "errors": "<when the reference was first looked at>"}
    models/m<N>/order.json        {"format_version": 1, "images": [["<image id>", "unsure"], ...]}
    models/runs/<job id>.json     one training: family, variant, params, state and the history per epoch

**Current version.** One per annotation type, chosen by a person (``set_current``), never automatically: only
the current version writes suggestions. While no version was ever made current, the memory family keeps its
live loop (every learning writes its suggestions), as before versions could be chosen.

**Answers.** Every version keeps what it answered for every image it saw when it was made (the images nobody
labelled, the reference images among them): making a version current writes its answers as suggestions at
once, and two versions are compared on the reference images they both answered (``ml/measure/compare.py``).

**Order.** A learning from examples also keeps the most useful order of the images it answered for
(``ml/embeddings/ranking.py``): image ids, most useful first, each with its reason (``unsure``, ``looks_new``,
``variety`` or null). The images kept to measure are never in it.

**Runs.** Every learning of a type writes its log from the start (``RunLog``): a learning from examples
(``kind`` ``memory``) and a training (``finetune``, one line of metrics per epoch, so a screen can follow
the curve). The log stays after the job (``done``, ``cancelled`` or ``failed`` with the code of the error)
with the number of the version it made. ``seq`` numbers the runs of a type from 1 in the order they started
and is never reused, so "Run 14" keeps its name; ``origin`` says where it came from (``train``) and ``step``
the step running.
"""

import re
from collections.abc import Collection, Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from continuous_learning.core.errors import AppError
from continuous_learning.core.errors_ml import ModelNotCurrent, NoVersionYet
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.job import CANCELLED, DONE, FAILED, INTERRUPTED, RUNNING
from continuous_learning.core.storage import (
    JsonObject,
    read_json,
    read_types,
    utc_now,
    write_json,
    write_type,
)
from continuous_learning.ml.versions.card_warnings import shown_warnings
from continuous_learning.ml.versions.models import (
    card_path,
    list_cards,
    models_dir,
    numbers,
    read_card,
    require_model_files,
    retired_types,
    version_dir,
)

FORMAT_VERSION = 1
CURRENT_FILE = "current.json"
ANSWERS_FILE = "answers.json"
LOOKED_FILE = "looked.json"
ORDER_FILE = "order.json"
RUNS_FOLDER = "runs"
JOB_PATTERN = re.compile(r"^(?:j|m)\d+$")  # a job, or m<N> for a version rebuilt without its job
MEMORY_RUN = "memory"  # the kinds of a run
FINETUNE_RUN = "finetune"
TRAIN_ORIGIN = "train"  # a run started by a learning of this app
REBUILT_ORIGIN = "rebuilt"  # a run rebuilt from the card of a version made before runs were kept
# the checking score an epoch of a training records: classification, regions, instance masks, boxes
EPOCH_SCORES = ("val_macro_f1", "val_miou", "val_ap50", "val_map50")
READING = "reading"  # the steps of a learning, written in its run log as ``step``
LEARNING = "learning"  # a learning from examples
FINDING = "finding"  # a training of boxes, polygons or masks
MEASURING = "measuring"
WRITING = "writing"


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
    value = read_types(path, FORMAT_VERSION).get(annotation_type)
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
    write_type(current_path(project_dir), FORMAT_VERSION, annotation_type, number)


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


def predicting_version(project_dir: Path, annotation_type: str, model: int | None) -> int:
    """Give the version that predicts: the one that writes suggestions (``suggesting_version``).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        model: the version asked; None takes the one that answers.

    Returns:
        The number of the version that predicts.

    Raises:
        NoVersionYet: if no version answers for the type.
        ModelNotCurrent: if ``model`` is not the current version, or, while none is current, not the newest.
        ModelFilesMissing: if the version misses a file of its model (an archive imported without them).
        DamagedFile: if the file of the current versions, or the card of the version, cannot be read.
    """
    answering = suggesting_version(project_dir, annotation_type)
    if answering is None:
        raise NoVersionYet(annotation_type)
    number = answering if model is None else model
    if number != answering:
        raise ModelNotCurrent(number, read_current(project_dir, annotation_type), answering)
    if card_path(project_dir, number).is_file():
        require_model_files(project_dir, read_card(project_dir, number))
    return number


def suggesting_version(project_dir: Path, annotation_type: str) -> int | None:
    """Give the version the suggestions of a type come from: the current one, else the newest (the live loop).

    A version made after a pinned current one changes nothing here: its suggestions are not written. In the
    live loop, deleting the newest version removes its suggestions (``ml/core/delete.py``), so while no
    newer version was made the suggestions come from none.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.

    Returns:
        The number, or None while the type has no version (or, in the live loop, while its newest version is
        older than one that was deleted).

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
            return number if number > retired_types(project_dir).get(annotation_type, 0) else None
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


def write_order(project_dir: Path, number: int, order: list[tuple[str, str | None]]) -> None:
    """Keep the most useful order of the images a version answered for.

    Args:
        project_dir: the project folder.
        number: the version (its folder exists).
        order: ``(image id, reason)``, most useful first.
    """
    write_json(
        version_dir(project_dir, number) / ORDER_FILE,
        {"format_version": FORMAT_VERSION, "images": [[image_id, reason] for image_id, reason in order]},
    )


def read_order(project_dir: Path, number: int) -> list[tuple[str, str | None]] | None:
    """Read the most useful order a version kept.

    Args:
        project_dir: the project folder.
        number: the version.

    Returns:
        ``(image id, reason)`` most useful first, or None for a version without one (a fine-tuned version, or
        one made before the order was kept).

    Raises:
        DamagedFile: if the file cannot be read.
    """
    path = version_dir(project_dir, number) / ORDER_FILE
    if not path.is_file():
        return None
    rows = read_json(path, FORMAT_VERSION).get("images")
    if not isinstance(rows, list) or not all(
        isinstance(row, list) and len(row) == 2 and isinstance(row[0], str) for row in rows
    ):
        raise DamagedFile(path)
    return [(str(row[0]), None if row[1] is None else str(row[1])) for row in rows]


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
    when = utc_now()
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


def earlier_run(project_dir: Path, job_id: str) -> JsonObject | None:
    """Read the log a job wrote before the app stopped (a job that resumes after a restart).

    Args:
        project_dir: the project folder.
        job_id: the job.

    Returns:
        The log, or None when there is none or it cannot be read.
    """
    path = run_path(project_dir, job_id)
    if not path.is_file():
        return None
    try:
        return read_json(path, FORMAT_VERSION)
    except AppError:
        return None


class RunLog:
    """The log of one learning, written from its start and rewritten at every change.

    A job that resumes after a restart keeps its ``seq``, the time its first attempt started, the history of
    the epochs it had logged and how many it runs (a training that starts its epochs again replaces them, see
    ``EpochLog``).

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
            earlier = earlier_run(project_dir, job_id) or {}
            seq = earlier.get("seq")
            self.run["seq"] = seq if isinstance(seq, int) else next_seq(project_dir, str(run["type"]))
            if isinstance(earlier.get("started"), str):
                self.run["started"] = earlier["started"]
            self.history = [row for row in earlier.get("history") or [] if isinstance(row, dict)]
            if isinstance(earlier.get("epochs"), int):
                self.run.setdefault("epochs", earlier["epochs"])
        self.run.setdefault("origin", TRAIN_ORIGIN)

    def write(self, **changes: Any) -> None:
        """Rewrite the run log with the history and some changes.

        Args:
            **changes: fields to set (``state``, ``step``, ``model``, ``finished``, ``error``...).
        """
        self.run.update(changes)
        write_run(self.project_dir, self.job_id, {**self.run, "history": list(self.history)})


def list_runs(project_dir: Path, annotation_type: str | None = None) -> list[JsonObject]:
    """Read the logs of the learnings of a project, newest first; a damaged log is left out.

    Args:
        project_dir: the project folder.
        annotation_type: only the learnings of this annotation type, when given.

    Returns:
        The logs, by ``seq`` (then by job number for a log written before ``seq`` existed), highest first.
    """
    folder = models_dir(project_dir) / RUNS_FOLDER
    if not folder.is_dir():
        return []
    found: list[tuple[int, int, JsonObject]] = []
    for path in folder.glob("*.json"):
        if not JOB_PATTERN.match(path.stem):
            continue
        try:
            run = read_json(path, FORMAT_VERSION)
        except DamagedFile:
            continue
        if annotation_type is None or run.get("type") == annotation_type:
            seq = run.get("seq")
            found.append((seq if isinstance(seq, int) else 0, int(path.stem[1:]), run))
    return [run for _, _, run in sorted(found, key=lambda item: (-item[0], -item[1]))]


def started_before(created: str, seconds: float) -> str:
    """Give the time a learning started from when its version was made and how long it took.

    Args:
        created: when the version was made (ISO 8601).
        seconds: how long the learning took.

    Returns:
        The start, ISO 8601, or ``created`` when it cannot be read.
    """
    try:
        return (datetime.fromisoformat(created) - timedelta(seconds=seconds)).isoformat(timespec="seconds")
    except ValueError:
        return created


def section(card: JsonObject, key: str) -> JsonObject:
    """Give a part of a card that is an object, or an empty one.

    Args:
        card: the card.
        key: the part.

    Returns:
        The part, or ``{}`` when it is missing or not an object.
    """
    found = card.get(key)
    return found if isinstance(found, dict) else {}


def rebuilt_run(card: JsonObject) -> JsonObject:
    """Give the run of a version made before runs were kept, from its card alone (no image is read).

    Args:
        card: the card of the version.

    Returns:
        A ``done`` run with origin ``rebuilt``; the start is the creation minus the time it took.
    """
    timing = section(card, "timing")
    seconds = float(card.get("seconds") or timing.get("seconds") or 0.0)
    created = str(card.get("created") or "")
    extractor = section(card, "extractor")
    support = section(card, "support")
    counts = section(card, "counts")
    size: JsonObject = {"images": int(support.get("n") or 0)}
    if "instances" in counts and card.get("type") != "classification":
        size["boxes"] = int(counts["instances"])
    env = section(card, "env")
    return {
        "type": card.get("type"),
        "kind": FINETUNE_RUN if card.get("approach") == FINETUNE_RUN else MEMORY_RUN,
        "family": card.get("family"),
        "variant": card.get("variant") or extractor.get("variant"),
        "device": env.get("device") or extractor.get("device") or "",
        "params": section(card, "params"),
        "state": DONE,
        "started": started_before(created, seconds),
        "finished": created,
        "support": size,
        "model": card.get("number"),
        "origin": REBUILT_ORIGIN,
    }


def rebuild_runs(project_dir: Path, annotation_type: str, active: Collection[str] = ()) -> int:
    """Give every version of a type made before runs were kept its run, and every old log its number.

    Idempotent: a card whose job already has a log (or whose ``m<N>`` log exists) is skipped. Logs written
    before ``seq`` existed get one in the order of their job; the rebuilt runs follow in the order the
    versions were made. A learning that was cancelled or failed before runs were kept left nothing and is not
    invented. A version whose job still runs is never rebuilt: its own log is about to be read again, and a
    learning of today must not read as "rebuilt".
    The caller holds the project lock.

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        active: the ids of the jobs queued or running now.

    Returns:
        How many logs were written.
    """
    runs = list_runs(project_dir, annotation_type)
    written = 0
    seq = max((int(run["seq"]) for run in runs if isinstance(run.get("seq"), int)), default=0)
    for run in sorted(runs, key=lambda item: int(str(item.get("job", "j0"))[1:] or 0)):
        if not isinstance(run.get("seq"), int):
            seq += 1
            job = str(run["job"])
            write_run(
                project_dir,
                job,
                {**run, "seq": seq, "kind": run.get("kind", FINETUNE_RUN), "origin": TRAIN_ORIGIN},
            )
            written += 1
    known = {str(run.get("job")) for run in runs}
    for card in sorted(
        list_cards(project_dir, annotation_type), key=lambda item: str(item.get("created", ""))
    ):
        job = str(card.get("job") or f"m{card['number']}")
        if job in known or job in active or not JOB_PATTERN.match(job):
            continue
        seq += 1
        write_run(project_dir, job, {**rebuilt_run(card), "seq": seq, "history": []})
        written += 1
    return written


def reconcile_runs(
    project_dir: Path,
    annotation_type: str,
    active: Collection[str],
    finished: str,
    ends: Mapping[str, str] | None = None,
) -> int:
    """Mark as failed the runs still ``running`` whose job is no longer running (the app closed meanwhile).

    The caller holds the project lock, or no job runs yet (the start of the app).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        active: the ids of the jobs queued or running now (a job that resumes after a restart is queued).
        finished: the time written as the end of a run whose job is not in ``ends``.
        ends: job id to the time its job ended (an interrupted job: the last time it was written).

    Returns:
        How many runs were rewritten.
    """
    stale = [
        run
        for run in list_runs(project_dir, annotation_type)
        if run.get("state") == RUNNING and str(run.get("job")) not in active
    ]
    for run in stale:
        job = str(run["job"])
        end = (ends or {}).get(job, finished)
        write_run(project_dir, job, {**run, "state": FAILED, "error": INTERRUPTED, "finished": end})
    return len(stale)


def settle_runs(
    project_dir: Path, active: Collection[str], finished: str, ends: Mapping[str, str] | None = None
) -> int:
    """Bring the runs of every type of a project up to date, so that reading them never writes.

    Every version gets its run (``rebuild_runs``) and a run left ``running`` by a job that no longer runs is
    marked interrupted (``reconcile_runs``). Called when the app starts, before any job runs, and when a
    project is imported.

    Args:
        project_dir: the project folder.
        active: the ids of the jobs queued or running now.
        finished: the time written as the end of a run whose job is not in ``ends``.
        ends: job id to the time its job ended.

    Returns:
        How many logs were written.
    """
    types = {str(card.get("type")) for card in list_cards(project_dir) if card.get("type")}
    types |= {str(run.get("type")) for run in list_runs(project_dir) if run.get("type")}
    written = 0
    for annotation_type in sorted(types):
        written += rebuild_runs(project_dir, annotation_type, active)
        written += reconcile_runs(project_dir, annotation_type, active, finished, ends)
    return written


def close_run(project_dir: Path, job_id: str, state: str, error: str | None, finished: str) -> bool:
    """End the run of a job that ended without writing its end (it stopped on an unexpected error).

    Args:
        project_dir: the project folder.
        job_id: the job that ended.
        state: the state of the job (``cancelled`` stays, any other becomes ``failed``).
        error: the code of the error of the job, or None (``interrupted`` is written).
        finished: when the job ended.

    Returns:
        True if the run was still ``running`` and was rewritten.
    """
    path = run_path(project_dir, job_id)
    if not path.is_file():
        return False
    try:
        run = read_json(path, FORMAT_VERSION)
    except DamagedFile:
        return False
    if run.get("state") != RUNNING:
        return False
    if state == CANCELLED:
        write_run(project_dir, job_id, {**run, "state": CANCELLED, "finished": finished})
    else:
        write_run(
            project_dir, job_id, {**run, "state": FAILED, "error": error or INTERRUPTED, "finished": finished}
        )
    return True


def best_of(history: list[JsonObject]) -> float | None:
    """Give the best checking score of a training, in the measure its epochs record.

    Args:
        history: the epochs.

    Returns:
        The highest of the first measure the epochs record (``val_macro_f1``, ``val_miou``, ``val_ap50`` or
        ``val_map50``), or None without epochs.
    """
    for key in EPOCH_SCORES:
        values = [float(row[key]) for row in history if isinstance(row.get(key), int | float)]
        if values:
            return max(values)
    return None


def clear_deleted_runs(project_dir: Path, annotation_type: str, numbers: Collection[int]) -> int:
    """Remove the logs of the runs whose version was deleted since (their measure went with it).

    Args:
        project_dir: the project folder.
        annotation_type: the annotation type.
        numbers: the versions of the type that still exist.

    Returns:
        How many logs were removed.
    """
    gone = [
        run
        for run in list_runs(project_dir, annotation_type)
        if isinstance(run.get("model"), int) and run["model"] not in numbers
    ]
    for run in gone:
        run_path(project_dir, str(run.get("job"))).unlink(missing_ok=True)
    return len(gone)


def run_summary(run: JsonObject, cards: dict[int, JsonObject]) -> JsonObject:
    """Give the row of a run: the log without its history, with what its version measured and suggested.

    The measure, the suggestions and the warnings are read from the card of the version (one source of truth,
    never copied into the log).

    Args:
        run: the log.
        cards: the cards of the type by number.

    Returns:
        The row: ``epochs``, ``best``, ``measure`` and ``suggested`` (None without a version),
        ``model_exists`` (False for a version deleted since), ``warned`` (the warnings its version kept) and
        ``params_used`` (the parameters the worker used instead of the ones asked, as ``{"batch_size": 2}``).
    """
    history = list(run.get("history") or [])
    card = cards.get(run["model"]) if isinstance(run.get("model"), int) else None
    row = {key: value for key, value in run.items() if key != "history"}
    return {
        **row,
        "epochs": int(run.get("epochs") or len(history)),
        "best": best_of(history),
        "measure": None if card is None else card.get("measure"),
        "suggested": None if card is None else card.get("suggested"),
        "model_exists": card is not None,
        **shown_warnings(card),
    }


def runs_page(
    runs: list[JsonObject], cards: dict[int, JsonObject], limit: int, before: int | None
) -> tuple[list[JsonObject], int | None]:
    """Give one page of rows, newest first, after a run number (keyset paging: a new run never shifts a page).

    Args:
        runs: the logs, newest first (``list_runs``).
        cards: the cards of the type by number.
        limit: the most rows.
        before: only the runs with a lower ``seq``; None for the first page.

    Returns:
        The rows and the ``seq`` to ask the next page with, or None at the end.
    """
    kept = [run for run in runs if before is None or int(run.get("seq") or 0) < before]
    page = kept[:limit]
    following = int(page[-1].get("seq") or 0) if len(kept) > limit and page else None
    return [run_summary(run, cards) for run in page], following


def run_of(runs: list[JsonObject]) -> dict[int, JsonObject]:
    """Map each version to the run that made it.

    Args:
        runs: the logs.

    Returns:
        Version number to ``{job, seq}``.
    """
    return {
        int(run["model"]): {"job": run.get("job"), "seq": run.get("seq")}
        for run in runs
        if isinstance(run.get("model"), int)
    }
