"""The models of a task and its jobs, the sizes of a job and the names tasks get."""

import re
import unicodedata
from collections.abc import Collection, Iterable
from dataclasses import dataclass, replace
from typing import Literal

from continuous_learning.core.errors_jobs import (
    JobSizeInvalid,
    TaskJobNotFound,
    TaskNameEmpty,
    TaskNameTooLong,
)
from continuous_learning.core.errors_projects import InvalidName
from continuous_learning.core.storage import JsonObject
from continuous_learning.projects.project_models import FORBIDDEN_CATEGORIES

FORMAT_VERSION = 1


TASKS_FILE = "tasks.json"


NAME_MAX = 100


JOB_SIZE_MAX = 100_000


STALE_UPLOAD_SECONDS = 1800  # an open task with no new batch for this long was cut off


_DEFAULT_NAME = re.compile(r"task (\d+)", re.IGNORECASE)


JobState = Literal["new", "in_progress", "done"]


JOB_STATES: tuple[JobState, ...] = ("new", "in_progress", "done")


# (mtime_ns, size) of a file: if both are the same, the file is taken as unchanged
Stamp = tuple[int, int]


@dataclass(frozen=True)
class Task:
    """A package of images added together.

    Attributes:
        id: sequential in the project, never reused.
        name: the visible name, unique in the project.
        created: ISO time (UTC).
        job_size: images per job, or None for one job with every image.
        images: the image ids in the order of the task.
        open: True while a batched upload may still append images.
        incomplete: True when the upload was cut off, so images may be missing.
        touched: ISO time (UTC) of the last batch of an open task; empty once closed.
        job_states: ``(job number, state)`` of the jobs the person marked; a job not listed is ``new``.
    """

    id: int
    name: str
    created: str
    job_size: int | None
    images: tuple[str, ...]
    open: bool = False
    incomplete: bool = False
    touched: str = ""
    job_states: tuple[tuple[int, JobState], ...] = ()

    def to_json(self) -> JsonObject:
        """Give the task as it is saved.

        Returns:
            The JSON object.
        """
        return {
            "id": self.id,
            "name": self.name,
            "created": self.created,
            "job_size": self.job_size,
            "open": self.open,
            "incomplete": self.incomplete,
            "touched": self.touched,
            "job_states": {str(number): state for number, state in self.job_states},
            "images": list(self.images),
        }

    @classmethod
    def from_json(cls, data: JsonObject) -> "Task":
        """Read a task from its saved form (fields this version does not know are ignored).

        Args:
            data: the JSON object.

        Returns:
            The task.

        Raises:
            KeyError: if ``id``, ``name`` or ``images`` is missing.
            TypeError: if a field has the wrong type.
            ValueError: if a number is not a number or a job state is unknown.
        """
        job_size = data.get("job_size")
        states = data.get("job_states") or {}
        if not isinstance(states, dict):
            raise TypeError("job_states")
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            created=str(data.get("created", "")),
            job_size=None if job_size is None else int(job_size),
            images=tuple(str(item) for item in data["images"]),
            open=bool(data.get("open", False)),
            incomplete=bool(data.get("incomplete", False)),
            touched=str(data.get("touched", "")),
            job_states=tuple(sorted((int(key), check_job_state(value)) for key, value in states.items())),
        )


@dataclass(frozen=True)
class TaskJob:
    """A fixed-size chunk of a task.

    Attributes:
        n: the number of the job, from 1.
        first: the position (from 1) of its first image in the task.
        last: the position (from 1) of its last image in the task.
        images: its image ids, in the order of the task.
    """

    n: int
    first: int
    last: int
    images: tuple[str, ...]


@dataclass(frozen=True)
class JobCount:
    """A job with how many of its images have a label in one annotation type.

    Attributes:
        n: the number of the job, from 1.
        first: the position (from 1) of its first image in the task.
        last: the position (from 1) of its last image in the task.
        images: how many images it has.
        labeled: how many of them have a label.
        references: how many of them keep a hidden reference label (they measure; they are not work).
        state: what the person marked (``new``, ``in_progress`` or ``done``) or, when nothing is marked,
            what the progress says (see ``progress_state``).
    """

    n: int
    first: int
    last: int
    images: int
    labeled: int
    references: int = 0
    state: JobState = "new"


def clean_task_name(text: str) -> str:
    """Validate the name of a task.

    Args:
        text: the name as typed.

    Returns:
        The name in Unicode NFC without spaces at the ends.

    Raises:
        TaskNameEmpty: if nothing is left after trimming.
        TaskNameTooLong: if it has more than ``NAME_MAX`` characters.
        InvalidName: if it has a control, invisible format or line separator character, or is only dots.
    """
    name = unicodedata.normalize("NFC", text).strip()
    if not name:
        raise TaskNameEmpty
    if len(name) > NAME_MAX:
        raise TaskNameTooLong(len(name), NAME_MAX)
    for char in name:
        if unicodedata.category(char) in FORBIDDEN_CATEGORIES:
            raise InvalidName(f"U+{ord(char):04X}")
    if not name.strip("."):
        raise InvalidName(name)
    return name


def check_job_size(job_size: int | None) -> int | None:
    """Validate the images per job.

    Args:
        job_size: a whole number from 1 to ``JOB_SIZE_MAX``, or None for one job with every image.

    Returns:
        ``job_size`` unchanged.

    Raises:
        JobSizeInvalid: if it is not a whole number in that range (a boolean is not one).
    """
    if job_size is None:
        return None
    if isinstance(job_size, bool) or not isinstance(job_size, int) or not 1 <= job_size <= JOB_SIZE_MAX:
        raise JobSizeInvalid(JOB_SIZE_MAX)
    return job_size


def parse_job_size(text: str | None) -> int | None:
    """Read the images per job of a form field (an empty field means one job with every image).

    Args:
        text: the field as received, or None.

    Returns:
        The validated number, or None when the field is missing or blank.

    Raises:
        JobSizeInvalid: if it is not a whole number from 1 to ``JOB_SIZE_MAX``.
    """
    if text is None or not text.strip():
        return None
    stripped = text.strip()
    if not stripped.isascii() or not stripped.isdigit():
        raise JobSizeInvalid(JOB_SIZE_MAX)
    return check_job_size(int(stripped))


def default_name(tasks: Iterable[Task]) -> str:
    """Give the automatic name of a new task: ``Task <n>``, one more than the highest number in use.

    The number comes from the names that exist, not from the ids, so a deleted task does not use one up.

    Args:
        tasks: the tasks of the project.

    Returns:
        ``Task 1`` when no task is named like that, else the next number.
    """
    numbers = [int(found[1]) for task in tasks if (found := _DEFAULT_NAME.fullmatch(task.name))]
    return f"Task {max(numbers, default=0) + 1}"


def jobs_of(task: Task) -> list[TaskJob]:
    """Compute the jobs of a task: chunks of ``job_size`` images (one job when ``job_size`` is None).

    Args:
        task: the task.

    Returns:
        Its jobs in order; none for a task without images.
    """
    total = len(task.images)
    size = task.job_size or total
    return [
        TaskJob(number, start + 1, min(start + size, total), task.images[start : start + size])
        for number, start in enumerate(range(0, total, size), 1)
    ]


def job_of(task: Task, number: int) -> TaskJob:
    """Compute one job of a task.

    Args:
        task: the task.
        number: the job number, from 1.

    Returns:
        The job.

    Raises:
        TaskJobNotFound: if the task has no such job.
    """
    total = len(task.images)
    size = task.job_size or total
    count = -(-total // size) if size else 0
    if not 1 <= number <= count:
        raise TaskJobNotFound(task.id, number, count)
    start = (number - 1) * size
    return TaskJob(number, start + 1, min(start + size, total), task.images[start : start + size])


def job_counts(task: Task, labeled: Collection[str], references: Collection[str] = ()) -> list[JobCount]:
    """Count the labelled and the reference images of each job of a task (the sets come from the label index).

    Args:
        task: the task.
        labeled: the ids of the images that have a label in the annotation type.
        references: the ids of the images that keep a hidden reference label in the annotation type.

    Returns:
        One count per job, in order.
    """
    marked = dict(task.job_states)
    found = []
    for job in jobs_of(task):
        done = sum(1 for item in job.images if item in labeled)
        kept = sum(1 for item in job.images if item in references)
        state = marked.get(job.n) or progress_state(done, len(job.images) - kept)
        found.append(JobCount(job.n, job.first, job.last, len(job.images), done, kept, state))
    return found


def progress_state(labeled: int, work: int) -> JobState:
    """Give the state of a job nobody marked, from its progress.

    Args:
        labeled: how many of its images are labeled.
        work: how many of its images a person can label (its images less the ones kept to measure).

    Returns:
        ``done`` when every image to label is labeled, ``in_progress`` when some are, else ``new``.
    """
    if work > 0 and labeled >= work:
        return "done"
    return "in_progress" if labeled > 0 else "new"


def check_job_state(value: object) -> JobState:
    """Validate the state of a job.

    Args:
        value: the state as read or received.

    Returns:
        The state.

    Raises:
        ValueError: if it is not one of ``JOB_STATES``.
    """
    for state in JOB_STATES:
        if value == state:
            return state
    raise ValueError(f"unknown job state: {value!r}")


def job_state(task: Task, number: int) -> JobState:
    """Give the state of one job of a task.

    Args:
        task: the task.
        number: the job number, from 1.

    Returns:
        The state the person marked, or ``new``.
    """
    return dict(task.job_states).get(number, "new")


def with_job_state(task: Task, number: int, state: JobState) -> Task:
    """Mark the state of one job (``new`` is not stored: it is what every job starts as).

    Args:
        task: the task.
        number: the job number, from 1 (the caller checked that the job exists).
        state: the new state.

    Returns:
        The changed copy of the task.
    """
    states = {key: value for key, value in task.job_states if key != number}
    if state != "new":
        states[number] = state
    return replace(task, job_states=tuple(sorted(states.items())))


def fit_job_states(
    task: Task, removed_job: int | None = None, states: tuple[tuple[int, JobState], ...] | None = None
) -> Task:
    """Keep the job states in step with the jobs after the images of a task changed.

    States stay with their job number; a removed job takes its state with it and the later ones move up by
    one, as the jobs do. States of numbers the task no longer has are dropped.

    Args:
        task: the task, with its images as they are now.
        removed_job: the number of a job whose images were deleted, or None.
        states: the states to start from (the ones before the change), or None for the states of ``task``.

    Returns:
        The task with the states that still apply.
    """
    count = len(jobs_of(task)) if task.images else 0
    kept: list[tuple[int, JobState]] = []
    for number, state in task.job_states if states is None else states:
        if removed_job is not None and number == removed_job:
            continue
        moved = number - 1 if removed_job is not None and number > removed_job else number
        if moved <= count:
            kept.append((moved, state))
    return replace(task, job_states=tuple(kept))


def unique_name(name: str, tasks: Iterable[Task]) -> str:
    """Give ``name``, or ``name (2)``, ``name (3)``... when another task already has it.

    Args:
        name: the name wanted.
        tasks: the tasks of the project.

    Returns:
        A name no task has, of at most ``NAME_MAX`` characters.
    """
    taken = {task_key(task.name) for task in tasks}
    candidate, number = name, 1
    while task_key(candidate) in taken:
        number += 1
        suffix = f" ({number})"
        candidate = f"{name[: NAME_MAX - len(suffix)]}{suffix}"
    return candidate


def task_key(name: str) -> str:
    """Give the form of a name that is compared to find repeated names.

    Args:
        name: a task name.

    Returns:
        The name in NFC without case.
    """
    return unicodedata.normalize("NFC", name).casefold()


@dataclass(frozen=True)
class TaskState:
    """The tasks of a project as read, with the ids they hold.

    Attributes:
        next_id: the id the next task gets.
        tasks: the tasks in creation order.
        placed: every image id that is in a task.
    """

    next_id: int
    tasks: tuple[Task, ...]
    placed: frozenset[str]
