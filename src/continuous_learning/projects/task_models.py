"""The models of a task and its jobs, the sizes of a job and the names tasks get."""

import re
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from continuous_learning.core.errors_jobs import (
    JobSizeInvalid,
    TaskJobNotFound,
    TaskNameEmpty,
    TaskNameTooLong,
)
from continuous_learning.core.storage import JsonObject
from continuous_learning.projects.project_models import checked_name, name_key

FORMAT_VERSION = 1

TASKS_FILE = "tasks.json"

NAME_MAX = 100

JOB_SIZE_MAX = 100_000

STALE_UPLOAD_SECONDS = 1800  # an open task with no new batch for this long was cut off

_DEFAULT_NAME = re.compile(r"task (\d+)", re.IGNORECASE)

JobState = Literal["new", "in_progress", "done"]

JOB_STATES: tuple[JobState, ...] = ("new", "in_progress", "done")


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
        job_states: ``(job number, state)`` of the jobs the person marked; a job not listed follows its
            progress (``progress_state``).
        job_lengths: how many images each job has, in order; empty (a task saved before jobs kept their
            images) means chunks of ``job_size``.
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
    job_lengths: tuple[int, ...] = ()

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
            "job_lengths": list(self.job_lengths),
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
        lengths = data.get("job_lengths") or []
        if not isinstance(lengths, list):
            raise TypeError("job_lengths")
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
            job_lengths=tuple(int(item) for item in lengths),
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
    return checked_name(text, NAME_MAX, TaskNameEmpty, TaskNameTooLong)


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


def job_lengths(task: Task) -> tuple[int, ...]:
    """Give how many images each job of a task has.

    Args:
        task: the task.

    Returns:
        The stored sizes when they add up to the images of the task, else chunks of ``job_size`` (one job
        when it is None); none for a task without images.
    """
    total = len(task.images)
    if task.job_lengths and sum(task.job_lengths) == total and all(task.job_lengths):
        return task.job_lengths
    size = task.job_size or total
    return tuple(min(size, total - start) for start in range(0, total, size)) if total else ()


def jobs_of(task: Task) -> list[TaskJob]:
    """Compute the jobs of a task from the sizes of its jobs (``job_lengths``).

    Args:
        task: the task.

    Returns:
        Its jobs in order; none for a task without images.
    """
    jobs: list[TaskJob] = []
    start = 0
    for number, length in enumerate(job_lengths(task), 1):
        jobs.append(TaskJob(number, start + 1, start + length, task.images[start : start + length]))
        start += length
    return jobs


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
    jobs = jobs_of(task)
    if not 1 <= number <= len(jobs):
        raise TaskJobNotFound(task.id, number, len(jobs))
    return jobs[number - 1]


def without_task_images(task: Task, gone: Collection[str]) -> Task:
    """Take images out of a task: each job keeps the images it had, minus the ones that left.

    A job left without images goes away with its state, and the later jobs (and their states) move up by
    one; no job takes images from another.

    Args:
        task: the task.
        gone: the ids of the images that leave; ids the task does not hold are ignored.

    Returns:
        The changed copy of the task (the same task when none of its images leave).
    """
    if not any(item in gone for item in task.images):
        return task
    states = dict(task.job_states)
    images: list[str] = []
    lengths: list[int] = []
    kept_states: list[tuple[int, JobState]] = []
    for job in jobs_of(task):
        left = [item for item in job.images if item not in gone]
        if not left:
            continue
        images.extend(left)
        lengths.append(len(left))
        if job.n in states:
            kept_states.append((len(lengths), states[job.n]))
    return replace(task, images=tuple(images), job_lengths=tuple(lengths), job_states=tuple(kept_states))


def without_images(tasks: Sequence[Task], image_ids: Collection[str]) -> list[Task]:
    """Take images out of the tasks that hold them; a task left without images is dropped.

    Args:
        tasks: the tasks of the project.
        image_ids: the images that leave.

    Returns:
        The tasks that are left, in the same order; each job keeps its images minus the ones that left.
    """
    kept = [without_task_images(task, image_ids) for task in tasks]
    return [task for task in kept if task.images]


def with_task_images(task: Task, added: Sequence[str]) -> Task:
    """Append images to a task: they fill its last job while that job is ``new``, then start new jobs.

    A job the person marked (in progress or done) never gets images that were not in it.

    Args:
        task: the task.
        added: the ids to append, in order (the caller left out the ones the task has).

    Returns:
        The changed copy of the task.
    """
    lengths = list(job_lengths(task))
    left = len(added)
    if lengths and job_state(task, len(lengths)) == "new":
        room = left if task.job_size is None else max(task.job_size - lengths[-1], 0)
        taken = min(room, left)
        lengths[-1] += taken
        left -= taken
    while left:
        size = min(task.job_size or left, left)
        lengths.append(size)
        left -= size
    return replace(task, images=task.images + tuple(added), job_lengths=tuple(lengths))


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


def into_job(task: Task, anchor: str, added: Sequence[str]) -> Task:
    """Put images back at the end of the job that holds ``anchor`` (no such job: at the end of the task).

    Args:
        task: the task.
        anchor: an image that stayed in the job the images were in, or empty when none stayed.
        added: the ids, in order (the caller left out the ones the task has).

    Returns:
        The changed copy of the task.
    """
    home = next((job for job in jobs_of(task) if anchor and anchor in job.images), None)
    if home is None:
        return with_task_images(task, added)
    lengths = list(job_lengths(task))
    lengths[home.n - 1] += len(added)
    images = task.images[: home.last] + tuple(added) + task.images[home.last :]
    return replace(task, images=images, job_lengths=tuple(lengths))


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
    """Mark the state of one job; ``new`` is stored too, so a finished job can be opened again.

    Args:
        task: the task.
        number: the job number, from 1 (the caller checked that the job exists).
        state: the new state.

    Returns:
        The changed copy of the task.
    """
    states = {key: value for key, value in task.job_states if key != number}
    states[number] = state
    return replace(task, job_states=tuple(sorted(states.items())))


def revived(trashed: Iterable[Task], tasks: Sequence[Task], back: Collection[str]) -> list[Task]:
    """Make again the tasks a trash emptied, with the images of each that come back.

    Args:
        trashed: the tasks as they were when their last image left.
        tasks: the tasks of the project now (a task that exists again is not made twice).
        back: the images coming back.

    Returns:
        A copy of each trashed task that is gone and gets an image back: its jobs keep the images that come
        back (``without_task_images``), it is closed, and it takes ``name (2)`` when another task took its
        name meanwhile.
    """
    made: list[Task] = []
    existing = {task.id for task in tasks}
    for task in (task for task in trashed if task.id not in existing):
        missing = {item for item in task.images if item not in back}
        if len(missing) == len(task.images):
            continue
        name = unique_name(task.name, [*tasks, *made])
        made.append(replace(without_task_images(task, missing), name=name, open=False))
    return made


def unique_name(name: str, tasks: Iterable[Task]) -> str:
    """Give ``name``, or ``name (2)``, ``name (3)``... when another task already has it.

    Args:
        name: the name wanted.
        tasks: the tasks of the project.

    Returns:
        A name no task has, of at most ``NAME_MAX`` characters.
    """
    taken = {name_key(task.name) for task in tasks}
    candidate, number = name, 1
    while name_key(candidate) in taken:
        number += 1
        suffix = f" ({number})"
        candidate = f"{name[: NAME_MAX - len(suffix)]}{suffix}"
    return candidate


@dataclass(frozen=True)
class TaskState:
    """The tasks of a project as read, with the ids they hold.

    Attributes:
        next_id: the id the next task gets.
        tasks: the tasks in creation order.
        placed: the task id of every image that is in a task. Do not change it.
    """

    next_id: int
    tasks: tuple[Task, ...]
    placed: Mapping[str, int]

    @classmethod
    def of(cls, next_id: int, tasks: tuple[Task, ...]) -> "TaskState":
        """Make the state of some tasks, with the task of each of their images.

        Args:
            next_id: the id the next task gets.
            tasks: the tasks in creation order.

        Returns:
            The state.
        """
        return cls(next_id, tasks, {item: task.id for task in tasks for item in task.images})


def state_of_json(data: JsonObject) -> TaskState:
    """Read the tasks of the content of ``tasks.json``, already at the current format version.

    Args:
        data: the JSON object.

    Returns:
        The state.

    Raises:
        KeyError: if ``next_id``, ``tasks`` or a field a task needs is missing.
        TypeError: if a field has the wrong type.
        ValueError: if a number is not a number or a job state is unknown.
    """
    tasks = tuple(Task.from_json(item) for item in data["tasks"])
    return TaskState.of(int(data["next_id"]), tasks)
