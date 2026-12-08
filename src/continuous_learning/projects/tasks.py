"""Tasks and jobs of a project: the images are imported in tasks and each task is read in jobs.

A project holds **tasks**: every import or upload makes a new one (named ``Task <n>`` unless the person named
it) and every image of the project belongs to exactly one task. A task is split into **jobs** of a fixed
number of images chosen when it is created (``job_size``, empty for one job with everything): job *k* of a
task is ``images[(k - 1) * job_size : k * job_size]``. Jobs are computed, never stored, so they cannot get out
of date. (The jobs of the queue, ``scheduler.py``, are another thing; an annotation type, ``projects.py``, is
what is annotated on the images.)

The tasks of a project are saved in ``<project>/tasks.json``::

    {"format_version": 1, "next_id": 3, "tasks": [
        {"id": 1, "name": "Task 1", "created": "<iso>", "job_size": 20, "open": false,
         "incomplete": false, "touched": "", "images": ["<image id>", ...]}]}

Rules:

- Ids are never reused (``next_id`` only grows); names are unique in the project ignoring case and Unicode
  form, up to 100 characters. The automatic name is one more than the highest ``Task <n>`` that exists.
- A task is never empty: an import that adds no image (only duplicates, or nothing readable) leaves no task, a
  duplicate never enters a new task, and a task whose last image is removed is removed too.
- A project made before tasks existed has no ``tasks.json``: on first read every image goes to ``Task 1``, in
  the order of the index of the images, and the file is written. Images found in no task later (added by code
  that does not know about tasks) go to a new task in the same way, except while an import is running.
- A browser sends a big upload in batches. The first batch creates the task **open**, the next ones append to
  it while it is open, and the last closes it. An open task that gets nothing for ``STALE_UPLOAD_SECONDS``, or
  that is still open when another task is created, was cut off: it is closed and marked ``incomplete``.
- Deleting a task, or one job of it, deletes its images from the project (their labels, and the files and
  embeddings that no other project uses), after the caller confirms the number of images. The jobs after a
  deleted one move up, because job *k* is always the *k*-th slice.
"""

import re
import unicodedata
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

from continuous_learning.core.errors import (
    DamagedFile,
    InvalidName,
    JobNotEmptyConfirm,
    JobSizeInvalid,
    TaskClosed,
    TaskJobNotFound,
    TaskNameEmpty,
    TaskNameTaken,
    TaskNameTooLong,
    TaskNotEmptyConfirm,
    TaskNotFound,
)
from continuous_learning.core.storage import JsonObject, read_json, write_json
from continuous_learning.data.media.images import Images
from continuous_learning.projects.projects import FORBIDDEN_CATEGORIES, Projects

FORMAT_VERSION = 1
TASKS_FILE = "tasks.json"
NAME_MAX = 100
JOB_SIZE_MAX = 100_000
STALE_UPLOAD_SECONDS = 1800  # an open task with no new batch for this long was cut off
_DEFAULT_NAME = re.compile(r"task (\d+)", re.IGNORECASE)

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
    """

    id: int
    name: str
    created: str
    job_size: int | None
    images: tuple[str, ...]
    open: bool = False
    incomplete: bool = False
    touched: str = ""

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
            ValueError: if a number is not a number.
        """
        job_size = data.get("job_size")
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            created=str(data.get("created", "")),
            job_size=None if job_size is None else int(job_size),
            images=tuple(str(item) for item in data["images"]),
            open=bool(data.get("open", False)),
            incomplete=bool(data.get("incomplete", False)),
            touched=str(data.get("touched", "")),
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
    """

    n: int
    first: int
    last: int
    images: int
    labeled: int
    references: int = 0


@dataclass(frozen=True)
class ImportTarget:
    """Where the images of an import go, checked when the import is queued.

    Attributes:
        tasks: the task store.
        name: the name of the new task (already trimmed), or None for ``Task <n>``; unused with ``task_id``.
        job_size: images per job of the new task, or None for one job.
        task_id: an open task to append to, or None to create a new task.
        keep_open: True to leave the task open for a next batch; False closes it after this import.
    """

    tasks: "Tasks"
    name: str | None = None
    job_size: int | None = None
    task_id: int | None = None
    keep_open: bool = False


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
    return [
        JobCount(
            job.n,
            job.first,
            job.last,
            len(job.images),
            sum(1 for item in job.images if item in labeled),
            sum(1 for item in job.images if item in references),
        )
        for job in jobs_of(task)
    ]


def _unique(name: str, tasks: Iterable[Task]) -> str:
    """Give ``name``, or ``name (2)``, ``name (3)``... when another task already has it.

    Args:
        name: the name wanted.
        tasks: the tasks of the project.

    Returns:
        A name no task has, of at most ``NAME_MAX`` characters.
    """
    taken = {_key(task.name) for task in tasks}
    candidate, number = name, 1
    while _key(candidate) in taken:
        number += 1
        suffix = f" ({number})"
        candidate = f"{name[: NAME_MAX - len(suffix)]}{suffix}"
    return candidate


def _key(name: str) -> str:
    """Give the form of a name that is compared to find repeated names.

    Args:
        name: a task name.

    Returns:
        The name in NFC without case.
    """
    return unicodedata.normalize("NFC", name).casefold()


def _now() -> str:
    """Give the current time for the files.

    Returns:
        The ISO time in UTC.
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


@dataclass(frozen=True)
class _State:
    """The tasks of a project as read, with the ids they hold.

    Attributes:
        next_id: the id the next task gets.
        tasks: the tasks in creation order.
        placed: every image id that is in a task.
    """

    next_id: int
    tasks: tuple[Task, ...]
    placed: frozenset[str]


class Tasks:
    """The tasks of the projects of a workspace: create, list, rename, delete and the jobs they give.

    Attributes:
        projects: the projects of the workspace.
        images: the image store (the truth about which images a project has).
    """

    def __init__(self, projects: Projects, images: Images) -> None:
        self.projects = projects
        self.images = images
        self._cache: dict[str, tuple[Stamp, _State]] = {}

    # -- reading ----------------------------------------------------------------------------------
    def load(self, project_id: str) -> list[Task]:
        """Give the tasks of a project in creation order (the first read of an old project makes ``Task 1``).

        Args:
            project_id: the project id.

        Returns:
            The tasks.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``tasks.json`` or ``images.json`` cannot be read.
        """
        self.projects.get(project_id)
        with self.projects.lock(project_id):
            return list(self._state(project_id).tasks)

    def get(self, project_id: str, task_id: int) -> Task:
        """Give one task.

        Args:
            project_id: the project id.
            task_id: the task id.

        Returns:
            The task.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
        """
        for task in self.load(project_id):
            if task.id == task_id:
                return task
        raise TaskNotFound(task_id)

    def task_of(self, project_id: str, image_id: str) -> Task | None:
        """Give the task that holds an image.

        Args:
            project_id: the project id.
            image_id: the image id.

        Returns:
            The task, or None when the project has no such image.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        return next((task for task in self.load(project_id) if image_id in task.images), None)

    def membership(self, project_id: str) -> dict[str, int]:
        """Map every image of the project to the id of its task (one pass, for a whole page of images).

        Args:
            project_id: the project id.

        Returns:
            The task id by image id.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        return {item: task.id for task in self.load(project_id) for item in task.images}

    def image_ids(self, project_id: str, task_id: int, job: int | None = None) -> tuple[str, ...]:
        """Give the images of a task, or of one of its jobs, in order.

        Args:
            project_id: the project id.
            task_id: the task id.
            job: the job number from 1, or None for the whole task.

        Returns:
            The image ids.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            TaskJobNotFound: if the task has no such job.
        """
        task = self.get(project_id, task_id)
        return task.images if job is None else job_of(task, job).images

    # -- changing -----------------------------------------------------------------------------------
    def target(
        self,
        project_id: str,
        name: str | None = None,
        job_size: int | None = None,
        task_id: int | None = None,
        keep_open: bool = False,
    ) -> ImportTarget:
        """Check where an import will put its images, before the import is queued.

        Args:
            project_id: the project id.
            name: the name of a new task; None or blank gives ``Task <n>``.
            job_size: images per job of the new task, or None for one job.
            task_id: an open task to append to instead of creating a new one (``name`` and ``job_size`` are
                then ignored).
            keep_open: True to leave the task open for a next batch.

        Returns:
            The checked target.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if ``task_id`` is not a task of the project.
            TaskClosed: if that task is closed.
            TaskNameEmpty: never for a missing name; a name with only spaces counts as missing.
            TaskNameTooLong: if the name has more than ``NAME_MAX`` characters.
            InvalidName: if the name has a character that cannot be in a name.
            TaskNameTaken: if another task already has the name.
            JobSizeInvalid: if ``job_size`` is not a whole number from 1 to ``JOB_SIZE_MAX``.
        """
        if task_id is not None:
            if not self.get(project_id, task_id).open:
                raise TaskClosed(task_id)
            return ImportTarget(self, task_id=task_id, keep_open=keep_open)
        size = check_job_size(job_size)
        clean = clean_task_name(name) if name is not None and name.strip() else None
        if clean is not None:
            self._ensure_free(project_id, clean)
        return ImportTarget(self, clean, size, None, keep_open)

    def register(self, project_id: str, target: ImportTarget, added: Sequence[str]) -> Task | None:
        """Put the images an import added into its task (the import calls it once its images are stored).

        Images the project already had before tasks existed are first put in ``Task 1`` (or the next free
        name), so that the order of the tasks follows the order of the imports. A target that points to a
        task that was closed meanwhile gets a new task instead: no image is left without a task.

        Args:
            project_id: the project id.
            target: the checked target.
            added: the ids of the images the import added (never the duplicates), in order.

        Returns:
            The task that got the images (after the change); None when nothing was added and no task was
            asked for.

        Raises:
            ProjectNotFound: if there is no such project.
            DamagedFile: if ``tasks.json`` cannot be read.
            DiskFull: if the disk has no space left.
        """
        self.projects.get(project_id)
        with self.projects.lock(project_id):
            state = self._state(project_id, registering=added, adopt_busy=True)
            ids = list(dict.fromkeys(added))
            current = next((task for task in state.tasks if task.id == target.task_id), None)
            if current is not None and current.open:
                known = set(current.images)
                joined = current.images + tuple(item for item in ids if item not in known)
                touched = _now() if target.keep_open else ""
                task = replace(current, images=joined, open=target.keep_open, touched=touched)
                tasks = tuple(task if item.id == task.id else item for item in state.tasks)
                self._save(project_id, state.next_id, tasks)
                return task
            if not ids:
                return None
            return self._create(project_id, state, target.name, target.job_size, ids, target.keep_open)

    def rename(self, project_id: str, task_id: int, name: str) -> Task:
        """Rename a task.

        Args:
            project_id: the project id.
            task_id: the task id.
            name: the new name.

        Returns:
            The task after the change.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            TaskNameEmpty: if the name is empty.
            TaskNameTooLong: if the name has more than ``NAME_MAX`` characters.
            InvalidName: if the name has a character that cannot be in a name.
            TaskNameTaken: if another task already has the name.
        """
        clean = clean_task_name(name)
        self.projects.get(project_id)
        with self.projects.lock(project_id):
            self._ensure_free(project_id, clean, own_id=task_id)
            return self._change(project_id, task_id, partial(replace, name=clean))

    def close(self, project_id: str, task_id: int) -> Task:
        """Close a task: no more images are appended to it (closing a closed task changes nothing).

        Args:
            project_id: the project id.
            task_id: the task id.

        Returns:
            The task after the change.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
        """
        self.projects.get(project_id)
        with self.projects.lock(project_id):
            return self._change(project_id, task_id, partial(replace, open=False, touched=""))

    def ensure_open(self, project_id: str, task_id: int) -> Task:
        """Refuse a closed task (its images are fixed: nothing is appended and it is never reopened).

        Args:
            project_id: the project id.
            task_id: the task id.

        Returns:
            The task, which is open.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            TaskClosed: if the task is closed.
        """
        task = self.get(project_id, task_id)
        if not task.open:
            raise TaskClosed(task_id)
        return task

    def close_stale(self, project_id: str, max_age: float = STALE_UPLOAD_SECONDS) -> list[Task]:
        """Close the open tasks that got no batch for ``max_age`` seconds and mark them incomplete.

        Args:
            project_id: the project id.
            max_age: seconds without a batch after which an open task counts as cut off; 0 closes every
                open task.

        Returns:
            The tasks that were closed.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        self.projects.get(project_id)
        with self.projects.lock(project_id):
            state = self._state(project_id)
            limit = datetime.now(UTC) - timedelta(seconds=max_age)
            stale = [
                replace(task, open=False, incomplete=True, touched="")
                for task in state.tasks
                if task.open and datetime.fromisoformat(task.touched or task.created) <= limit
            ]
            if stale:
                by_id = {task.id: task for task in stale}
                self._save(project_id, state.next_id, tuple(by_id.get(t.id, t) for t in state.tasks))
            return stale

    def delete(self, project_id: str, task_id: int, confirm: int | None) -> int:
        """Delete a task and its images from the project (their labels, files and embeddings go too).

        The files of an image that another project (or a project in the trash) lists stay in the store.

        Args:
            project_id: the project id.
            task_id: the task id.
            confirm: the number of images the person was told would go; it must match the task now.

        Returns:
            How many images were removed.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            TaskNotEmptyConfirm: if ``confirm`` is not the number of images of the task.
            ProjectBusy: if a job (an import included) is using the project.
        """
        with self.projects.lock(project_id):
            task = self.get(project_id, task_id)
            if confirm != len(task.images):
                raise TaskNotEmptyConfirm(task_id, len(task.images))
            return self._drop_images(project_id, task.images)

    def delete_job(self, project_id: str, task_id: int, number: int, confirm: int | None) -> int:
        """Delete the images of one job of a task (a job is a slice of the task, so they leave the project).

        The jobs after it move up by one number, because job *k* is always the *k*-th slice of the task; a
        task left without images is removed.

        Args:
            project_id: the project id.
            task_id: the task id.
            number: the job number from 1.
            confirm: the number of images the person was told would go; it must match the job now.

        Returns:
            How many images were removed.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            TaskJobNotFound: if the task has no such job.
            JobNotEmptyConfirm: if ``confirm`` is not the number of images of the job.
            ProjectBusy: if a job (an import included) is using the project.
        """
        with self.projects.lock(project_id):
            images = job_of(self.get(project_id, task_id), number).images
            if confirm != len(images):
                raise JobNotEmptyConfirm(task_id, number, len(images))
            return self._drop_images(project_id, images)

    def _drop_images(self, project_id: str, image_ids: Sequence[str]) -> int:
        """Remove images from the project and from their task, and free what nothing else uses.

        Args:
            project_id: the project id.
            image_ids: the images.

        Returns:
            How many images were removed.

        Raises:
            ProjectBusy: if a job (an import included) is using the project.
        """
        removed = self.images.remove(
            project_id, image_ids, free=True
        )  # the listener takes them out of the task
        self.discard(project_id, image_ids)
        return len(removed)

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Take images that left the project out of their tasks; a task left without images is removed.

        The image store calls it as a removal listener.

        Args:
            project_id: the project id.
            image_ids: the ids; ids no task has are ignored.
        """
        gone = set(image_ids)
        with self.projects.lock(project_id):
            if not self.projects.path_of(project_id).joinpath(TASKS_FILE).exists():
                return
            state = self._state(project_id)
            kept = [
                replace(task, images=tuple(item for item in task.images if item not in gone))
                for task in state.tasks
            ]
            kept = [task for task in kept if task.images]
            if len(kept) != len(state.tasks) or gone & state.placed:
                self._save(project_id, state.next_id, tuple(kept))

    # -- inside ------------------------------------------------------------------------------------
    def _ensure_free(self, project_id: str, name: str, own_id: int | None = None) -> None:
        """Refuse a name another task of the project has (case and Unicode form do not matter).

        Args:
            project_id: the project id.
            name: the name wanted, already cleaned.
            own_id: the task being renamed, which may keep its own name.

        Raises:
            TaskNameTaken: if another task has the name.
        """
        wanted = _key(name)
        for task in self.load(project_id):
            if task.id != own_id and _key(task.name) == wanted:
                raise TaskNameTaken(task.name)

    def _change(self, project_id: str, task_id: int, update: Callable[[Task], Task]) -> Task:
        """Change a task and save (the caller holds the lock of the project).

        Args:
            project_id: the project id.
            task_id: the task id.
            update: gives the changed copy of the task.

        Returns:
            The task after the change.

        Raises:
            TaskNotFound: if the project has no such task.
        """
        state = self._state(project_id)
        current = next((task for task in state.tasks if task.id == task_id), None)
        if current is None:
            raise TaskNotFound(task_id)
        task = update(current)
        tasks = tuple(task if item.id == task_id else item for item in state.tasks)
        self._save(project_id, state.next_id, tasks)
        return task

    def _create(
        self,
        project_id: str,
        state: _State,
        name: str | None,
        job_size: int | None,
        image_ids: list[str],
        keep_open: bool,
    ) -> Task:
        """Add a task (the caller holds the lock of the project); other open tasks were cut off and close.

        Args:
            project_id: the project id.
            state: the tasks as they are now.
            name: the name wanted, or None for ``Task <n>``; a taken one gets a number added.
            job_size: images per job, or None.
            image_ids: the images of the task, in order.
            keep_open: True to leave it open for a next batch.

        Returns:
            The new task.
        """
        others = tuple(
            replace(task, open=False, incomplete=task.incomplete or task.open, touched="")
            for task in state.tasks
        )
        now = _now()
        task = Task(
            state.next_id,
            _unique(name, others) if name else default_name(others),
            now,
            job_size,
            tuple(image_ids),
            keep_open,
            False,
            now if keep_open else "",
        )
        self._save(project_id, state.next_id + 1, (*others, task))
        return task

    def _state(self, project_id: str, registering: Iterable[str] = (), adopt_busy: bool = False) -> _State:
        """Read the tasks, putting images that are in no task into a new task (the caller holds the lock).

        Args:
            project_id: the project id.
            registering: ids the caller is about to put in a task itself (they are not adopted).
            adopt_busy: adopt even while a job is using the project (an import registering its images).

        Returns:
            The tasks as saved, plus the adopting task if there were images in none.
        """
        path = self.projects.path_of(project_id) / TASKS_FILE
        state = self._read(project_id, path)
        if not adopt_busy and self.projects.busy_reason(project_id) is not None:
            return state
        skip = set(registering)
        orphans = [
            item for item in self.images.load(project_id) if item not in state.placed and item not in skip
        ]
        if not orphans:
            return state
        name = default_name(state.tasks)
        task = Task(state.next_id, name, _now(), None, tuple(orphans))
        self._save(project_id, state.next_id + 1, (*state.tasks, task))
        return self._read(project_id, path)

    def _read(self, project_id: str, path: Path) -> _State:
        """Read ``tasks.json`` (kept in memory until the file changes).

        Args:
            project_id: the project id.
            path: the file.

        Returns:
            The state; one without tasks when the file does not exist.

        Raises:
            DamagedFile: if the file cannot be read or has not the expected shape.
            UnsupportedFormatVersion: if it is newer than this version understands.
        """
        try:
            info = path.stat()
        except OSError:
            self._cache.pop(project_id, None)
            return _State(1, (), frozenset())
        stamp = (info.st_mtime_ns, info.st_size)
        cached = self._cache.get(project_id)
        if cached is not None and cached[0] == stamp:
            return cached[1]
        data = read_json(path, FORMAT_VERSION)
        try:
            tasks = tuple(Task.from_json(item) for item in data["tasks"])
            state = _State(int(data["next_id"]), tasks, frozenset(i for task in tasks for i in task.images))
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error
        self._cache[project_id] = (stamp, state)
        return state

    def _save(self, project_id: str, next_id: int, tasks: tuple[Task, ...]) -> None:
        """Write ``tasks.json`` and refresh the copy in memory (the caller holds the lock of the project).

        Args:
            project_id: the project id.
            next_id: the id the next task gets.
            tasks: every task of the project.
        """
        path = self.projects.path_of(project_id) / TASKS_FILE
        data: JsonObject = {
            "format_version": FORMAT_VERSION,
            "next_id": next_id,
            "tasks": [task.to_json() for task in tasks],
        }
        write_json(path, data)
        info = path.stat()
        placed = frozenset(item for task in tasks for item in task.images)
        self._cache[project_id] = ((info.st_mtime_ns, info.st_size), _State(next_id, tasks, placed))
