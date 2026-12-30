"""Tasks and jobs of a project: the images are imported in tasks and each task is read in jobs.

A project holds **tasks**: every import or upload makes a new one (named ``Task <n>`` unless the person named
it) and every image of the project belongs to exactly one task. A task is split into **jobs**: the number of
images of each job is stored (``job_lengths``), starting as chunks of the size chosen when the task is created
(``job_size``, empty for one job with everything), so a job keeps its images when others leave or arrive; a
task saved before the lengths were stored is read as chunks of ``job_size``. (The jobs of the queue,
``scheduler.py``, are another thing; an annotation type, ``projects.py``, is what is annotated on the
images.)

The tasks of a project are saved in ``<project>/tasks.json``::

    {"format_version": 1, "next_id": 3, "tasks": [
        {"id": 1, "name": "Task 1", "created": "<iso>", "job_size": 20, "open": false,
         "incomplete": false, "touched": "", "job_states": {"2": "done"}, "job_lengths": [20, 18],
         "images": ["<image id>", ...]}]}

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
  embeddings that no other project uses), after the caller confirms the number of images; through the image
  trash they can come back, and a task the trash emptied comes back with them (``put_back``). The jobs after a
  deleted one move up (their numbers follow the stored lengths), and their states move up with them.
- A job has a state the person marks (``new``, ``in_progress``, ``done``; see ``task_edits.py``).
"""

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path
from typing import Protocol

from continuous_learning.core.errors_jobs import (
    JobNotEmptyConfirm,
    TaskClosed,
    TaskNameTaken,
    TaskNotEmptyConfirm,
    TaskNotFound,
)
from continuous_learning.core.errors_projects import DamagedFile
from continuous_learning.core.stamp_cache import StampCache, file_stamp
from continuous_learning.core.storage import JsonObject, read_json, utc_now, write_json
from continuous_learning.projects.project_models import name_key
from continuous_learning.projects.projects import Projects
from continuous_learning.projects.task_models import (
    FORMAT_VERSION,
    STALE_UPLOAD_SECONDS,
    TASKS_FILE,
    Task,
    TaskState,
    check_job_size,
    clean_task_name,
    default_name,
    into_job,
    job_of,
    jobs_of,
    revived,
    unique_name,
    with_task_images,
    without_images,
)

RESTORED_NAME = "Restored from trash"

Dropper = Callable[[str, Sequence[str]], Sequence[str]]
"""Takes images out of a project (the project id and the image ids) and gives back the ids it took."""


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


class TaskImages(Protocol):
    """What the tasks need of the image store: the images of a project, and their removal."""

    def load(self, project_id: str) -> Collection[str]:
        """Give the ids of the images of a project."""
        ...

    def remove(self, project_id: str, image_ids: Iterable[str], *, free: bool = False) -> list[str]:
        """Remove images from a project and give the ids removed."""
        ...


class Tasks:
    """The tasks of the projects of a workspace: create, list, rename, delete and the jobs they give.

    Attributes:
        projects: the projects of the workspace.
        images: the image store (the truth about which images a project has).
    """

    def __init__(self, projects: Projects, images: TaskImages) -> None:
        self.projects = projects
        self.images = images
        self._cache: StampCache[str, TaskState] = StampCache()
        self._settled: dict[str, tuple[TaskState, Collection[str]]] = {}  # seen with no orphan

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
            return list(self.state(project_id).tasks)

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

    def membership(self, project_id: str) -> Mapping[str, int]:
        """Map every image of the project to the id of its task (kept with the tasks until they change).

        Args:
            project_id: the project id.

        Returns:
            The task id by image id. Do not change it.

        Raises:
            ProjectNotFound: if there is no such project.
        """
        self.projects.get(project_id)
        with self.projects.lock(project_id):
            return self.state(project_id).placed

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
            state = self.state(project_id, registering=added, adopt_busy=True)
            ids = list(dict.fromkeys(added))
            current = next((task for task in state.tasks if task.id == target.task_id), None)
            if current is not None and current.open:
                known = set(current.images)
                grown = with_task_images(current, [item for item in ids if item not in known])
                touched = utc_now() if target.keep_open else ""
                task = replace(grown, open=target.keep_open, touched=touched)
                tasks = tuple(task if item.id == task.id else item for item in state.tasks)
                self.save(project_id, state.next_id, tasks)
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
            return self.change(project_id, task_id, partial(replace, name=clean))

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
            return self.change(project_id, task_id, partial(replace, open=False, touched=""))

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
            state = self.state(project_id)
            limit = datetime.now(UTC) - timedelta(seconds=max_age)
            stale = [
                replace(task, open=False, incomplete=True, touched="")
                for task in state.tasks
                if task.open and datetime.fromisoformat(task.touched or task.created) <= limit
            ]
            if stale:
                by_id = {task.id: task for task in stale}
                self.save(project_id, state.next_id, tuple(by_id.get(t.id, t) for t in state.tasks))
            return stale

    def delete(self, project_id: str, task_id: int, confirm: int | None, drop: Dropper | None = None) -> int:
        """Delete a task and its images from the project (their labels, files and embeddings go too).

        The files of an image that another project (or a project in the trash) lists stay in the store.

        Args:
            project_id: the project id.
            task_id: the task id.
            confirm: the number of images the person was told would go; it must match the task now.
            drop: what takes the images out of the project (the image trash, so they can be restored); None
                deletes them for good.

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
            return self._drop_images(project_id, task.images, drop)

    def delete_job(
        self, project_id: str, task_id: int, number: int, confirm: int | None, drop: Dropper | None = None
    ) -> int:
        """Delete the images of one job of a task (a job is a slice of the task, so they leave the project).

        The jobs after it keep their images and their states and move up by one number; a task left without
        images is removed.

        Args:
            project_id: the project id.
            task_id: the task id.
            number: the job number from 1.
            confirm: the number of images the person was told would go; it must match the job now.
            drop: what takes the images out of the project (the image trash, so they can be restored); None
                deletes them for good.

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
            task = self.get(project_id, task_id)
            images = job_of(task, number).images
            if confirm != len(images):
                raise JobNotEmptyConfirm(task_id, number, len(images))
            return self._drop_images(project_id, images, drop)

    def _drop_images(self, project_id: str, image_ids: Sequence[str], drop: Dropper | None = None) -> int:
        """Remove images from the project and from their task, and free what nothing else uses.

        Args:
            project_id: the project id.
            image_ids: the images.
            drop: what takes them out instead of deleting them for good (it must tell the task, as the image
                trash does).

        Returns:
            How many images were removed.

        Raises:
            ProjectBusy: if a job (an import included) is using the project.
        """
        if drop is not None:
            removed = drop(project_id, image_ids)
            return len(removed)
        removed = self.images.remove(
            project_id, image_ids, free=True
        )  # the listener takes them out of the task
        self.discard(project_id, image_ids)
        return len(removed)

    def discard(self, project_id: str, image_ids: Iterable[str]) -> None:
        """Take images that left the project out of their tasks; a task left without images is removed.

        The image store calls it as a removal listener. Each job keeps the images it had, minus the ones that
        left (``task_models.without_task_images``).

        Args:
            project_id: the project id.
            image_ids: the ids; ids no task has are ignored.
        """
        gone = set(image_ids)
        with self.projects.lock(project_id):
            if not self.projects.path_of(project_id).joinpath(TASKS_FILE).exists():
                return
            state = self.state(project_id)
            kept = without_images(state.tasks, gone)
            if len(kept) != len(state.tasks) or gone & state.placed.keys():
                self.save(project_id, state.next_id, tuple(kept))

    def places(self, project_id: str, image_ids: Collection[str]) -> dict[str, tuple[int, str]]:
        """Tell where each image is, so that the image trash can put it back there.

        Args:
            project_id: the project id.
            image_ids: the images about to leave.

        Returns:
            By image id: its task id and an image of its job that stays (empty when the whole job leaves);
            an image in no task is not listed.
        """
        found: dict[str, tuple[int, str]] = {}
        with self.projects.lock(project_id):
            for task in self.state(project_id).tasks:
                for job in jobs_of(task):
                    anchor = next((item for item in job.images if item not in image_ids), "")
                    found.update((item, (task.id, anchor)) for item in job.images if item in image_ids)
        return found

    def emptied(self, project_id: str, image_ids: Collection[str]) -> list[Task]:
        """Give the tasks that would be left without images if these images left.

        Args:
            project_id: the project id.
            image_ids: the images about to leave.

        Returns:
            The tasks, as they are now.
        """
        with self.projects.lock(project_id):
            tasks = self.state(project_id).tasks
        return [task for task in tasks if all(item in image_ids for item in task.images)]

    def put_back(
        self,
        project_id: str,
        image_ids: Sequence[str],
        places: Mapping[str, tuple[int, str]],
        trashed: Iterable[Task] = (),
    ) -> None:
        """Put restored images back in the job they were in (the end of the task when that job is gone).

        A task the trash emptied is made again first, with its id, name, jobs and job states (``revived``).
        Images whose task is gone for another reason (or that had none) go together into one new task named
        ``RESTORED_NAME``.

        Args:
            project_id: the project id.
            image_ids: the images that are back in the project, in order.
            places: where each image was when it left (``places``).
            trashed: the tasks the trash emptied (``image_trash_file.read_trash_tasks``).
        """
        with self.projects.lock(project_id):
            state = self.state(project_id, registering=image_ids)
            back = [item for item in image_ids if item not in state.placed]
            made = revived(trashed, state.tasks, set(back))
            tasks = {task.id: task for task in sorted((*state.tasks, *made), key=lambda task: task.id)}
            homed = {item for task in made for item in task.images}
            homeless: list[str] = []
            for item in (item for item in back if item not in homed):
                task_id, anchor = places.get(item, (0, ""))
                if task_id in tasks:
                    tasks[task_id] = into_job(tasks[task_id], anchor, [item])
                else:
                    homeless.append(item)
            changed = tuple(tasks.values())
            if homeless:
                name = unique_name(RESTORED_NAME, changed)
                changed = (*changed, Task(state.next_id, name, utc_now(), None, tuple(homeless)))
            self.save(project_id, state.next_id + (1 if homeless else 0), changed)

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
        wanted = name_key(name)
        for task in self.load(project_id):
            if task.id != own_id and name_key(task.name) == wanted:
                raise TaskNameTaken(task.name)

    def change(self, project_id: str, task_id: int, update: Callable[[Task], Task]) -> Task:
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
        state = self.state(project_id)
        current = next((task for task in state.tasks if task.id == task_id), None)
        if current is None:
            raise TaskNotFound(task_id)
        task = update(current)
        tasks = tuple(task if item.id == task_id else item for item in state.tasks)
        self.save(project_id, state.next_id, tasks)
        return task

    def _create(
        self,
        project_id: str,
        state: TaskState,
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
        now = utc_now()
        task = Task(
            state.next_id,
            unique_name(name, others) if name else default_name(others),
            now,
            job_size,
            tuple(image_ids),
            open=keep_open,
            touched=now if keep_open else "",
        )
        self.save(project_id, state.next_id + 1, (*others, task))
        return task

    def state(self, project_id: str, registering: Iterable[str] = (), adopt_busy: bool = False) -> TaskState:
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
        known = self.images.load(project_id)
        settled = self._settled.get(project_id)
        if not skip and settled is not None and settled[0] is state and settled[1] is known:
            return state  # the same objects: each store keeps its copy until its file changes
        orphans = [item for item in known if item not in state.placed and item not in skip]
        if not orphans:
            if not skip:
                self._settled[project_id] = (state, known)
            return state
        name = default_name(state.tasks)
        task = Task(state.next_id, name, utc_now(), None, tuple(orphans))
        self.save(project_id, state.next_id + 1, (*state.tasks, task))
        return self._read(project_id, path)

    def _read(self, project_id: str, path: Path) -> TaskState:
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
            self._cache.drop(project_id)
            return TaskState(1, (), {})
        stamp = file_stamp(info)
        cached = self._cache.get(project_id, stamp)
        if cached is not None:
            return cached
        token = self._cache.token()
        data = read_json(path, FORMAT_VERSION, backup=True)
        try:
            tasks = tuple(Task.from_json(item) for item in data["tasks"])
            state = TaskState.of(int(data["next_id"]), tasks)
        except (KeyError, TypeError, ValueError, AttributeError) as error:
            raise DamagedFile(path) from error
        self._cache.put_read(project_id, stamp, token, state)
        return state

    def save(self, project_id: str, next_id: int, tasks: tuple[Task, ...]) -> None:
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
        write_json(path, data, backup=True, compact=True)
        self._cache.put_written(project_id, file_stamp(path.stat()), TaskState.of(next_id, tasks))
