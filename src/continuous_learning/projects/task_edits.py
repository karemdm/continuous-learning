"""What the person changes in the tasks after they exist: job states, new tasks from images, moving images.

A task can be made from images the project already has (a selection, the result of a filter or of a saved
view), and images can be moved to another task, where they go at the end. Either way the images leave the task
they were in, since an image is in exactly one task, and a task left without images is removed. A new task is
closed, and the tasks that are receiving an upload stay open.

A job is a slice of a task (``task_models.jobs_of``), so its state is kept in the task by job number.
``new`` is what every job starts as and is not stored; ``in_progress`` and ``done`` are. The states follow
the numbers: when a job is deleted the later states move up with the later jobs, and a state whose job no
longer exists is dropped (``task_models.fit_job_states``).
"""

from collections.abc import Collection, Sequence
from dataclasses import replace
from functools import partial

from continuous_learning.core.errors_data import ImageNotFound
from continuous_learning.core.errors_jobs import TaskNameTaken, TaskNotFound
from continuous_learning.core.storage import utc_now
from continuous_learning.projects.task_models import (
    JobState,
    Task,
    TaskState,
    check_job_size,
    check_job_state,
    clean_task_name,
    default_name,
    fit_job_states,
    job_of,
    task_key,
    with_job_state,
)
from continuous_learning.projects.tasks import Tasks


def without_images(tasks: Sequence[Task], image_ids: Collection[str]) -> list[Task]:
    """Take images out of the tasks that hold them; a task left without images is dropped.

    Args:
        tasks: the tasks of the project.
        image_ids: the images that leave.

    Returns:
        The tasks that are left, in the same order, with their job states fitted to their new jobs.
    """
    kept = [
        fit_job_states(replace(task, images=tuple(item for item in task.images if item not in image_ids)))
        if any(item in image_ids for item in task.images)
        else task
        for task in tasks
    ]
    return [task for task in kept if task.images]


def checked_ids(state: TaskState, image_ids: Sequence[str]) -> list[str]:
    """Check that the images are in the project, keeping the first of repeated ids.

    Args:
        state: the tasks as they are now (every image of the project is in one).
        image_ids: the ids as received.

    Returns:
        The ids without repeats, in the order given.

    Raises:
        ImageNotFound: if an id is not an image of the project.
    """
    ids = list(dict.fromkeys(image_ids))
    for item in ids:
        if item not in state.placed:
            raise ImageNotFound(item)
    return ids


class TaskEdits:
    """Changes to existing tasks, made under the lock of the project.

    Attributes:
        tasks: the task store.
    """

    def __init__(self, tasks: Tasks) -> None:
        self.tasks = tasks

    def set_job_state(self, project_id: str, task_id: int, number: int, state: JobState) -> Task:
        """Mark the state of one job of a task.

        Args:
            project_id: the project id.
            task_id: the task id.
            number: the job number, from 1.
            state: ``new``, ``in_progress`` or ``done``.

        Returns:
            The task after the change.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            TaskJobNotFound: if the task has no such job.
            ValueError: if the state is not one of ``JOB_STATES``.
        """
        check_job_state(state)
        self.tasks.projects.get(project_id)
        with self.tasks.projects.lock(project_id):
            job_of(self.tasks.get(project_id, task_id), number)
            return self.tasks.change(project_id, task_id, partial(with_job_state, number=number, state=state))

    def create_from(
        self, project_id: str, image_ids: Sequence[str], name: str | None = None, job_size: int | None = None
    ) -> Task:
        """Make a new task of images the project already has; they leave the tasks they were in.

        Args:
            project_id: the project id.
            image_ids: the images, in the order of the new task (repeats are ignored).
            name: the name of the task; None or blank gives ``Task <n>``.
            job_size: images per job, or None for one job.

        Returns:
            The new task (closed).

        Raises:
            ProjectNotFound: if there is no such project.
            ImageNotFound: if an id is not an image of the project.
            TaskNameTaken: if another task has the name.
            TaskNameTooLong: if the name has more than ``NAME_MAX`` characters.
            InvalidName: if the name has a character that cannot be in a name.
            JobSizeInvalid: if ``job_size`` is not a whole number from 1 to ``JOB_SIZE_MAX``.
            ValueError: if no image is given.
        """
        size = check_job_size(job_size)
        clean = clean_task_name(name) if name is not None and name.strip() else None
        if not image_ids:
            raise ValueError("a task needs at least one image")
        self.tasks.projects.get(project_id)
        with self.tasks.projects.lock(project_id):
            state = self.tasks.state(project_id)
            ids = checked_ids(state, image_ids)
            taken = next((t.name for t in state.tasks if clean and task_key(t.name) == task_key(clean)), None)
            if taken is not None:
                raise TaskNameTaken(taken)
            task = Task(state.next_id, clean or default_name(state.tasks), utc_now(), size, tuple(ids))
            self.tasks.save(project_id, state.next_id + 1, (*without_images(state.tasks, set(ids)), task))
            return task

    def move_images(self, project_id: str, task_id: int, image_ids: Sequence[str]) -> Task:
        """Move images to the end of a task; they leave the tasks they were in (a task left empty is removed).

        Images the task already has stay where they are. The job states of every changed task stay with their
        job number while the job exists.

        Args:
            project_id: the project id.
            task_id: the task that receives the images.
            image_ids: the images, in the order they are appended (repeats are ignored).

        Returns:
            The task after the change.

        Raises:
            ProjectNotFound: if there is no such project.
            TaskNotFound: if the project has no such task.
            ImageNotFound: if an id is not an image of the project.
        """
        self.tasks.projects.get(project_id)
        with self.tasks.projects.lock(project_id):
            state = self.tasks.state(project_id)
            target = next((task for task in state.tasks if task.id == task_id), None)
            if target is None:
                raise TaskNotFound(task_id)
            held = set(target.images)
            moving = [item for item in checked_ids(state, image_ids) if item not in held]
            if not moving:
                return target
            moved = replace(target, images=target.images + tuple(moving))
            kept = [
                moved if task.id == task_id else task for task in without_images(state.tasks, set(moving))
            ]
            self.tasks.save(project_id, state.next_id, tuple(kept))
            return moved
