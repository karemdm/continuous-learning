"""What the person changes in the tasks after they exist: the state of a job.

A job is a slice of a task (``task_models.jobs_of``), so its state is kept in the task by job number.
``new`` is what every job starts as and is not stored; ``in_progress`` and ``done`` are. The states follow
the numbers: when a job is deleted the later states move up with the later jobs, and a state whose job no
longer exists is dropped (``task_models.fit_job_states``).
"""

from functools import partial

from continuous_learning.projects.task_models import JobState, Task, check_job_state, job_of, with_job_state
from continuous_learning.projects.tasks import Tasks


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
