"""Errors of jobs and tasks."""

from continuous_learning.core.errors import AppError


class JobNotFound(AppError):
    """There is no job with the id (it may have left the history of finished jobs)."""

    def __init__(self, job_id: str) -> None:
        super().__init__("job_not_found", {"job": job_id})


class JobFinished(AppError):
    """The job already finished, so it cannot be cancelled."""

    def __init__(self, job_id: str, state: str) -> None:
        super().__init__("job_finished", {"job": job_id, "state": state})


class JobActive(AppError):
    """The job is still waiting or running, so it cannot leave the history."""

    def __init__(self, job_id: str, state: str) -> None:
        super().__init__("job_active", {"job": job_id, "state": state})


class JobNotResumable(AppError):
    """The job cannot go on from where it stopped: it ended done or failed, or it keeps nothing to go on."""

    def __init__(self, job_id: str) -> None:
        super().__init__("job_not_resumable", {"job": job_id})


class JobTwinActive(AppError):
    """The job cannot be resumed while another job doing the same work waits or runs."""

    def __init__(self, job_id: str, twin: str) -> None:
        super().__init__("job_twin_active", {"job": job_id, "twin": twin})


class TaskNotFound(AppError):
    """The project has no task with this id (it may have been deleted)."""

    def __init__(self, task_id: int) -> None:
        super().__init__("task_not_found", {"task": task_id})


class TaskJobNotFound(AppError):
    """The task has no job with this number (jobs are numbered from 1 up to their count)."""

    def __init__(self, task_id: int, job: int, jobs: int) -> None:
        super().__init__("task_job_not_found", {"task": task_id, "job": job, "jobs": jobs})


class TaskNameEmpty(AppError):
    """A task name is empty after trimming."""

    def __init__(self) -> None:
        super().__init__("task_name_empty")


class TaskNameTooLong(AppError):
    """A task name has more characters than allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("task_name_too_long", {"length": length, "max": maximum})


class TaskNameTaken(AppError):
    """Another task of the project already has the name."""

    def __init__(self, name: str) -> None:
        super().__init__("task_name_taken", {"name": name})


class JobSizeInvalid(AppError):
    """The images per job is not a whole number from 1 to the maximum."""

    def __init__(self, maximum: int) -> None:
        super().__init__("job_size_invalid", {"max": maximum})


class TaskClosed(AppError):
    """Images cannot be added to a task that is closed, and a closed task cannot be reopened."""

    def __init__(self, task_id: int) -> None:
        super().__init__("task_closed", {"task": task_id})


class TaskNotEmptyConfirm(AppError):
    """Deleting a task deletes its images: the request must confirm the number of images."""

    def __init__(self, task_id: int, images: int) -> None:
        super().__init__("task_not_empty_confirm", {"task": task_id, "images": images})


class JobNotEmptyConfirm(AppError):
    """Deleting a job deletes its images: the request must confirm the number of images."""

    def __init__(self, task_id: int, job: int, images: int) -> None:
        super().__init__("job_not_empty_confirm", {"task": task_id, "job": job, "images": images})
