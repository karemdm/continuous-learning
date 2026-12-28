"""The ``Resume`` of a job queued in two steps: the embedding first, then the job that reads it.

The embedding and the job it queues when it ends share one ``Resume``; its ``step`` names which of the two a
restart or a person makes again, so the embedding keeps the images it had embedded and the next job is queued
after it as before.
"""

from continuous_learning.core.restart import Resume


def with_step(resume: Resume, step: str) -> Resume:
    """Name, in a ``Resume``, the job it makes again.

    Args:
        resume: the ``Resume`` of the work.
        step: the kind of the job made again (``ml_embed`` or the job that follows it).

    Returns:
        A copy whose ``step`` is the one given.
    """
    return Resume(resume.name, {**resume.args, "step": step})
