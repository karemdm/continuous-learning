"""The run folder of a job, where its worker writes.

It is ``<workspace>/runs/<job id>/``, short on purpose: Windows limits path lengths.
"""

from pathlib import Path

RUNS_DIR = "runs"


def run_dir(workspace_root: Path, job_id: str) -> Path:
    """Give the run folder of a job.

    Args:
        workspace_root: the workspace.
        job_id: the job id.

    Returns:
        ``<workspace>/runs/<job id>``.
    """
    return workspace_root / RUNS_DIR / job_id
