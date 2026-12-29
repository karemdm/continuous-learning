"""The run folder of a job, where its worker writes.

It is ``<workspace>/runs/<job id>/`` (``core/job_entry.py``), short on purpose: Windows limits path lengths.
"""

from pathlib import Path

from continuous_learning.core.job_entry import RUNS_DIR, run_dir
from continuous_learning.ml.core.protocol import STOP_FILE

__all__ = ["RUNS_DIR", "ask_to_keep_best", "run_dir"]


def ask_to_keep_best(workspace_root: Path, job_id: str) -> None:
    """Ask the training of a job to stop now and keep its best epoch (its worker checks for the file).

    Args:
        workspace_root: the workspace.
        job_id: the job id.
    """
    folder = run_dir(workspace_root, job_id)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / STOP_FILE).touch()
