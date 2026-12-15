"""Tests of core.run_folder."""

from pathlib import Path

from continuous_learning.ml.core.run_folder import RUNS_DIR, run_dir


def test_the_run_folder_of_a_job_is_under_the_runs_of_the_workspace(tmp_path: Path):
    assert run_dir(tmp_path, "j0001") == tmp_path / RUNS_DIR / "j0001"
