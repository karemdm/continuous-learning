"""Tests of train_run."""

from pathlib import Path
from types import SimpleNamespace

from continuous_learning.ml.core.train_run import TrainRun


def test_a_run_knows_its_root_and_its_project_folder_and_when_it_started():
    projects = SimpleNamespace(
        workspace=SimpleNamespace(root=Path("root")), path_of=lambda pid: Path("p") / pid
    )
    images = SimpleNamespace(projects=projects)
    run = TrainRun(images, None, Path("python"), "p1", "detection", None, None, None, False, "train")  # type: ignore[arg-type]
    assert run.root == Path("root") and run.project_dir == Path("p") / "p1"
    assert run.started > 0 and run.origin == "train"
