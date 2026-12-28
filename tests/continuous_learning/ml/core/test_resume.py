"""Tests of resume: an interrupted job goes on where it stopped, and what will not resume is cleaned up."""

import os
import shutil
import sys
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from tests.continuous_learning.ml.core.conftest import OLD, WAIT, keep_run_folders, wait_for_files

from continuous_learning.core.job import Job
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace
from continuous_learning.data.media.images import Images
from continuous_learning.labeling.labels import Labels
from continuous_learning.labeling.shapes.shapes import MASK, POLYGON, ShapeInput
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.core.resume import (
    clean_interrupted,
    close_ended_run,
    drop_finished_run,
    drop_forgotten_run,
    drop_run,
    settle_all_runs,
)
from continuous_learning.ml.core.run_folder import run_dir
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.segmentation import predict as segment_predict
from continuous_learning.ml.segmentation import segment
from continuous_learning.ml.versions.models import numbers, read_card, reserve_number, version_dir, write_card
from continuous_learning.ml.versions.versions import RunLog, list_runs, read_answers, write_current
from continuous_learning.projects.classes import Classes
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects

SEGMENTATION = "segmentation"
TRIANGLE = [[0.5, 0.5], [0.9, 0.5], [0.7, 0.9]]
SLOW = {"delay_ms": 80}  # the fake worker waits this long after each image, so a test can stop it halfway


class Kit:
    """A project of polygons and masks on one workspace; the fake worker runs for real (NumPy only)."""

    def __init__(self, root: Path, make_image) -> None:
        self.workspace = Workspace.open(root)
        self.projects = Projects(self.workspace)
        self.images = Images(self.projects)
        self.labels = Labels(self.projects, self.images)
        self.classes = Classes(self.projects, self.labels.count_class)
        self.devices = DeviceProbe(Path(sys.executable), ["numpy"])
        self.families = Families()
        self.make_image = make_image
        self.folder = root.parent / f"{root.name}-images"
        self.pid = self.projects.create("Parts", types=[SEGMENTATION]).id
        self.class_ids = [
            self.classes.add(self.pid, name, annotation_type=SEGMENTATION).id for name in ("Scratch", "Dent")
        ]
        self.scheduler = self.start()

    def start(self) -> Scheduler:
        """Open the queue as the app does: clean up, learn the remakes, start."""
        scheduler = Scheduler(self.workspace)
        clean_interrupted(self.workspace.root, self.projects, scheduler.list())
        scheduler.remakes.add(
            segment.RESUME_TRAIN,
            partial(segment.submit_train, scheduler, self.images, self.labels, self.families, self.devices),
        )
        scheduler.remakes.add(
            segment_predict.RESUME_PREDICT,
            partial(
                segment_predict.submit_predict,
                scheduler,
                self.images,
                self.labels,
                self.families,
                self.devices,
            ),
        )
        scheduler.start()
        return scheduler

    @property
    def project_dir(self) -> Path:
        return self.projects.path_of(self.pid)

    def add_images(self, seeds: range) -> list[str]:
        paths = [self.make_image(self.folder / f"{seed}.jpg", seed=seed, size=(80, 60)) for seed in seeds]
        self.images.ingest(
            self.pid, [Candidate(path, path.name, "src") for path in paths], lambda *_: None, lambda: False
        )
        by_name = {record.name: image_id for image_id, record in self.images.load(self.pid).items()}
        return [by_name[path.name] for path in paths]

    def populate(self) -> list[str]:
        pixels = np.zeros((60, 80), dtype=bool)
        pixels[6:24, 8:32] = True
        shapes = [
            ShapeInput(None, self.class_ids[0], MASK, mask=pixels),
            ShapeInput(None, self.class_ids[1], POLYGON, points=tuple(map(tuple, TRIANGLE))),
        ]
        for image_id in self.add_images(range(1, 7)):
            self.labels.set_shapes(self.pid, image_id, shapes, 0, annotation_type=SEGMENTATION, complete=True)
        return self.add_images(range(7, 19))

    def train(self) -> Job:
        return segment.submit_train(
            self.scheduler,
            self.images,
            self.labels,
            self.families,
            self.devices,
            self.pid,
            family_id="fake-semantic",
            device="cpu",
            params=dict(SLOW),
        )

    def close(self) -> None:
        self.scheduler.shutdown()
        self.workspace.close()


@pytest.fixture
def kits(tmp_path, make_image):
    opened: list[Kit] = []

    def open_kit(name: str) -> Kit:
        kit = Kit(tmp_path / name, make_image)
        opened.append(kit)
        return kit

    yield open_kit
    for kit in opened:
        kit.close()


def without_job(answers):
    return {
        image_id: {key: value for key, value in answer.items() if key != "job"}
        for image_id, answer in answers.items()
    }


def test_an_interrupted_training_resumes_skips_the_files_written_and_keeps_its_version(kits, monkeypatch):
    reference = kits("reference")
    reference.populate()
    whole = reference.scheduler.wait(reference.train().id, WAIT)
    assert whole.state == "done", (whole.error_code, whole.error_params)

    kit = kits("ws")
    kit.populate()
    job = kit.train()
    regions = run_dir(kit.workspace.root, job.id) / "out" / "regions"
    wait_for_files(regions, 4)
    crashed = (kit.workspace.root / "queue.json").read_bytes()  # the job is running in it
    kit.scheduler.shutdown()  # a clean stop puts it back in the queue and keeps its files
    assert kit.scheduler.get(job.id).state == "queued" and regions.is_dir()
    assert list_runs(kit.project_dir)[0]["state"] == "running"
    (kit.workspace.root / "queue.json").write_bytes(crashed)  # as if the app had died instead
    assert reserve_number(kit.project_dir, job.id) == 1  # it had reserved its version before it died
    kept = sorted(regions.glob("*.npz"))
    assert 4 <= len(kept) < 12
    for path in kept:
        os.utime(path, (OLD, OLD))
    monkeypatch.setattr(shutil, "rmtree", partial(keep_run_folders, shutil.rmtree))

    kit.scheduler = kit.start()
    resumed = kit.scheduler.wait(job.id, WAIT)
    assert (resumed.state, resumed.resumed, resumed.id) == ("done", 1, job.id), resumed.error_params
    assert all(path.stat().st_mtime == OLD for path in kept)  # not predicted again
    assert len(list(regions.glob("*.npz"))) == 12 and not list(regions.glob("*.part"))
    assert resumed.result["model"] == whole.result["model"] == 1 and numbers(kit.project_dir) == [1]
    assert not (version_dir(kit.project_dir, 1) / "reserved.json").exists()
    mine, theirs = read_answers(kit.project_dir, 1), read_answers(reference.project_dir, 1)
    assert without_job(mine) == without_job(theirs)  # as if computed in one go
    assert resumed.result["measure"] == whole.result["measure"]
    runs = list_runs(kit.project_dir)
    assert [(run["job"], run["seq"], run["state"], run["model"]) for run in runs] == [(job.id, 1, "done", 1)]


def test_an_interrupted_prediction_resumes_from_the_images_it_had_written(kits, monkeypatch):
    kit = kits("ws")
    unlabelled = kit.populate()
    first = kit.scheduler.wait(kit.train().id, WAIT)
    assert first.state == "done"
    write_current(kit.project_dir, SEGMENTATION, 1)
    job = segment_predict.submit_predict(
        kit.scheduler, kit.images, kit.labels, kit.families, kit.devices, kit.pid, model=1, device="cpu"
    )
    regions = run_dir(kit.workspace.root, job.id) / "out" / "regions"
    wait_for_files(regions, 3)
    kit.scheduler.shutdown()
    assert kit.scheduler.get(job.id).state == "queued"
    kept = sorted(regions.glob("*.npz"))
    for path in kept:
        os.utime(path, (OLD, OLD))
    monkeypatch.setattr(shutil, "rmtree", partial(keep_run_folders, shutil.rmtree))
    kit.scheduler = kit.start()
    done = kit.scheduler.wait(job.id, WAIT)
    # a clean stop counts as started again
    assert (done.state, done.resumed, done.result["predicted"]) == ("done", 1, len(unlabelled))
    assert all(path.stat().st_mtime == OLD for path in kept)
    assert done.done == done.total == len(unlabelled)  # the bar counted the images kept as done


def test_a_job_that_can_go_on_later_keeps_its_run_folder_when_it_stops_and_another_removes_it(tmp_path):
    folder = tmp_path / "runs" / "j0001"
    folder.mkdir(parents=True)
    drop_run(folder, SimpleNamespace(keeps_files=lambda: True))
    assert folder.is_dir()
    drop_run(folder, SimpleNamespace(keeps_files=lambda: False))
    assert not folder.exists()


def job_in(state: str, number: int, code: str | None = None) -> Job:
    return Job(
        f"j{number:04d}", "ml_train", "cpu", "p0001", state, "2026-01-01T00:00:00+00:00", error_code=code
    )


def test_a_job_that_ended_in_any_way_loses_its_run_folder(tmp_path):
    for number, state in enumerate(("done", "failed", "cancelled"), 1):
        folder = run_dir(tmp_path, f"j{number:04d}")
        (folder / "out").mkdir(parents=True)
        (folder / "out" / "model.onnx").write_bytes(b"x")
        drop_finished_run(tmp_path, job_in(state, number, "worker_crashed" if state == "failed" else None))
        assert not folder.exists()
    drop_finished_run(tmp_path, job_in("failed", 9, "unknown"))  # no folder: nothing to do


def test_a_job_a_person_may_resume_keeps_its_run_folder_until_it_leaves_the_history(tmp_path):
    folder = run_dir(tmp_path, "j0001")
    (folder / "out").mkdir(parents=True)
    cancelled = replace(job_in("cancelled", 1), resumable=True)
    drop_finished_run(tmp_path, cancelled)
    assert folder.is_dir()
    drop_forgotten_run(tmp_path, cancelled)
    assert not folder.exists()


def test_at_start_what_the_jobs_that_do_not_resume_left_is_removed_and_a_version_is_never(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project_dir = projects.path_of(projects.create("Parts", types=[SEGMENTATION]).id)
        jobs = [
            job_in("failed", 1, "interrupted"),
            job_in("queued", 2),
            job_in("done", 3),
            job_in("cancelled", 4),
            job_in("failed", 5, "worker_crashed"),
            replace(job_in("cancelled", 6), resumable=True),  # a person may resume it
        ]
        for job in jobs:
            run_dir(workspace.root, job.id).mkdir(parents=True)
        run_dir(workspace.root, "j0099").mkdir()  # a job no longer in the queue
        (workspace.root / "runs" / "stray.txt").write_text("x")
        reserve_number(project_dir, "j0001")  # m1: unfinished, its job will not resume
        reserve_number(project_dir, "j0002")  # m2: its job goes back to the queue
        reserve_number(project_dir, "j0003")  # m3: finished
        write_card(project_dir, 3, {"type": SEGMENTATION})
        reserve_number(project_dir, "j0006")  # m4: its job may still be resumed
        removed = clean_interrupted(workspace.root, projects, jobs)
        assert sorted(path.name for path in (workspace.root / "runs").iterdir()) == ["j0002", "j0006"]
        assert numbers(project_dir) == [2, 3, 4] and len(removed) == 7
        assert read_card(project_dir, 3)["number"] == 3


def test_at_start_the_runs_left_running_by_a_job_that_does_not_resume_end_and_a_resumed_one_stays(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project_dir = projects.path_of(projects.create("Parts", types=[SEGMENTATION]).id)
        for number in (1, 2):
            RunLog(project_dir, f"j{number:04d}", {"type": SEGMENTATION, "state": "running"}).write()
        stopped = replace(job_in("failed", 1, "interrupted"), finished="2026-01-01T01:00:00+00:00")
        assert settle_all_runs(projects, [stopped, job_in("queued", 2)]) == 1
        runs = {run["job"]: (run["state"], run.get("finished")) for run in list_runs(project_dir)}
        assert runs["j0001"] == ("failed", "2026-01-01T01:00:00+00:00") and runs["j0002"][0] == "running"


def test_a_job_that_ended_without_writing_the_end_of_its_run_gets_it(tmp_path):
    with Workspace.open(tmp_path / "ws") as workspace:
        projects = Projects(workspace)
        project_dir = projects.path_of(projects.create("Parts", types=[SEGMENTATION]).id)
        RunLog(project_dir, "j0001", {"type": SEGMENTATION, "state": "running"}).write()
        close_ended_run(projects, job_in("failed", 1, "unknown"))
        close_ended_run(projects, replace(job_in("failed", 2), project=None))  # a job of no project
        assert (list_runs(project_dir)[0]["state"], list_runs(project_dir)[0]["error"]) == (
            "failed",
            "unknown",
        )
