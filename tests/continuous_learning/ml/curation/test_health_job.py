from types import SimpleNamespace

import numpy as np
from PIL import Image

from continuous_learning.ml.curation.health import read_health, write_health
from continuous_learning.ml.curation.health_job import HEALTH_JOB, run_health, submit_health


def world(tmp_path, count=3):
    folder = tmp_path / "project"
    folder.mkdir()
    records = {}
    for number in range(count):
        path = tmp_path / f"{number}.png"
        Image.fromarray(np.random.default_rng(number).integers(0, 255, (40, 50, 3), dtype=np.uint8)).save(
            path
        )
        records[f"id{number}"] = SimpleNamespace(extension=".png", path=path)
    images = SimpleNamespace(
        projects=SimpleNamespace(path_of=lambda _: folder, get=lambda _: None),
        load=lambda _: records,
        original_path=lambda image_id, _ext: records[image_id].path,
    )
    return images, folder


class Context:
    def __init__(self, stop_after=None):
        self.seen = []
        self.stop_after = stop_after

    def cancelled(self):
        return self.stop_after is not None and len(self.seen) >= self.stop_after

    def progress(self, done, total, unit="items"):
        self.seen.append((done, total, unit))


def test_the_job_measures_each_new_image_once(tmp_path):
    images, folder = world(tmp_path)
    context = Context()
    assert run_health(images, "p1", context) == {"measured": 3, "total": 3, "cancelled": False}
    assert context.seen[-1] == (3, 3, "images") and set(read_health(folder)) == {"id0", "id1", "id2"}
    again = run_health(images, "p1", Context())
    assert again["measured"] == 0
    older = read_health(folder)
    older["id1"].pop("version")  # measured by an older rule: measured again, once
    write_health(folder, older)
    assert run_health(images, "p1", Context())["measured"] == 1
    assert run_health(images, "p1", Context())["measured"] == 0


def test_a_cancelled_run_keeps_what_it_measured_and_the_rerun_finishes(tmp_path):
    images, folder = world(tmp_path)
    cut = run_health(images, "p1", Context(stop_after=1))
    assert cut == {"measured": 1, "total": 3, "cancelled": True} and len(read_health(folder)) == 1
    assert run_health(images, "p1", Context())["measured"] == 2


def test_submitting_follows_the_job_that_is_already_active(tmp_path):
    images, _ = world(tmp_path)
    queued = []
    twin = SimpleNamespace(id="j1")
    scheduler = SimpleNamespace(
        find_active=lambda kind, project, params: twin if queued else None,
        submit=lambda kind, run, project, params, lane: queued.append((kind, project, lane)) or twin,
    )
    assert submit_health(scheduler, images, "p1") is twin
    assert submit_health(scheduler, images, "p1") is twin
    assert queued == [(HEALTH_JOB, "p1", "light")]
