"""Tests of core.disk_space: work that writes is refused before it starts when the drive is short."""

from types import SimpleNamespace

import pytest

from continuous_learning.core import disk_space
from continuous_learning.core.disk_space import MIN_FREE_BYTES, free_bytes, require_free_space
from continuous_learning.core.errors_projects import DiskSpaceLow
from continuous_learning.core.scheduler import Scheduler
from continuous_learning.core.workspace import Workspace


def with_free(monkeypatch, free):
    monkeypatch.setattr(disk_space.shutil, "disk_usage", lambda _: SimpleNamespace(free=free))


def test_the_nearest_existing_folder_is_asked(tmp_path, monkeypatch):
    asked = []

    usage = lambda folder: asked.append(folder) or SimpleNamespace(free=42)  # noqa: E731
    monkeypatch.setattr(disk_space.shutil, "disk_usage", usage)
    assert free_bytes(tmp_path / "not" / "yet" / "here.bin") == 42
    assert asked == [tmp_path]


def test_a_drive_that_cannot_be_asked_refuses_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(disk_space.shutil, "disk_usage", lambda _: (_ for _ in ()).throw(OSError("gone")))
    assert free_bytes(tmp_path) is None
    require_free_space(tmp_path, 10**15)


def test_the_margin_and_the_known_size_must_both_fit(tmp_path, monkeypatch):
    with_free(monkeypatch, MIN_FREE_BYTES + 100)
    require_free_space(tmp_path, 100)
    with pytest.raises(DiskSpaceLow) as raised:
        require_free_space(tmp_path, 101)
    assert raised.value.code == "disk_space_low" and "path" not in raised.value.public_params


def test_the_queue_refuses_a_job_that_writes_and_keeps_the_others(tmp_path, monkeypatch):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        with_free(monkeypatch, MIN_FREE_BYTES - 1)
        with pytest.raises(DiskSpaceLow):
            scheduler.submit("ml_train", lambda _context: {})
        assert scheduler.submit("curation_health", lambda _context: {}).kind == "curation_health"


@pytest.mark.parametrize("kind", ["ml_install_extra", "ml_env_create", "ml_env_rebuild"])
def test_the_jobs_that_download_packages_are_refused_when_the_drive_is_short(tmp_path, monkeypatch, kind):
    with Workspace.open(tmp_path / "ws") as workspace:
        scheduler = Scheduler(workspace)
        with_free(monkeypatch, MIN_FREE_BYTES - 1)
        with pytest.raises(DiskSpaceLow):
            scheduler.submit(kind, lambda _context: {})
