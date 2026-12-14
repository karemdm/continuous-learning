import pytest

from continuous_learning.core.errors_archive import ArchiveExists, ArchiveFolderNotFound, ArchiveInvalid
from continuous_learning.core.errors_data import FileNotFound
from continuous_learning.data.archive.jobs import EXPORT_PROJECT, IMPORT_PROJECT, submit_export, submit_import
from continuous_learning.data.archive.writer import ExportOptions


def test_export_then_import_as_jobs(kit, tmp_path):
    target = tmp_path / "flowers.zip"
    job = submit_export(kit.scheduler, kit.projects, kit.pid, target, ExportOptions(images=True))
    assert job.kind == EXPORT_PROJECT and job.project == kit.pid
    assert job.params == {"file": "flowers.zip", "images": True, "weights": False}
    done = kit.scheduler.wait(job.id, 60)
    assert (
        done.state == "done"
        and done.result["file"] == "flowers.zip"
        and done.result["counts"]["versions"] == 1
    )
    assert str(tmp_path) not in str(done.result)
    job = submit_import(kit.scheduler, kit.projects, target)
    assert job.kind == IMPORT_PROJECT and job.project is None
    assert job.params == {"file": "flowers.zip", "name": "Flowers", "images": True}
    done = kit.scheduler.wait(job.id, 60)
    assert done.state == "done" and done.result["name"] == "Flowers (2)"
    assert kit.projects.get(done.result["project"]).name == "Flowers (2)"


def test_requests_are_refused_before_anything_is_queued(kit, tmp_path):
    (tmp_path / "taken.zip").write_bytes(b"x")
    with pytest.raises(ArchiveExists):
        submit_export(kit.scheduler, kit.projects, kit.pid, tmp_path / "taken.zip")
    with pytest.raises(ArchiveFolderNotFound):
        submit_export(kit.scheduler, kit.projects, kit.pid, tmp_path / "no" / "a.zip")
    with pytest.raises(FileNotFound):
        submit_import(kit.scheduler, kit.projects, tmp_path / "missing.zip")
    with pytest.raises(ArchiveInvalid):
        submit_import(kit.scheduler, kit.projects, tmp_path / "taken.zip")
    assert all(job.kind not in (EXPORT_PROJECT, IMPORT_PROJECT) for job in kit.scheduler.list())


def test_a_cancelled_export_leaves_no_file(kit, tmp_path, monkeypatch):
    target = tmp_path / "a.zip"
    monkeypatch.setattr("continuous_learning.core.scheduler.JobContext.cancelled", lambda self: True)
    job = submit_export(kit.scheduler, kit.projects, kit.pid, target)
    kit.scheduler.cancel(job.id)
    assert kit.scheduler.wait(job.id, 60).state == "cancelled"
    assert list(tmp_path.glob("a.zip*")) == []
