import json

import pytest

from continuous_learning.archive.jobs import (
    EXPORT_PROJECT,
    IMPORT_PROJECT,
    RESUME_EXPORT,
    RESUME_IMPORT,
    resume_export,
    resume_import,
    submit_export,
    submit_import,
)
from continuous_learning.archive.writer import ArchiveOptions
from continuous_learning.core.errors_archive import ArchiveExists, ArchiveFolderNotFound, ArchiveInvalid
from continuous_learning.core.errors_data import FileNotFound


def test_export_then_import_as_jobs(kit, tmp_path):
    target = tmp_path / "flowers.zip"
    job = submit_export(kit.scheduler, kit.projects, kit.pid, target, ArchiveOptions(images=True))
    assert job.kind == EXPORT_PROJECT and job.project == kit.pid
    kept = {"images": True, "weights": False, "videos": False}
    assert job.params == {"file": "flowers.zip", "folder": str(tmp_path), **kept}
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
    monkeypatch.setattr("continuous_learning.core.job_entry.JobContext.cancelled", lambda self: True)
    job = submit_export(kit.scheduler, kit.projects, kit.pid, target)
    kit.scheduler.cancel(job.id)
    assert kit.scheduler.wait(job.id, 60).state == "cancelled"
    assert list(tmp_path.glob("a.zip*")) == []


def test_an_export_and_an_import_still_waiting_are_queued_again_with_the_same_arguments(kit, tmp_path):
    target, made = tmp_path / "flowers.zip", tmp_path / "made.zip"
    with kit.scheduler.hold():
        export = submit_export(kit.scheduler, kit.projects, kit.pid, target, ArchiveOptions(images=True))
        stored = {job["id"]: job["resume"] for job in queue_jobs(kit)}
        assert stored[export.id] == {
            "name": RESUME_EXPORT,
            "args": {
                "project_id": kit.pid,
                "target": str(target),
                "images": True,
                "weights": False,
                "videos": False,
            },
        }
        asked = {**stored[export.id]["args"], "target": str(made)}
        del asked["videos"]  # an export queued before the videos could be chosen
        again = resume_export(kit.scheduler, kit.projects, None, **asked)
        assert again.params == {
            "file": "made.zip",
            "folder": str(tmp_path),
            "images": True,
            "weights": False,
            "videos": False,
        }
    kit.scheduler.wait(export.id, 60)
    kit.scheduler.wait(again.id, 60)
    with kit.scheduler.hold():
        imported = resume_import(kit.scheduler, kit.projects, str(target))
        assert {job["id"]: job["resume"] for job in queue_jobs(kit)}[imported.id] == {
            "name": RESUME_IMPORT,
            "args": {"path": str(target)},
        }
    assert kit.scheduler.wait(imported.id, 60).state == "done"


def queue_jobs(kit):
    return json.loads((kit.scheduler.workspace.root / "queue.json").read_text(encoding="utf-8"))["jobs"]
