"""Tests of data.importing.import_resume."""

from pathlib import Path

from continuous_learning.data.importing.import_resume import (
    Earlier,
    earlier_file,
    keep_earlier,
    list_uploads,
    merged,
    read_earlier,
    read_uploads,
    settle_uploads,
    uploads_folder,
)
from continuous_learning.projects.image_records import (
    Added,
    Candidate,
    Duplicate,
    ImportReport,
    Refusal,
    Spooled,
)


def candidates(tmp_path: Path, count: int) -> list[Candidate]:
    return [Candidate(tmp_path / f"{n}.png", f"{n}.png", "g") for n in range(count)]


def test_what_an_attempt_finished_is_read_back_by_the_next_one(tmp_path: Path):
    path = earlier_file(tmp_path, "j0001")
    files = candidates(tmp_path, 4)
    report = ImportReport(
        added=[Added("a", "0.png")],
        duplicates=[Duplicate("a", "1.png", True, "1.png")],
        restored=[Added("r", "4.png")],
        refused=[Refusal("2.png", "image_too_large", {"pixels": 9})],
        masks=1,
        masks_unsure=2,
        task={"id": 3, "name": "Task 3", "images": 1, "open": True},
        taken=[(0, 3), (1,), (2,)],
    )
    keep_earlier(path, Earlier(), files, report)
    earlier = read_earlier(path)
    assert earlier is not None and earlier.images == 3
    assert earlier.paths == {str(files[n].path) for n in range(4)}  # the mask kept with its image too
    assert (earlier.report.added, earlier.report.duplicates, earlier.report.refused) == (
        report.added,
        report.duplicates,
        report.refused,
    )
    assert earlier.report.restored == report.restored
    assert (earlier.report.masks, earlier.report.masks_unsure, earlier.report.task) == (1, 2, report.task)


def test_a_missing_or_damaged_file_starts_the_import_again(tmp_path: Path):
    path = earlier_file(tmp_path, "j0001")
    assert read_earlier(path) is None
    path.parent.mkdir(parents=True)
    path.write_text('{"format_version": 1, "paths": [', encoding="utf-8")
    assert read_earlier(path) is None


def test_the_report_of_an_attempt_adds_to_the_earlier_one(tmp_path: Path):
    before = ImportReport(added=[Added("a", "a.png")], masks=1, masks_unsure=2, task={"id": 1, "images": 1})
    earlier = Earlier(frozenset({"a.png"}), 1, before)
    now = ImportReport(
        added=[Added("b", "b.png")],
        duplicates=[Duplicate("a", "c.png", True)],
        restored=[Added("r", "r.png")],
    )
    whole = merged(earlier, now)
    assert [item.id for item in whole.added] == ["a", "b"] and len(whole.duplicates) == 1
    assert [item.id for item in whole.restored] == ["r"]
    assert (whole.masks, whole.masks_unsure) == (1, 2)  # unsure masks are of the whole folder, found once
    assert whole.task == {"id": 1, "images": 2}


def test_uploads_move_once_into_the_run_folder_and_read_back_anywhere(tmp_path: Path):
    spool = tmp_path / "tmp" / "upload-1"
    spool.mkdir(parents=True)
    (spool / "00001.png").write_bytes(b"x")
    files = [Candidate(spool / "00001.png", "a.png", "2026", "photos/a.png", "photos")]
    list_uploads(Spooled(spool, files))
    folder = uploads_folder(tmp_path, "j0001")
    settle_uploads(spool, folder)
    settle_uploads(spool, folder)  # the second caller finds them moved
    assert not spool.exists() and (folder / "00001.png").read_bytes() == b"x"
    assert read_uploads(folder) == [
        Candidate(folder / "00001.png", "a.png", "2026", "photos/a.png", "photos")
    ]
    assert read_uploads(tmp_path / "gone") == []
