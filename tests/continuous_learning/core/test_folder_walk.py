"""Tests of core.folder_walk."""

import os
import subprocess
import sys
from functools import partial

import pytest

from continuous_learning.core import folder_walk
from continuous_learning.core.folder_walk import walk_folder


def test_a_walk_lists_the_folders_and_the_files_like_os_walk(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.txt").write_text("x")
    walked = {folder: (sorted(subs), files) for folder, subs, files in walk_folder(tmp_path)}
    assert walked[str(tmp_path / "a" / "b")] == ([], ["x.txt"])
    assert walked[str(tmp_path)] == (["a"], [])


def test_a_folder_that_cannot_be_listed_is_left_out_and_named_when_asked(tmp_path, monkeypatch):
    (tmp_path / "ok").mkdir()
    (tmp_path / "locked").mkdir()
    real = os.scandir
    monkeypatch.setattr(folder_walk.os, "scandir", partial(refuse, "locked", real))
    unreadable: list[str] = []
    walked = [folder for folder, _, _ in walk_folder(tmp_path, unreadable)]
    assert str(tmp_path / "locked") not in walked and unreadable == [str(tmp_path / "locked")]
    assert [folder for folder, _, _ in walk_folder(tmp_path)] == walked  # without a list: left out silently


def test_a_data_folder_of_the_app_inside_is_left_out_with_all_it_holds_and_named_when_asked(tmp_path):
    data = tmp_path / "photos" / "cl-data"
    (data / "projects" / "p0001" / "store").mkdir(parents=True)
    (data / "workspace.json").write_text("{}", encoding="utf-8")
    (tmp_path / "photos" / "day").mkdir()
    skipped: list[str] = []
    walked = [folder for folder, _, _ in walk_folder(tmp_path, data_folders=skipped)]
    assert walked == [str(tmp_path), str(tmp_path / "photos"), str(tmp_path / "photos" / "day")]
    assert skipped == [str(data)]
    assert [folder for folder, _, _ in walk_folder(data)][0] == str(data)  # the folder chosen is walked


def refuse(name, real, path):
    if os.path.basename(path) == name:
        raise PermissionError(13, "denied", path)
    return real(path)


def test_the_caller_can_still_prune_the_subfolders(tmp_path):
    (tmp_path / "skip").mkdir()
    (tmp_path / "keep").mkdir()
    seen = []
    for folder, subfolders, _ in walk_folder(tmp_path):
        subfolders[:] = [name for name in subfolders if name != "skip"]
        seen.append(folder)
    assert seen == [str(tmp_path), str(tmp_path / "keep")]


@pytest.mark.skipif(sys.platform != "win32", reason="a junction is made with mklink")
def test_a_junction_to_the_folder_itself_is_not_entered(tmp_path):
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "x.txt").write_text("x")
    made = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(tmp_path / "real" / "loop"), str(tmp_path)],
        capture_output=True,
        check=False,
    )
    assert made.returncode == 0
    walked = [folder for folder, _, _ in walk_folder(tmp_path)]
    assert walked == [str(tmp_path), str(tmp_path / "real")]
