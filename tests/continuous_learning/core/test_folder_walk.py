"""Tests of core.folder_walk."""

import subprocess
import sys

import pytest

from continuous_learning.core.folder_walk import walk_folder


def test_a_walk_lists_the_folders_and_the_files_like_os_walk(tmp_path):
    (tmp_path / "a" / "b").mkdir(parents=True)
    (tmp_path / "a" / "b" / "x.txt").write_text("x")
    walked = {folder: (sorted(subs), files) for folder, subs, files in walk_folder(tmp_path)}
    assert walked[str(tmp_path / "a" / "b")] == ([], ["x.txt"])
    assert walked[str(tmp_path)] == (["a"], [])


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
