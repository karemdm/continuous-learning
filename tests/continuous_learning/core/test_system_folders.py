import time
from pathlib import Path, PureWindowsPath

import pytest

from continuous_learning.core import system_folders
from continuous_learning.core.errors_data import (
    ExportFolderInsideWorkspace,
    FolderIsDriveRoot,
    FolderIsSystem,
    FolderNotAbsolute,
    PathUnreachable,
)
from continuous_learning.core.system_folders import (
    absolute_path,
    ensure_confirmed,
    ensure_outside_workspace,
    folder_warning,
    require_reachable,
)


@pytest.fixture
def fake_windows(tmp_path, monkeypatch):
    root = tmp_path / "Windows"
    (root / "System32").mkdir(parents=True)
    monkeypatch.setenv("SystemRoot", str(root))
    for name in ("windir", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432", "ProgramData"):
        monkeypatch.delenv(name, raising=False)
    return root


def test_a_system_folder_and_what_is_below_it_are_warned(fake_windows):
    assert folder_warning(str(fake_windows)) == "system"
    assert folder_warning(str(fake_windows / "System32" / "new folder")) == "system"
    assert folder_warning(str(fake_windows.parent / "Windows2")) is None  # same prefix, other folder


def test_the_root_of_a_drive_is_warned(tmp_path):
    assert folder_warning(tmp_path.anchor) == "drive_root"


def test_an_ordinary_folder_gets_no_warning(tmp_path, fake_windows):
    assert folder_warning(str(tmp_path / "photos")) is None


def test_a_folder_that_does_not_exist_yet_is_judged_by_where_it_would_be(fake_windows):
    assert folder_warning(str(fake_windows / "no" / "such")) == "system"


def test_ensure_confirmed_raises_unless_confirmed(tmp_path, fake_windows):
    with pytest.raises(FolderIsSystem):
        ensure_confirmed(str(fake_windows), False)
    with pytest.raises(FolderIsDriveRoot):
        ensure_confirmed(Path(tmp_path.anchor).as_posix(), False)
    ensure_confirmed(str(fake_windows), True)
    ensure_confirmed(tmp_path.anchor, True)
    ensure_confirmed(str(tmp_path / "photos"), False)


def test_a_typed_path_must_be_a_full_path(tmp_path):
    assert absolute_path(str(tmp_path)) == tmp_path
    assert absolute_path("~").is_absolute()
    with pytest.raises(FolderNotAbsolute):
        absolute_path("photos")


def slow_share(path):
    time.sleep(1)
    return True


def test_a_network_share_that_does_not_answer_in_time_is_refused_at_once(monkeypatch):
    share = PureWindowsPath(r"\\host\share\photos")
    monkeypatch.setattr(system_folders, "SHARE_TIMEOUT", 0.05)
    for answer in (slow_share, lambda path: False):
        monkeypatch.setattr(system_folders.os.path, "exists", answer)
        with pytest.raises(PathUnreachable):
            require_reachable(share, str(share))
    monkeypatch.setattr(system_folders.os.path, "exists", lambda path: path == "\\\\host\\share")
    require_reachable(share, str(share))
    require_reachable(PureWindowsPath(r"C:\photos"), r"C:\photos")  # a local path is not looked at


def test_the_data_folder_of_the_app_and_what_is_in_it_are_refused(tmp_path):
    root = tmp_path / "ws"
    ensure_outside_workspace(tmp_path / "photos", root, "photos")
    ensure_outside_workspace(tmp_path / "ws2", root, "ws2")  # same prefix, other folder
    for inside in (root, root / "store" / "new"):
        with pytest.raises(ExportFolderInsideWorkspace):
            ensure_outside_workspace(inside, root, str(inside))
