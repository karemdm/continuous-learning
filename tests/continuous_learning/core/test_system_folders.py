import time
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace

import pytest

from continuous_learning.core import system_folders
from continuous_learning.core.errors_data import (
    FolderIsDriveRoot,
    FolderIsSystem,
    FolderNotAbsolute,
    PathInsideWorkspace,
    PathUnreachable,
)
from continuous_learning.core.system_folders import (
    absolute_path,
    ensure_confirmed,
    ensure_outside_workspace,
    folder_warning,
    is_inside,
    network_share,
    plain_path,
    plain_text,
    require_reachable,
    share_of,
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
        with pytest.raises(PathInsideWorkspace):
            ensure_outside_workspace(inside, root, str(inside))


def test_a_path_is_the_folder_or_below_it_by_identity_whatever_its_spelling(tmp_path):
    root = tmp_path / "ws"
    (root / "store").mkdir(parents=True)
    (tmp_path / "ws2").mkdir()
    assert system_folders._same_folder_above(root, root)
    assert system_folders._same_folder_above(
        root / "store" / "new" / "deeper", root
    )  # nearest existing folder
    assert not system_folders._same_folder_above(tmp_path / "ws2" / "new", root)  # same prefix, other folder
    assert not system_folders._same_folder_above(
        tmp_path / "ws", tmp_path / "missing"
    )  # no folder to compare


def test_a_folder_without_a_file_number_is_never_matched_by_identity(tmp_path, monkeypatch):
    root = tmp_path / "ws"
    root.mkdir()
    real = system_folders.os.stat
    monkeypatch.setattr(
        system_folders.os,
        "stat",
        lambda item: SimpleNamespace(st_ino=0) if Path(item) == root else real(item),
    )
    assert not system_folders._same_folder_above(root / "new", root)


@pytest.mark.parametrize(
    ("typed", "expected"),
    [
        (r"\\?\C:\ws\x", r"C:\ws\x"),
        (r"\\.\C:\ws\x", r"C:\ws\x"),
        ("//?/C:/ws/x", r"C:\ws\x"),
        (r"\\?\UNC\host\share\x", r"\\host\share\x"),
        (r"\\?\unc\localhost\c$\ws", r"C:\ws"),
        (r"\\localhost\C$\ws\x", r"C:\ws\x"),
        (r"\\127.0.0.1\d$", "D:\\"),
        (r"\\.\PhysicalDrive0", r"\\.\PhysicalDrive0"),  # not a drive nor a share: kept
        (r"\\host\C$\ws", r"\\host\C$\ws"),  # another computer
        (r"\\localhost\photos\a", r"\\localhost\photos\a"),  # not an administrative share
        (r"C:\ws", r"C:\ws"),
    ],
)
def test_plain_text_takes_off_device_prefixes_and_reads_local_admin_shares_as_drives(typed, expected):
    assert plain_text(typed) == expected


def test_share_of_names_only_shares_of_other_computers():
    assert share_of(r"\\Host\Share\a.jpg") == r"\\host\share"
    assert share_of(r"\\?\UNC\host\share\a.jpg") == r"\\host\share"
    assert share_of("//host/share/a.jpg") == r"\\host\share"
    assert share_of(r"\\localhost\C$\a.jpg") is None
    assert share_of(r"C:\a.jpg") is None


def test_paths_are_plain_and_shares_named_only_on_windows(monkeypatch):
    monkeypatch.setattr(system_folders, "WINDOWS", False)
    assert network_share(r"\\host\share\a.jpg") is None
    assert plain_path("/data/x") == Path("/data/x")
    monkeypatch.setattr(system_folders, "WINDOWS", True)
    assert network_share(r"\\host\share\a.jpg") == r"\\host\share"


def test_a_folder_reached_another_way_is_inside_by_identity(tmp_path):
    root = tmp_path / "ws"
    (root / "store").mkdir(parents=True)
    other = tmp_path / "elsewhere"
    try:
        other.symlink_to(root / "store", target_is_directory=True)
    except OSError:
        pytest.skip("links cannot be made here")
    assert is_inside(other / "new" / "deeper", root)
    assert not is_inside(tmp_path / "photos", root)


@pytest.mark.skipif(not system_folders.WINDOWS, reason="Windows spellings of a path")
def test_the_data_folder_is_refused_however_it_is_written(tmp_path):
    root = (tmp_path / "ws").resolve()
    root.mkdir()
    drive, rest = str(root)[0], str(root)[2:]
    for typed in (f"\\\\?\\{root}\\x", f"\\\\.\\{root}", f"\\\\localhost\\{drive}$" + rest + "\\x"):
        with pytest.raises(PathInsideWorkspace):
            ensure_outside_workspace(Path(typed), root, typed)
