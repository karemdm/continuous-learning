import os

import pytest

from continuous_learning.core import quick_places as places_module
from continuous_learning.core.quick_places import (
    mounted_volumes,
    quick_places,
    windows_folders,
    windows_known_folder,
    xdg_folders,
)


@pytest.fixture
def home(tmp_path):
    home = tmp_path / "me"
    for name in ("Desktop", "Documents", "Downloads", "Pictures"):
        (home / name).mkdir(parents=True)
    return home


def test_windows_takes_the_known_folders_it_is_given_else_the_plain_name(tmp_path, home):
    moved = tmp_path / "OneDrive" / "Área de Trabalho"
    found = windows_folders(home, lambda key: str(moved) if key == "desktop" else None)
    assert found == {
        "desktop": str(moved),
        "documents": str(home / "Documents"),
        "downloads": str(home / "Downloads"),
        "pictures": str(home / "Pictures"),
    }


def test_the_windows_system_call_answers_nothing_off_windows(monkeypatch):
    monkeypatch.delattr(places_module.ctypes, "windll", raising=False)
    assert windows_known_folder("desktop") is None


def test_linux_reads_the_translated_folders_of_the_xdg_file(tmp_path, home):
    config = tmp_path / "config"
    config.mkdir()
    (config / "user-dirs.dirs").write_text(
        "# written by xdg-user-dirs-update\n"
        'XDG_DESKTOP_DIR="$HOME/Área de trabalho"\n'
        'XDG_DOWNLOAD_DIR="$HOME/Transferências"\n'
        'XDG_PICTURES_DIR="$HOME/"\n'
        'XDG_DOCUMENTS_DIR="relative"\n',
        encoding="utf-8",
    )
    assert xdg_folders(home, config) == {
        "desktop": f"{home}/Área de trabalho",
        "downloads": f"{home}/Transferências",
    }


def test_linux_without_the_xdg_file_uses_the_plain_names(tmp_path, home):
    assert xdg_folders(home, tmp_path / "none") == {
        key: str(home / name)
        for key, name in {
            "desktop": "Desktop",
            "documents": "Documents",
            "downloads": "Downloads",
            "pictures": "Pictures",
        }.items()
    }


def test_linux_volumes_are_the_mount_points_of_media_run_media_and_mnt(monkeypatch):
    tree = {
        "/media/ana": ["USB"],
        "/run/media/ana": ["Disk"],
        "/media": ["ana", "cdrom"],
        "/mnt": ["photos", "empty"],
    }
    mounts = {"/media/ana/USB", "/run/media/ana/Disk", "/mnt/photos"}
    monkeypatch.setattr(places_module.os, "listdir", lambda path: list(tree[path]))
    monkeypatch.setattr(places_module.os.path, "join", lambda *parts: "/".join(parts))
    monkeypatch.setattr(places_module.os.path, "isdir", lambda path: True)
    monkeypatch.setattr(places_module.os.path, "ismount", lambda path: path in mounts)
    assert mounted_volumes("linux", "ana") == ["/media/ana/USB", "/run/media/ana/Disk", "/mnt/photos"]


def test_macos_volumes_leave_out_the_system_disk(monkeypatch):
    monkeypatch.setattr(places_module.os, "listdir", lambda path: ["Macintosh HD", "Backup"])
    monkeypatch.setattr(places_module.os.path, "join", lambda *parts: "/".join(parts))
    monkeypatch.setattr(places_module.os.path, "isdir", lambda path: True)
    monkeypatch.setattr(places_module.os.path, "realpath", lambda path: "/" if "Macintosh" in path else path)
    assert mounted_volumes("darwin", "ana") == ["/Volumes/Backup"]


def test_a_missing_parent_of_volumes_is_skipped(monkeypatch):
    def refuse(path):
        raise FileNotFoundError(path)

    monkeypatch.setattr(places_module.os, "listdir", refuse)
    assert mounted_volumes("linux", "ana") == []


def keys(places):
    return [(place.key, place.name) for place in places]


def test_windows_places_are_home_its_folders_and_the_drives(monkeypatch, home):
    monkeypatch.setattr(places_module, "windows_known_folder", lambda key: None)
    monkeypatch.setattr(places_module, "list_drives", lambda: [str(home.anchor)])
    found = quick_places(home, "win32")
    assert keys(found)[:5] == [
        ("home", "me"),
        ("desktop", "Desktop"),
        ("documents", "Documents"),
        ("downloads", "Downloads"),
        ("pictures", "Pictures"),
    ]
    assert found[-1].key == "drive" and found[-1].path == os.path.normpath(home.anchor)


def test_linux_places_add_volumes_and_data_and_leave_out_missing_folders(monkeypatch, home, tmp_path):
    (home / "Pictures").rmdir()
    usb = tmp_path / "usb"
    usb.mkdir()
    monkeypatch.setattr(places_module, "mounted_volumes", lambda platform, user: [str(usb), str(home)])
    monkeypatch.setattr(places_module, "DATA_FOLDER", str(tmp_path / "data"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "none"))
    assert keys(quick_places(home, "linux")) == [
        ("home", "me"),
        ("desktop", "Desktop"),
        ("documents", "Documents"),
        ("downloads", "Downloads"),
        ("volume", "usb"),
    ]
    (tmp_path / "data").mkdir()
    assert keys(quick_places(home, "linux"))[-1] == ("data", "data")


def test_macos_places_use_the_plain_names(monkeypatch, home):
    monkeypatch.setattr(places_module, "mounted_volumes", lambda platform, user: [])
    monkeypatch.setattr(places_module, "DATA_FOLDER", str(home / "missing"))
    assert [place.key for place in quick_places(home, "darwin")] == [
        "home",
        "desktop",
        "documents",
        "downloads",
        "pictures",
    ]
