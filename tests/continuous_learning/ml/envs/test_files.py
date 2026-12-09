import os
import shutil
import stat
import subprocess
import sys

import psutil
import pytest

from continuous_learning.core.errors_install import MlEnvExternal
from continuous_learning.ml.envs import files as env_files
from continuous_learning.ml.envs.envs import env_dir
from continuous_learning.ml.envs.files import (
    remove_env_dir,
    safe_env_dir,
    same_or_inside,
    stop_env_processes,
)

LINKS = ["junction", "symlink"]
REAL_RMTREE = shutil.rmtree


def make_link(link, target, kind):
    """Make ``link`` point at ``target``: a junction (Windows) or a symbolic link (skipped if refused)."""
    link.parent.mkdir(parents=True, exist_ok=True)
    if kind == "junction":
        if sys.platform != "win32":
            pytest.skip("junctions exist only on Windows")
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)
        return
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this system does not let the test make a symbolic link")


@pytest.fixture
def sentinel(tmp_path):
    folder = tmp_path / "sentinel"
    folder.mkdir()
    (folder / "keep.txt").write_text("keep", encoding="utf-8")
    return folder


class FakeProcess:
    """A process of ``psutil.process_iter`` with its program and whether it was killed."""

    def __init__(self, pid, exe, fails=False):
        self.pid = pid
        self.info = {"exe": exe}
        self.fails = fails
        self.killed = False

    def kill(self):
        if self.fails:
            raise psutil.NoSuchProcess(self.pid)
        self.killed = True


class Rmtree:
    """A stand-in for ``shutil.rmtree`` that fails ``failures`` times, then removes the folder."""

    def __init__(self, failures):
        self.failures = failures
        self.calls = 0

    def __call__(self, folder, onexc=None):
        self.calls += 1
        if self.calls <= self.failures:
            raise PermissionError("held")
        REAL_RMTREE(folder)


def test_the_folder_inside_the_home_is_safe(tmp_path):
    env_dir(tmp_path).mkdir(parents=True)
    assert safe_env_dir(tmp_path) == env_dir(tmp_path).resolve()


@pytest.mark.parametrize("kind", LINKS)
def test_an_environment_folder_that_is_a_link_is_refused_and_its_target_kept(tmp_path, sentinel, kind):
    home = tmp_path / "home"
    make_link(env_dir(home), sentinel, kind)
    with pytest.raises(MlEnvExternal):
        safe_env_dir(home)
    assert (sentinel / "keep.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize("kind", LINKS)
def test_an_envs_folder_that_leads_outside_the_home_is_refused(tmp_path, sentinel, kind):
    home = tmp_path / "home"
    (sentinel / "ml").mkdir()
    make_link(home / "envs", sentinel, kind)
    with pytest.raises(MlEnvExternal):
        safe_env_dir(home)
    assert (sentinel / "keep.txt").is_file() and (sentinel / "ml").is_dir()


@pytest.mark.parametrize("kind", LINKS)
def test_removing_the_environment_never_enters_a_link_inside_it(tmp_path, sentinel, kind, monkeypatch):
    monkeypatch.setattr(env_files, "stop_env_processes", lambda folder: 0)
    folder = env_dir(tmp_path / "home")
    (folder / "Lib").mkdir(parents=True)
    (folder / "Lib" / "x.pyd").write_bytes(b"x")
    make_link(folder / "Lib" / "outside", sentinel, kind)
    remove_env_dir(safe_env_dir(tmp_path / "home"))
    assert not folder.exists()
    assert (sentinel / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_a_read_only_file_is_removed(tmp_path, monkeypatch):
    monkeypatch.setattr(env_files, "stop_env_processes", lambda folder: 0)
    folder = env_dir(tmp_path)
    folder.mkdir(parents=True)
    held = folder / "ro.txt"
    held.write_text("x", encoding="utf-8")
    os.chmod(held, stat.S_IREAD)
    remove_env_dir(folder)
    assert not folder.exists()


def test_a_held_file_is_tried_again_after_the_processes_are_stopped(tmp_path, monkeypatch):
    stops = []
    monkeypatch.setattr(env_files, "stop_env_processes", stops.append)
    monkeypatch.setattr(env_files, "RETRY_WAIT", 0)
    rmtree = Rmtree(failures=1)
    monkeypatch.setattr(env_files.shutil, "rmtree", rmtree)
    folder = env_dir(tmp_path)
    folder.mkdir(parents=True)
    remove_env_dir(folder)
    assert not folder.exists() and rmtree.calls == 2 and len(stops) == 2


def test_a_file_held_after_every_try_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(env_files, "stop_env_processes", lambda folder: 0)
    monkeypatch.setattr(env_files, "RETRY_WAIT", 0)
    monkeypatch.setattr(env_files.shutil, "rmtree", Rmtree(failures=99))
    folder = env_dir(tmp_path)
    folder.mkdir(parents=True)
    with pytest.raises(OSError):
        remove_env_dir(folder)
    assert folder.exists()


def test_a_missing_folder_is_nothing_to_remove(tmp_path, monkeypatch):
    monkeypatch.setattr(env_files, "stop_env_processes", lambda folder: 0)
    remove_env_dir(env_dir(tmp_path))
    assert not env_dir(tmp_path).exists()


def test_a_path_is_inside_a_folder(tmp_path):
    assert same_or_inside(str(tmp_path / "a" / "python.exe"), tmp_path)
    assert not same_or_inside(str(tmp_path.parent / "other" / "python.exe"), tmp_path / "a")


def test_only_the_processes_of_the_environment_are_stopped(tmp_path, monkeypatch):
    folder = tmp_path / "ml"
    inside = FakeProcess(11, str(folder / "Scripts" / "python.exe"))
    gone = FakeProcess(12, str(folder / "Scripts" / "python.exe"), fails=True)
    outside = FakeProcess(13, str(tmp_path / "python.exe"))
    server = FakeProcess(os.getpid(), str(folder / "Scripts" / "python.exe"))
    unknown = FakeProcess(14, None)
    waited = []
    monkeypatch.setattr(
        env_files.psutil, "process_iter", lambda attrs: [inside, gone, outside, server, unknown]
    )
    monkeypatch.setattr(env_files.psutil, "wait_procs", lambda victims, timeout: waited.append(victims))
    assert stop_env_processes(folder) == 2
    assert inside.killed and not outside.killed and not server.killed
    assert waited == [[inside, gone]]


def test_no_process_means_nothing_to_wait_for(tmp_path, monkeypatch):
    monkeypatch.setattr(env_files.psutil, "process_iter", lambda attrs: [])
    monkeypatch.setattr(env_files.psutil, "wait_procs", lambda victims, timeout: pytest.fail("waited"))
    assert stop_env_processes(tmp_path) == 0
